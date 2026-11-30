"""Predicted-KL step control for Delta-RL (LoGRA / Molt): schedule and scale rule, Megatron->HF coordinate
mapping of the probe copy, and the forward-mode prediction against the exact KL of a small step."""

from argparse import ArgumentParser
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from slime.backends.megatron_utils.delta_rl import FixedSparseDelta
from slime.backends.megatron_utils.delta_rl_kl import (
    HFProbeModel,
    _SubsetIterator,
    add_delta_rl_kl_arguments,
    effective_budget,
    k3_sums,
    kept_positions,
    position_ids,
    realized_scale,
    scheduled_budget,
    slice_row,
    step_scale,
    validate_delta_rl_kl_args,
)
from slime.backends.megatron_utils.megatron_to_hf import convert_to_hf

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _args(**overrides):
    parser = ArgumentParser()
    add_delta_rl_kl_arguments(parser)
    args = parser.parse_args([])
    args.delta_rl_density, args.delta_rl_selection, args.delta_rl_execution = 0.01, "random", "merged"
    args.overlap_param_gather, args.save_debug_train_data = False, None
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_budget_schedule_and_scale_rule_match_molt():
    assert scheduled_budget(2e-4, 0.0, 0, 50) == 2e-4
    assert scheduled_budget(2e-4, 2e-5, 300, 0) == pytest.approx(2e-4)
    assert scheduled_budget(2e-4, 2e-5, 300, 299) == pytest.approx(2e-5)
    assert scheduled_budget(2e-4, 2e-5, 300, 1000) == pytest.approx(2e-5)
    assert scheduled_budget(2e-4, 2e-5, 301, 150) == pytest.approx(1.1e-4)
    assert effective_budget(1e-4, None, 0.5) == 1e-4
    assert effective_budget(1e-4, 2e-5, 0.5) == pytest.approx(8e-5)
    assert effective_budget(1e-4, 9e-5, 0.5) == pytest.approx(5e-5)
    assert effective_budget(1e-4, 9e-5, 0.5, adjust=False) == 1e-4
    assert step_scale(4e-4, 1e-4, 3.0) == pytest.approx(0.5)
    assert step_scale(1e-6, 1e-4, 3.0) == 3.0
    assert step_scale(0.0, 1e-4, 3.0) == 1.0
    assert step_scale(float("nan"), 1e-4, 3.0) == 1.0


def test_probe_rows_keep_last_tokens_and_action_positions():
    seq = torch.arange(10).view(1, -1)
    act = torch.tensor([[1, 1, 0, 1]])  # response = last 4 tokens
    s, a, m = slice_row(seq, torch.ones_like(seq), act, 0)
    assert kept_positions(s, a, m).tolist() == [5, 6, 8]  # logits[t] predicts token t+1
    s, a, m = slice_row(seq, torch.ones_like(seq), act, 3)
    assert s.tolist() == [[7, 8, 9]] and m.tolist() == [[0, 1]]
    assert kept_positions(s, a, m).tolist() == [1]
    assert position_ids(torch.ones(1, 4, dtype=torch.long)).tolist() == [[0, 1, 2, 3]]


def test_validation():
    validate_delta_rl_kl_args(_args())
    with pytest.raises(ValueError, match="budget > 0"):
        validate_delta_rl_kl_args(_args(delta_rl_kl_control="auto"))
    with pytest.raises(ValueError, match="merged"):
        validate_delta_rl_kl_args(_args(delta_rl_kl_control="diag", delta_rl_execution="adapter"))
    with pytest.raises(ValueError, match="Bandit"):
        validate_delta_rl_kl_args(_args(delta_rl_kl_control="diag", delta_rl_selection="bandit"))
    with pytest.raises(ValueError, match="synchronous"):
        validate_delta_rl_kl_args(_args(delta_rl_kl_control="diag", overlap_param_gather=True))
    validate_delta_rl_kl_args(_args(delta_rl_kl_control="auto", delta_rl_kl_budget=1e-4))
    # realized runs the policy itself: adapter execution is fine.
    validate_delta_rl_kl_args(
        _args(delta_rl_kl_control="realized", delta_rl_kl_budget=1e-4, delta_rl_execution="adapter")
    )
    with pytest.raises(ValueError, match="alpha-init"):
        validate_delta_rl_kl_args(
            _args(delta_rl_kl_control="realized", delta_rl_kl_budget=1e-4, delta_rl_kl_alpha_init=5.0)
        )


def test_realized_scale_rule():
    assert realized_scale(4e-4, 2.0, 1e-4, 100.0) == pytest.approx(1.0)
    assert realized_scale(1e-4 / 16, 2.0, 1e-4, 100.0) == pytest.approx(4.0)  # growth capped at 2x
    assert realized_scale(1e-4 / 2, 2.0, 1e-4, 100.0) == pytest.approx(2.0 * 2**0.5)
    assert realized_scale(1e-12, 2.0, 1e-4, 100.0) == 4.0
    assert realized_scale(0.0, 2.0, 1e-4, 100.0) == 4.0
    assert realized_scale(-1e-5, 2.0, 1e-4, 100.0) == 4.0
    assert realized_scale(1e-12, 80.0, 1e-4, 100.0) == 100.0
    with pytest.raises(RuntimeError, match="uncontrolled"):
        realized_scale(float("nan"), 2.0, 1e-4, 100.0)


def test_realized_scale_bias_rule():
    b = 1e-4
    assert realized_scale(b, 2.0, b, 100.0, bias=True) == pytest.approx(2.0)  # fixed point at KL = budget
    assert realized_scale(0.0, 2.0, b, 100.0, bias=True) == pytest.approx(4.0)  # 2x growth at KL <= 0
    assert realized_scale(-1e-5, 2.0, b, 100.0, bias=True) == pytest.approx(4.0)
    assert realized_scale(b / 2, 2.0, b, 100.0, bias=True) == pytest.approx(2.0 * 1.6**0.5)
    assert realized_scale(2 * b, 2.0, b, 100.0, bias=True) == pytest.approx(2.0 * (4 / 7) ** 0.5)
    assert realized_scale(0.0, 80.0, b, 100.0, bias=True) == 100.0


def test_k3_with_rollout_weights_estimates_kl_old_new():
    torch.manual_seed(0)
    vocab, n = 7, 400_000
    logit = torch.randn(vocab)
    old = logit.log_softmax(-1)
    new = (logit + 0.3 * torch.randn(vocab)).log_softmax(-1)
    rollout = (logit + 0.1 * torch.randn(vocab)).log_softmax(-1)
    y = torch.multinomial(rollout.exp(), n, replacement=True)  # tokens come from the rollout policy
    mask = torch.ones(n)
    mask[::5] = 0
    k3, w_sum, _, n_tok = k3_sums(old[y], new[y], rollout[y], mask)
    exact = float((old.exp() * (old - new)).sum())
    assert n_tok == pytest.approx(0.8 * n)
    assert k3 / n_tok == pytest.approx(exact, rel=0.03)
    assert w_sum / n_tok == pytest.approx(1.0, abs=0.01)


def test_subset_iterator_reindexes_selected_micro_batches():
    data = {"tokens": [f"t{i}" for i in range(6)], "loss_masks": list(range(6)), "multimodal_train_inputs": None}
    it = _SubsetIterator(data, [[4, 1], [3]])
    assert it.samples == [4, 1, 3] and it.micro_batch_indices == [[0, 1], [2]]
    assert it.get_next(["tokens", "multimodal_train_inputs"]) == {
        "tokens": ["t4", "t1"],
        "multimodal_train_inputs": None,
    }
    assert it.get_next(["loss_masks"]) == {"loss_masks": [3]}
    assert it.reset().get_next(["tokens"]) == {"tokens": ["t4", "t1"]}


def _tiny_qwen3(tmp_path):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    hf = Qwen3ForCausalLM(config).to(torch.bfloat16)
    hf.save_pretrained(tmp_path)
    return config, hf


def _megatron_like(config, hf, density=0.2):
    """Megatron weight names/layouts (fused QKV in query-group order, fused gate/up) with Delta-RL adapters
    whose base_values are the HF weights at the selected coordinates."""
    heads, groups, dim, hidden = (
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
        config.hidden_size,
    )
    root = nn.Module()
    layers = nn.ModuleList()
    for i, layer in enumerate(hf.model.layers):
        attn, mlp = layer.self_attn, layer.mlp
        per = heads // groups
        q = attn.q_proj.weight.data.view(groups, per * dim, hidden)
        k = attn.k_proj.weight.data.view(groups, dim, hidden)
        v = attn.v_proj.weight.data.view(groups, dim, hidden)
        weights = {
            "self_attention.linear_qkv": torch.cat([q, k, v], dim=1).reshape(-1, hidden),
            "self_attention.linear_proj": attn.o_proj.weight.data,
            "mlp.linear_fc1": torch.cat([mlp.gate_proj.weight.data, mlp.up_proj.weight.data]),
            "mlp.linear_fc2": mlp.down_proj.weight.data,
        }
        block = nn.Module()
        block.self_attention, block.mlp = nn.Module(), nn.Module()
        for name, weight in weights.items():
            n_out, n_in = weight.shape
            count = int(density * weight.numel())
            g = torch.Generator().manual_seed(1000 * i + n_out)
            indices = torch.randperm(weight.numel(), generator=g)[:count].sort().values.int().cuda()
            adapter = FixedSparseDelta(n_in, n_out, count, device="cuda", dtype=torch.bfloat16, execution="merged")
            adapter.linear_indices.copy_(indices)
            adapter.base_values.copy_(weight.reshape(-1)[indices.long()])
            module = nn.Module()
            module.weight = weight
            module.delta_rl = adapter
            parent, leaf = name.split(".")
            setattr(getattr(block, parent), leaf, module)
        layers.append(block)
    root.decoder = nn.Module()
    root.decoder.layers = layers
    wrapper = nn.Module()
    wrapper.module = nn.Module()
    wrapper.module.module = root
    return [wrapper]


def _probe(tmp_path):
    config, hf = _tiny_qwen3(tmp_path)
    hf = hf.cuda()
    args = SimpleNamespace(
        hf_checkpoint=str(tmp_path),
        model_name=None,
        kv_channels=config.head_dim,
        hidden_size=config.hidden_size,
        num_attention_heads=config.num_attention_heads,
        num_query_groups=config.num_key_value_heads,
        vocab_size=config.vocab_size,
        q_lora_rank=None,
    )
    model = _megatron_like(config, hf)
    return args, model, HFProbeModel(args, model)


def test_hf_mapping_writes_merged_values_at_megatron_coordinates(tmp_path):
    args, model, probe = _probe(tmp_path)
    adapters = {id(e[0]): e[0] for e in probe.entries}
    torch.manual_seed(1)
    values = {
        key: torch.randn(a.values.numel(), device="cuda", dtype=torch.bfloat16) * 0.1 for key, a in adapters.items()
    }
    probe.load_values(values)
    hf_params = dict(probe.model.named_parameters())
    for name, module in model[0].named_modules():
        adapter = getattr(module, "delta_rl", None)
        if adapter is None:
            continue
        name = name.removeprefix("module.module.")
        merged = module.weight.clone()
        flat = merged.view(-1)
        idx = adapter.linear_indices.long()
        flat[idx] = (flat[idx].float() + values[id(adapter)].float()).to(merged.dtype)
        for hf_name, expected in convert_to_hf(args, "qwen3", f"module.module.{name}.weight", merged):
            torch.testing.assert_close(hf_params[hf_name], expected, rtol=0, atol=0)


def test_forward_mode_prediction_matches_small_step_kl(tmp_path):
    args, model, probe = _probe(tmp_path)
    probe.model.float()
    probe.entries = [(a, m, p, s, b.float()) for a, m, p, s, b in probe.entries]
    adapters = {id(e[0]): e[0] for e in probe.entries}
    torch.manual_seed(2)
    values = {key: torch.randn(a.values.numel(), device="cuda") * 0.05 for key, a in adapters.items()}
    delta = {key: torch.randn(a.values.numel(), device="cuda") for key, a in adapters.items()}
    seq = torch.randint(0, 97, (1, 24), device="cuda")
    rows = [slice_row(seq, torch.ones_like(seq), torch.ones(1, 10, device="cuda", dtype=torch.long), 0)]
    probe.load_values(values)
    sum_full, sum_tok, n_tok = probe.predict(rows, delta, scale=1.0)
    assert n_tok == 10
    q = 0.5 * sum_full / n_tok
    assert q > 0 and 0.5 * sum_tok / n_tok > 0

    def log_probs(vals):
        probe.load_values(vals)
        with torch.no_grad():
            return probe.model(input_ids=seq).logits[0, -11:-1].float().log_softmax(-1)

    old = log_probs(values)
    for eps in (1e-2, 3e-3):
        new = log_probs({k: values[k] + eps * delta[k] for k in values})
        kl = (old.exp() * (old - new)).sum(-1).mean().item()
        assert kl == pytest.approx(eps * eps * q, rel=0.05)
    # scale multiplies the tangent: the prediction is quadratic in it.
    probe.load_values(values)
    assert 0.5 * probe.predict(rows, delta, scale=0.5)[0] / n_tok == pytest.approx(q / 4, rel=1e-4)


def test_full_main_values_covers_params_without_a_local_shard():
    from slime.backends.megatron_utils.delta_rl_kl import _full_main_values

    owned, remote = torch.zeros(6, device="cuda"), torch.zeros(4, device="cuda")
    shard = torch.arange(3.0, device="cuda")
    opt = SimpleNamespace(_get_model_param_range_map=lambda p: {"param": SimpleNamespace(start=2, end=5)})
    out = _full_main_values([remote, owned], [(opt, owned, shard)])
    assert out[id(owned)].tolist() == [0, 0, 0, 1, 2, 0]
    assert out[id(remote)].tolist() == [0, 0, 0, 0]
