"""LoGRA on Megatron: Molt's projection, sketch accumulation S = G A^T from hooks, RowAdam, target norm, merge."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from slime.backends.megatron_utils import logra
from slime.backends.megatron_utils.logra import (
    LograState,
    SketchedMatrix,
    _logra_forward_hook,
    layer_seed,
    make_projection,
    rowadam_direction,
    target_scale,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(autouse=True)
def _exact_fp32(monkeypatch):
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)


class _Linear(nn.Module):
    """Megatron/TE-like linear: returns (output, bias)."""

    def __init__(self, n_out, n_in):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_out, n_in, device="cuda"), requires_grad=False)

    def forward(self, x):
        return x @ self.weight.T, None


def _module(n_out=10, n_in=6, r=4, splits=((0, 1, 4, 5), (2, 3, 6, 7, 8, 9))):
    module = _Linear(n_out, n_in)
    module.logra = [SketchedMatrix(f"m{i}", torch.tensor(rows), n_in, r, "cuda") for i, rows in enumerate(splits)]
    for m in module.logra:
        m.set_projection(make_projection(r, n_in, layer_seed(42, 0, m.name)))
    module.logra_hooks = 0
    module.register_forward_hook(_logra_forward_hook)
    return module


def test_projection_matches_molt_definition():
    A = make_projection(256, 64, 123)
    assert A.shape == (256, 64) and A.dtype == torch.float32
    assert torch.allclose(A.abs(), torch.full_like(A, 256**-0.5))
    torch.testing.assert_close(A, make_projection(256, 64, 123))
    assert layer_seed(1, 0, "model.layers.0.mlp.up_proj") != layer_seed(1, 1, "model.layers.0.mlp.up_proj")


def test_hook_sketch_equals_projected_weight_gradient():
    torch.manual_seed(0)
    module = _module()
    weight = module.weight.detach().clone().requires_grad_(True)
    xs = [torch.randn(2, 5, 6, device="cuda", requires_grad=True) for _ in range(2)]
    ups = [torch.randn(2, 5, 10, device="cuda") for _ in range(2)]
    for x, up in zip(xs, ups, strict=True):  # two micro-batches accumulate
        (module(x)[0] * up).sum().backward()
        ((x.detach() @ weight.T) * up).sum().backward()
    assert module.logra_hooks == 2
    for m in module.logra:
        torch.testing.assert_close(m.S, weight.grad[m.rows] @ m.A_host.cuda().T, rtol=1e-4, atol=1e-4)
    with torch.no_grad():  # forwards without grad (recompute's first pass, probes) are not sketched
        module(xs[0])
    assert module.logra_hooks == 2


def test_rowadam_matches_molt_merge_arithmetic():
    torch.manual_seed(0)
    shat = torch.randn(7, 4, dtype=torch.float64)
    v = None
    for t in (1, 2):
        u, v = rowadam_direction(shat * t, v, 0.95, t, 1e-8)
    # Molt LograOptimizer.merge, optimizer="rowadam", after two merges.
    s = shat * 2
    v_ref = 0.95 * (0.05 * shat.pow(2).mean(1, keepdim=True)) + 0.05 * s.pow(2).mean(1, keepdim=True)
    vr = (v_ref / (1 - 0.95**2)).sqrt()
    d = 1.0 / (vr + 1e-8 * vr.mean())
    d = d / d.pow(2).mean().sqrt()
    ref = d * s
    ref = ref * (s.norm() / ref.norm())
    torch.testing.assert_close(v, v_ref)
    torch.testing.assert_close(u, ref)
    assert target_scale(4.0, 100.0, 6e-5) == pytest.approx(6e-5 * 10 / 2)


def test_merge_writes_master_and_bf16_weights(monkeypatch):
    torch.manual_seed(0)
    module = _module()
    module.weight.data = module.weight.data.to(torch.bfloat16)
    monkeypatch.setattr(logra, "_dp", lambda: (None, 1, 0))
    monkeypatch.setattr(logra, "logra_modules", lambda model: iter([module]))
    for m in module.logra:
        m.U = torch.randn(m.rows.numel(), m.r, device="cuda")
    base = module.weight.data.float().clone()
    state = LograState()
    args = SimpleNamespace()
    expected = torch.zeros_like(base)
    for m in module.logra:
        expected[m.rows] = m.U @ m.A_host.cuda()
    state._write(args, [module], 0.5, commit=False)  # trial: master unchanged
    torch.testing.assert_close(module.weight.data, (base - 0.5 * expected).to(torch.bfloat16))
    torch.testing.assert_close(state.master[id(module)], base)
    state._write(args, [module], 0.25, commit=True)
    torch.testing.assert_close(state.master[id(module)], base - 0.25 * expected)
    torch.testing.assert_close(module.weight.data, (base - 0.25 * expected).to(torch.bfloat16))


def test_jvp_prediction_matches_exact_kl_of_a_small_step():
    """LograJVPProbe.predict(q) for D = -scale U A equals lim KL(pi || pi_{W + eps D}) / eps^2 on a tiny Qwen3."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from slime.backends.megatron_utils.logra import LograJVPProbe

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, max_position_embeddings=64, attn_implementation="eager",
    )
    hf = Qwen3ForCausalLM(config).to("cuda", torch.float32).eval()
    hf.requires_grad_(False)
    probe = object.__new__(LograJVPProbe)
    probe.model = hf
    probe.entries = []
    r = 3
    for name, linear in hf.named_modules():
        if name.endswith(("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")):
            n_out, n_in = linear.weight.shape
            m = SketchedMatrix(name, torch.arange(n_out), n_in, r, "cuda")
            m.set_projection(make_projection(r, n_in, layer_seed(7, 0, name)))
            m.U = torch.randn(n_out, r, device="cuda")
            owner = SimpleNamespace(weight=SimpleNamespace(data=linear.weight.data.clone()))
            probe.entries.append((owner, m, linear))
    seq = torch.randint(0, 64, (1, 24), device="cuda")
    act = torch.zeros(1, 23, device="cuda")
    act[:, 8:] = 1
    rows = [(seq, torch.ones_like(seq), act)]
    scale = 1e-2
    q, n = probe.predict(rows, scale)
    assert n == 15

    def logp():
        return hf(input_ids=seq).logits[0, 7:22].float().log_softmax(-1)

    base = logp()
    eps = 1e-2
    originals = [lin.weight.data.clone() for _, _, lin in probe.entries]
    for (_, m, lin), w in zip(probe.entries, originals, strict=True):
        lin.weight.data = w - eps * scale * (m.U @ m.A_host.to("cuda"))
    moved = logp()
    for (_, _, lin), w in zip(probe.entries, originals, strict=True):
        lin.weight.data = w
    kl = (base.exp() * (base - moved)).sum(-1).mean().item()
    assert q > 0
    assert abs(kl / eps**2 - q) / q < 0.05
