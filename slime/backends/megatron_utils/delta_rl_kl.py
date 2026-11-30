"""Predicted-KL step control for Delta-RL, following LoGRA (arXiv 2610.06647) and its reference code
(Molt, branch logra: molt/trainer/logra/kl_probe.py and LograOptimizer.kl_scale / observe / step).

Kept from Molt as is: the probe rows (first rows of the last micro-batch of the step, cut to their last
`probe_tokens` tokens), the forward-mode prediction q(D) = 1/2 mean_t Var_{v~pi}[zdot_v] over all response
tokens at temperature 1.0, alpha = min(alpha_max, sqrt(budget / q)), the cosine budget schedule, the
rollout-minus-trainer mismatch EMA subtracted from the budget, and the logged statistics.

Adapted to slime:
- Megatron/TE kernels have no forward-AD rule, so the prediction runs on an HF copy of the policy with eager
  attention (Molt likewise switches its HF model to eager kernels for the probe). The copy holds exactly the
  merged rollout weights bf16(W0 + v); each projection's output tangent is x @ D^T with D the step's change of
  the selected coordinates, in place of Molt's (x A^T) U^T.
- D is the Adam step (the nominal step size stays the Adam learning rate; Molt's target_norm rescaling is not
  used). The step is taken first and then rescaled: main <- old + alpha * (main - old); Adam moments are kept.

Mode `realized` (not in Molt) replaces the forward-mode prediction with a measured KL. It needs no HF copy and no
forward AD: the policy itself runs two no-grad forwards over the first `--delta-rl-kl-real-microbatches`
micro-batches of the step on every rank, one at theta before the step and one at the trial point
theta + alpha_prev * D (alpha_prev = last applied alpha, so the trial is near the step actually taken). With
r = pi_trial(y) / pi_theta(y) on the rollout tokens y ~ pi_rollout,
    KL_hat = mean_t w_t (r_t - 1 - log r_t),   w_t = pi_theta(y_t) / pi_rollout(y_t),
estimates KL(pi_theta || pi_trial) per response token (k3, importance-weighted per token, unclipped). It includes
all orders in alpha and the bf16 rounding of the merged weights. Two bf16 forwards at different weights differ by a rounding floor (~4e-4
per token on Qwen3-4B) that does not shrink with alpha, so `--delta-rl-kl-real-estimator cross` (default) instead
multiplies two independent differences, (lp(theta+aD) - lp(theta)) (lp(theta+P+aD) - lp(theta+P)) with P a one-ulp
shift (the same in both pairs, so both carry the same step in ulps), whose noise cancels in expectation. Then alpha = min(alpha_max, alpha_prev *
sqrt(budget / KL_hat)) in both directions, at most doubling per step. Budget schedule and mismatch EMA are as above.
With `--delta-rl-kl-real-bias` (off by default) the doubling cap and the K_hat <= 0 case are replaced by one rule,
alpha = min(alpha_max, alpha_prev * sqrt((4/3 budget) / (max(KL_hat, 0) + budget / 3))): same fixed point
(KL_hat = budget) and same 2x growth at KL_hat <= 0, smoother in between.
With `--delta-rl-kl-real-unit sequence` (cross only) the KL is averaged per response instead of per token: the mean
over measured responses of the summed per-token cross terms, divided by a fixed reference length L_ref (the mean
measured response length of the first step), so the budget keeps its per-token scale and the first step is
unchanged. Later steps then budget the change of each response, not of each token: a run whose responses shorten
is no longer held to smaller per-response changes.
"""

import contextlib
import math

import torch
import torch.autograd.forward_ad as fwAD
import torch.distributed as dist
from megatron.core import mpu

KL_CONTROL_MODES = ("off", "diag", "auto", "realized")
# Molt builds KLProbe(probe_sequences, probe_tokens, check_tokens=0) without a temperature: default 1.0.
PROBE_TEMPERATURE = 1.0


def add_delta_rl_kl_arguments(parser):
    parser.add_argument(
        "--delta-rl-kl-control",
        choices=KL_CONTROL_MODES,
        default="off",
        help="LoGRA predicted-KL step control (Molt kl_mode). off: plain Adam step; diag: predict "
        "and log only; auto: rescale each step to the KL budget; realized: rescale each step to the budget using the "
        "measured (k3) KL of a trial step instead of the forward-AD prediction (not in Molt).",
    )
    parser.add_argument(
        "--delta-rl-kl-budget",
        type=float,
        default=0.0,
        help="Predicted per-token KL budget per step (Molt math.sh: 2e-4).",
    )
    parser.add_argument(
        "--delta-rl-kl-budget-final",
        type=float,
        default=0.0,
        help="Cosine-anneal the budget to this value (Molt math.sh: 2e-5); 0 keeps it constant.",
    )
    parser.add_argument(
        "--delta-rl-kl-budget-steps", type=int, default=0, help="Annealing horizon (Molt math.sh: 300)."
    )
    parser.add_argument("--delta-rl-kl-alpha-max", type=float, default=3.0)
    parser.add_argument("--delta-rl-kl-probe-seqs", type=int, default=2)
    parser.add_argument("--delta-rl-kl-probe-tokens", type=int, default=4096)
    parser.add_argument("--delta-rl-kl-no-mismatch", action="store_true")
    parser.add_argument("--delta-rl-kl-mismatch-ema", type=float, default=0.3)
    parser.add_argument("--delta-rl-kl-mismatch-floor", type=float, default=0.5)
    parser.add_argument(
        "--delta-rl-kl-real-microbatches",
        type=int,
        default=4,
        help="realized: micro-batches per rank (the first of the step) measured at theta and at the trial step.",
    )
    parser.add_argument(
        "--delta-rl-kl-alpha-init", type=float, default=1.0, help="realized: trial alpha of the first step."
    )
    parser.add_argument(
        "--delta-rl-kl-real-estimator",
        choices=["cross", "k3"],
        default="cross",
        help="realized: cross = noise-cancelling product of two differences (two extra forwards); k3 = direct k3, "
        "biased upward by the bf16 rounding floor (~4e-4 on Qwen3-4B).",
    )
    parser.add_argument(
        "--delta-rl-kl-real-check-alphas",
        type=float,
        nargs="*",
        default=[],
        help="realized diagnostic: also measure KL at these alphas (with how many merged bf16 weights changed).",
    )
    parser.add_argument(
        "--delta-rl-kl-real-bias",
        action="store_true",
        help="realized: alpha = alpha_prev * sqrt((4/3 B) / (max(KL_hat, 0) + B/3)) instead of the 2x cap and the "
        "KL_hat <= 0 special case (same fixed point KL_hat = B, same 2x growth at KL_hat <= 0). Off by default.",
    )
    parser.add_argument(
        "--delta-rl-kl-real-unit",
        choices=["token", "sequence"],
        default="token",
        help="realized (cross): token = KL per response token (default); sequence = mean per-response KL sum divided "
        "by the first step's mean response length.",
    )


def validate_delta_rl_kl_args(args):
    mode = getattr(args, "delta_rl_kl_control", "off")
    if mode == "off":
        return
    if not getattr(args, "delta_rl_density", 0):
        # The realized controller only rescales the optimizer's main params, so it also drives LoRA.
        if not (mode == "realized" and getattr(args, "lora_rank", 0)):
            raise ValueError("--delta-rl-kl-control requires Delta-RL (or LoRA with --delta-rl-kl-control realized)")
    if mode != "realized" and getattr(args, "delta_rl_execution", "adapter") != "merged":
        raise ValueError(
            "--delta-rl-kl-control needs --delta-rl-execution merged (the HF probe copy holds bf16(W0 + v))"
        )
    if getattr(args, "save_debug_train_data", None) is not None:
        raise ValueError(
            "--delta-rl-kl-control uses the training log-prob capture; it cannot be combined with "
            "--save-debug-train-data"
        )
    if getattr(args, "overlap_param_gather", False):
        raise ValueError(
            "--delta-rl-kl-control rescales main params after the step; it needs synchronous param gather"
        )
    # Molt LograConfig.__post_init__ checks.
    if mode in ("auto", "realized") and not args.delta_rl_kl_budget > 0:
        raise ValueError(f"--delta-rl-kl-control {mode} needs --delta-rl-kl-budget > 0, got {args.delta_rl_kl_budget}")
    if args.delta_rl_kl_budget < 0:
        raise ValueError("--delta-rl-kl-budget must be >= 0")
    if args.delta_rl_kl_probe_seqs < 1:
        raise ValueError("--delta-rl-kl-probe-seqs must be >= 1")
    if not args.delta_rl_kl_alpha_max > 0:
        raise ValueError("--delta-rl-kl-alpha-max must be > 0")
    if not 0.0 < args.delta_rl_kl_mismatch_ema <= 1.0:
        raise ValueError("--delta-rl-kl-mismatch-ema must be in (0, 1]")
    if not 0.0 <= args.delta_rl_kl_mismatch_floor <= 1.0:
        raise ValueError("--delta-rl-kl-mismatch-floor must be in [0, 1]")
    if args.delta_rl_kl_budget_final < 0 or args.delta_rl_kl_budget_steps < 0:
        raise ValueError("--delta-rl-kl-budget-final and --delta-rl-kl-budget-steps must be >= 0")
    if args.delta_rl_kl_budget_final > 0 and args.delta_rl_kl_budget_steps <= 0:
        raise ValueError("--delta-rl-kl-budget-final needs --delta-rl-kl-budget-steps > 0")
    if args.delta_rl_kl_probe_tokens < 0:
        raise ValueError("--delta-rl-kl-probe-tokens must be >= 0")
    if args.delta_rl_kl_real_microbatches < 1:
        raise ValueError("--delta-rl-kl-real-microbatches must be >= 1")
    if getattr(args, "delta_rl_kl_real_unit", "token") == "sequence" and args.delta_rl_kl_real_estimator != "cross":
        raise ValueError("--delta-rl-kl-real-unit sequence needs --delta-rl-kl-real-estimator cross")
    if not 0 < args.delta_rl_kl_alpha_init <= args.delta_rl_kl_alpha_max:
        raise ValueError("--delta-rl-kl-alpha-init must be in (0, alpha_max]")


# ---- Molt kl_probe.py / optimizer.py, unchanged arithmetic --------------------------------------------------


def scheduled_budget(budget, budget_final, budget_steps, round_):
    """LograOptimizer.kl_scale: cosine from budget at round 0 to budget_final at round budget_steps - 1."""
    fraction = min(round_ / max(budget_steps - 1, 1), 1.0)
    scheduled = budget
    if budget_final > 0 and budget_steps > 0:
        scheduled = budget_final + (budget - budget_final) * (1 + math.cos(math.pi * fraction)) / 2
    return scheduled


def effective_budget(scheduled, mismatch_ema, floor, adjust=True):
    if adjust and mismatch_ema is not None:
        return max(scheduled - mismatch_ema, floor * scheduled)
    return scheduled


def step_scale(kl_pred, budget, alpha_max):
    """alpha = sqrt(budget / kl_pred), capped. Non-finite or zero prediction -> 1.0."""
    if not (math.isfinite(kl_pred) and kl_pred > 0.0) or budget <= 0.0:
        return 1.0
    return float(min(math.sqrt(budget / kl_pred), alpha_max))


def realized_scale(kl_trial, alpha_trial, budget, alpha_max, bias=False):
    """alpha = alpha_trial * sqrt(budget / KL(trial)), at most doubling per step (a noisy reading near zero, or the
    cross estimator's negative ones, cannot jump to alpha_max) and capped at alpha_max.

    bias=True: alpha = alpha_trial * sqrt((4/3 budget) / (max(KL(trial), 0) + budget / 3)), capped at alpha_max.
    The constant budget / 3 in the denominator gives the growth limit (sqrt(4) = 2 at KL <= 0) and the
    4/3 numerator keeps the fixed point at KL(trial) = budget."""
    if not math.isfinite(kl_trial):
        raise RuntimeError(f"delta-rl realized KL is {kl_trial}; refusing an uncontrolled update")
    if bias:
        return float(min(alpha_trial * math.sqrt((4.0 / 3.0) * budget / (max(kl_trial, 0.0) + budget / 3.0)), alpha_max))
    grow = 2.0 * alpha_trial
    if kl_trial > 0.0:
        grow = min(grow, alpha_trial * math.sqrt(budget / kl_trial))
    return float(min(grow, alpha_max))


def k3_sums(old, new, rollout, mask):
    """Sums over masked tokens of w (r - 1 - log r) and of w, with r = exp(new - old), w = exp(old - rollout)."""
    log_r = new.float() - old.float()
    w = (old.float() - rollout.float()).exp()
    k3 = log_r.exp() - 1.0 - log_r
    mask = mask.bool()
    return (
        float(torch.where(mask, w * k3, 0.0).sum()),
        float(torch.where(mask, w, 0.0).sum()),
        float(torch.where(mask, w * w, 0.0).sum()),
        float(mask.sum()),
    )


def fisher_terms(zp, zt, pos, tgt, temperature, chunk=512):
    """Sum over the given positions of Var_pi(zdot) and (zdot_a - E_pi zdot)^2, pi = softmax(z / T)."""
    s_full = s_tok = 0.0
    for c in range(0, pos.numel(), chunk):
        p = pos[c : c + chunk]
        z = zp[p].to(torch.float32) / temperature
        d = zt[p].to(torch.float32) / temperature
        pi = z.softmax(-1)
        mean = (pi * d).sum(-1, keepdim=True)
        dc = d - mean
        s_full += float((pi * dc * dc).sum().item())
        g = dc.gather(-1, tgt[c : c + chunk].unsqueeze(-1)).squeeze(-1)
        s_tok += float((g * g).sum().item())
    return s_full, s_tok


def position_ids(attention_mask):
    pos = attention_mask.long().cumsum(-1) - 1
    return pos.masked_fill(attention_mask == 0, 1)


def kept_positions(seq, attn, act):
    """Logit positions whose next token is an action: logits[t] predicts token[t+1]; the action span is the last
    act.shape[1] columns of the shifted [:, :-1] log-probs."""
    T = seq.shape[1]
    pos = torch.arange((T - 1) - act.shape[-1], T - 1, device=act.device)
    keep = act.bool()[0] & attn[0, pos + 1].bool()
    return pos[keep]


def slice_row(seq, attn, act, max_tokens):
    """KLProbe._slice: keep the last max_tokens tokens."""
    if max_tokens > 0 and seq.shape[1] > max_tokens:
        seq, attn = seq[:, -max_tokens:], attn[:, -max_tokens:]
        act = act[:, -min(act.shape[1], max_tokens - 1) :]
    return seq, attn, act


@contextlib.contextmanager
def math_sdpa():
    """Fused SDPA kernels have no forward-AD rule; the MATH backend differentiates."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel([SDPBackend.MATH]):
        yield


def tangent_hook(delta_weight):
    """Add D x to the module output's tangent (Molt _make_tangent_hook with D in place of -(scale U) A)."""

    def hook(module, inputs, output):
        x = fwAD.unpack_dual(inputs[0]).primal
        x2 = x.reshape(-1, x.shape[-1]).to(torch.float32)
        t = x2 @ delta_weight(module).T
        prim = fwAD.unpack_dual(output).primal
        return output + fwAD.make_dual(torch.zeros_like(prim), t.reshape(prim.shape).to(prim.dtype))

    return hook


# ---- slime glue --------------------------------------------------------------------------------------------


def _all_reduce_sum(values, device):
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(tensor, group=mpu.get_data_parallel_group())
    return tensor.tolist()


def _all_reduce_min_int(value, device):
    tensor = torch.tensor([int(value)], dtype=torch.int64, device=device)
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=mpu.get_data_parallel_group())
    return int(tensor.item())


def _optimizers(optimizer):
    return [
        opt
        for opt in getattr(optimizer, "chained_optimizers", [optimizer])
        if not getattr(opt, "is_stub_optimizer", False)
    ]


def _main_shards(optimizer):
    """(optimizer, model param, FP32 main shard) for the params whose shard this DP rank owns. The distributed
    optimizer lists only those, so the set differs between ranks. Merged Delta-RL keeps v in bf16 (FP32 main
    copy); adapter execution keeps v in FP32, whose main shard is the model param's own slice."""
    return [
        (opt, model_param, shard)
        for opt in _optimizers(optimizer)
        for model_groups, shard_groups in (
            (opt.model_float16_groups, opt.shard_fp32_from_float16_groups),
            (opt.model_fp32_groups, opt.shard_fp32_groups),
        )
        for model_group, shard_group in zip(model_groups, shard_groups, strict=True)
        for model_param, shard in zip(model_group, shard_group, strict=True)
    ]


def _full_main_values(params, shards):
    """FP32 main values of every Delta-RL param on every rank: each rank fills the slice it owns and the
    disjoint slices are summed over DP. `params` has the same order on all ranks (one collective per param)."""
    owned = {id(model_param): (opt, shard) for opt, model_param, shard in shards}
    out = {}
    for param in params:
        full = torch.zeros(param.numel(), device=param.device, dtype=torch.float32)
        if id(param) in owned:
            opt, shard = owned[id(param)]
            rng = opt._get_model_param_range_map(param)["param"]
            full[rng.start : rng.end] = shard.view(-1)
        if dist.is_initialized():
            dist.all_reduce(full, group=mpu.get_data_parallel_group())
        out[id(param)] = full
    return out


def observe_mismatch(data_iterator, start, num_microbatches, captured, device):
    """LograOptimizer.observe/step: mean rollout-minus-trainer log-prob over non-truncated action tokens."""
    it = data_iterator[0]
    data = it.rollout_data
    total = valid = 0.0
    if data.get("rollout_log_probs") is not None and captured:
        for mb in it.micro_batch_indices[start : start + num_microbatches]:
            for i in mb:
                if data.get("truncated") is not None and data["truncated"][i]:
                    continue
                trainer = captured[data["partition"][i]].float()
                rollout = data["rollout_log_probs"][i].to(trainer.device, torch.float32)
                mask = data["loss_masks"][i].to(trainer.device).bool()
                total += float(torch.where(mask, rollout - trainer, 0.0).sum())
                valid += float(mask.sum())
    total, valid = _all_reduce_sum([total, valid], device)
    raw = max(total / valid, 0.0) if valid else float("nan")
    return raw, valid


class HFProbeModel:
    """HF Qwen3 copy holding the merged policy weights; selected coordinates mapped from Megatron to HF layout."""

    def __init__(self, args, model):
        from transformers import AutoConfig, AutoModelForCausalLM

        from .delta_rl import FixedSparseDelta
        from .megatron_to_hf import convert_to_hf

        self.model = (
            AutoModelForCausalLM.from_pretrained(
                args.hf_checkpoint, dtype=torch.bfloat16, attn_implementation="eager", trust_remote_code=True
            )
            .to(torch.cuda.current_device())
            .eval()
        )
        self.model.requires_grad_(False)
        model_name = (
            args.model_name
            or type(AutoConfig.from_pretrained(args.hf_checkpoint, trust_remote_code=True)).__name__.lower()
        )
        hf_modules = dict(self.model.named_modules())
        self.entries = []  # (adapter, hf module, hf linear positions, value slots, W0 at those positions)
        for name, module in model[0].named_modules():
            adapter = getattr(module, "delta_rl", None)
            if not isinstance(adapter, FixedSparseDelta):
                continue
            while name.startswith("module."):
                name = name.removeprefix("module.")
            marker = torch.zeros(adapter.n_out * adapter.n_in, device=adapter.values.device, dtype=torch.int64)
            marker[adapter.linear_indices.long()] = torch.arange(1, adapter.values.numel() + 1, device=marker.device)
            for hf_name, piece in convert_to_hf(
                args, model_name, f"module.module.{name}.weight", marker.view(adapter.n_out, adapter.n_in)
            ):
                hf_module = hf_modules[hf_name.removesuffix(".weight")]
                flat = piece.reshape(-1)
                positions = flat.nonzero().squeeze(-1)
                slots = flat[positions] - 1
                base = hf_module.weight.data.view(-1)[positions].clone()
                # Merged execution keeps W0 at the selected coordinates: the HF copy must hold the same values.
                if not torch.equal(base, adapter.base_values[slots].to(base.dtype)):
                    raise RuntimeError(f"delta-rl KL probe: {hf_name} base weights differ from the Megatron base")
                self.entries.append((adapter, hf_module, positions, slots, base))
            del marker
        hf_counts = sum(e[2].numel() for e in self.entries)
        megatron_counts = sum({id(e[0]): e[0].values.numel() for e in self.entries}.values())
        if hf_counts != megatron_counts:
            raise RuntimeError(f"delta-rl KL probe: mapped {hf_counts} of {megatron_counts} coordinates to HF")

    @torch.no_grad()
    def load_values(self, values):
        """Write bf16(W0 + v) (merged_selected_values arithmetic) for the given per-adapter values."""
        for adapter, module, positions, slots, base in self.entries:
            merged = (base.float() + values[id(adapter)][slots].float()).to(base.dtype)
            module.weight.data.view(-1)[positions] = merged

    @torch.no_grad()
    def predict(self, rows, delta, scale):
        """Molt KLProbe.predict on the stashed rows for the step {scale * D}; sums over this rank."""
        cache = {}

        def delta_weight(module):
            if module not in cache:
                cache.clear()
                dense = torch.zeros(module.weight.numel(), device=module.weight.device, dtype=torch.float32)
                for adapter, positions, slots in by_module[module]:
                    dense[positions] = scale * delta[id(adapter)][slots]
                cache[module] = dense.view(module.weight.shape)
            return cache[module]

        by_module = {}
        for adapter, module, positions, slots, _ in self.entries:
            by_module.setdefault(module, []).append((adapter, positions, slots))
        handles = [module.register_forward_hook(tangent_hook(delta_weight)) for module in by_module]
        sum_full = sum_tok = 0.0
        n_tok = 0
        try:
            with math_sdpa(), fwAD.dual_level():
                for seq, attn, act in rows:
                    z = self.model(
                        input_ids=seq, attention_mask=attn, position_ids=position_ids(attn), use_cache=False
                    ).logits
                    zp, zt = fwAD.unpack_dual(z)
                    if zt is None:
                        raise RuntimeError("delta-rl KL probe: forward AD produced no tangent at the logits")
                    pos = kept_positions(seq, attn, act)
                    if pos.numel() == 0:
                        continue
                    f_full, f_tok = fisher_terms(zp[0], zt[0], pos, seq[0, pos + 1], PROBE_TEMPERATURE)
                    sum_full += f_full
                    sum_tok += f_tok
                    n_tok += int(pos.numel())
                    cache.clear()
        finally:
            for handle in handles:
                handle.remove()
        return sum_full, sum_tok, n_tok


class _SubsetIterator:
    """DataIterator over a subset of one step's samples, re-indexed 0..n-1 for forward_only."""

    def __init__(self, rollout_data, micro_batches):
        order = [i for mb in micro_batches for i in mb]
        n = len(rollout_data["tokens"])
        self.samples = order
        self.rollout_data = {
            key: [value[i] for i in order]
            for key, value in rollout_data.items()
            if isinstance(value, list) and len(value) == n
        }
        self.micro_batch_indices, k = [], 0
        for mb in micro_batches:
            self.micro_batch_indices.append(list(range(k, k + len(mb))))
            k += len(mb)
        self.offset = 0

    def get_next(self, keys):
        indices = self.micro_batch_indices[self.offset]
        self.offset += 1
        return {
            key: None if self.rollout_data.get(key) is None else [self.rollout_data[key][i] for i in indices]
            for key in keys
        }

    def reset(self):
        self.offset = 0
        return self


class DeltaKLControl:
    """LograOptimizer's KL state for one training process (mismatch EMA, probe rows)."""

    def __init__(self):
        self.mismatch_ema = None
        self.hf = None
        self.alpha_prev = None
        self.seq_unit = False
        self.ref_len = None  # --delta-rl-kl-real-unit sequence: first step's mean measured response length

    def _policy_log_probs(self, args, model):
        from .loss import get_log_probs_and_entropy
        from .model import forward_only

        out = forward_only(
            get_log_probs_and_entropy, args, model, [self.subset], [len(self.subset.micro_batch_indices)]
        )
        return [lp.detach().float() for lp in out["log_probs"]]

    def _apply(self, args, model, optimizer, alpha):
        """main <- old + alpha * D for the stored step D, then refresh the bf16 params and merged weights."""
        from .delta_rl import sync_merged_delta_rl_weights

        for (_, _, shard), old, step in zip(self.shards, self.old_shards, self.steps, strict=True):
            shard.copy_(old).add_(step, alpha=alpha)
        for opt in _optimizers(optimizer):
            opt._copy_main_params_to_model_params()
        for chunk in model:
            chunk.start_param_sync(force_sync=True)
        sync_merged_delta_rl_weights(args, model)

    def _stash(self, args, data_iterator, start, num_microbatches):
        """KLProbe.stash is called on every micro-batch and keeps the last one: its first probe_seqs rows."""
        it = data_iterator[0]
        data = it.rollout_data
        indices = it.micro_batch_indices[start + num_microbatches - 1][: args.delta_rl_kl_probe_seqs]
        rows = []
        for i in indices:
            tokens = data["tokens"][i].view(1, -1)
            attn = torch.ones_like(tokens)
            act = data["loss_masks"][i].view(1, -1).to(tokens.device)
            rows.append(slice_row(tokens, attn, act, args.delta_rl_kl_probe_tokens))
        return rows

    def _observe_mismatch(self, data_iterator, start, num_microbatches, captured, device):
        return observe_mismatch(data_iterator, start, num_microbatches, captured, device)

    @torch.no_grad()
    def before_step(self, args, model, optimizer, data_iterator, start, num_microbatches, captured):
        device = torch.device("cuda", torch.cuda.current_device())
        if args.delta_rl_kl_control == "realized":
            return self._before_realized(args, model, optimizer, data_iterator, start, num_microbatches, captured)
        if self.hf is None:
            self.hf = HFProbeModel(args, model)
        self.rows = self._stash(args, data_iterator, start, num_microbatches)
        raw, valid = self._observe_mismatch(data_iterator, start, num_microbatches, captured, device)
        if valid:
            rate = args.delta_rl_kl_mismatch_ema
            self.mismatch_ema = raw if self.mismatch_ema is None else (1 - rate) * self.mismatch_ema + rate * raw
        self.mismatch = (raw, valid)
        self.shards = _main_shards(optimizer)
        self.old_shards = [shard.detach().clone() for _, _, shard in self.shards]
        self.params = list({id(e[0].values): e[0].values for e in self.hf.entries}.values())
        self.old_full = _full_main_values(self.params, self.shards)
        # The rollout/training policy before this step: bf16 values as merged into the weights.
        self.hf.load_values({id(e[0]): e[0].values.detach() for e in self.hf.entries})

    def _before_realized(self, args, model, optimizer, data_iterator, start, num_microbatches, captured):
        device = torch.device("cuda", torch.cuda.current_device())
        it = data_iterator[0]
        data = it.rollout_data
        if data.get("rollout_log_probs") is None:
            raise RuntimeError("delta-rl realized KL needs rollout_log_probs for the per-token importance weight")
        raw, valid = self._observe_mismatch(data_iterator, start, num_microbatches, captured, device)
        if valid:
            rate = args.delta_rl_kl_mismatch_ema
            self.mismatch_ema = raw if self.mismatch_ema is None else (1 - rate) * self.mismatch_ema + rate * raw
        self.mismatch = (raw, valid)
        count = _all_reduce_min_int(min(args.delta_rl_kl_real_microbatches, num_microbatches), device)
        self.subset = _SubsetIterator(data, it.micro_batch_indices[start : start + count])
        self.log_probs_old = self._policy_log_probs(args, model)
        # Same weights, training forward vs this no-grad forward: should be (near) identical.
        diff = n = 0.0
        for lp, i in zip(self.log_probs_old, self.subset.samples, strict=True):
            position = data["partition"][i]
            if position in captured:
                mask = data["loss_masks"][i].to(lp.device).bool()
                diff += float(torch.where(mask, (lp - captured[position].float()).abs(), 0.0).sum())
                n += float(mask.sum())
        self.train_vs_forward = _all_reduce_sum([diff, n], device)
        self.shards = _main_shards(optimizer)
        self.old_shards = [shard.detach().clone() for _, _, shard in self.shards]

    def _k3_against_old(self, log_probs_new, device):
        data = self.subset.rollout_data
        sums = [0.0, 0.0, 0.0, 0.0]
        for k, (old, new) in enumerate(zip(self.log_probs_old, log_probs_new, strict=True)):
            rollout = data["rollout_log_probs"][k].to(old.device)
            mask = data["loss_masks"][k].to(old.device)
            for j, value in enumerate(k3_sums(old, new, rollout, mask)):
                sums[j] += value
        return _all_reduce_sum(sums, device)

    @staticmethod
    def _shift(model):
        """P, applied identically at theta and theta + aD so both pairs carry the same step. Merged: move every
        selected merged weight one bf16 ulp outward (+1 on the bit pattern; a lowest-bit flip would move even and
        odd grid points in opposite directions). Adapter: v is FP32 and added exactly, so add a fixed +-1e-4
        pattern to v (about one bf16 ulp of a typical weight, enough to re-round the outputs)."""
        from .delta_rl import delta_rl_modules

        # LoRA: the same fixed +-1e-4 pattern on every adapter parameter (bf16), re-rounding the branch output.
        for chunk in model:
            for name, param in chunk.named_parameters():
                if ".lora.adapters." in name:
                    sign = 1.0 - 2.0 * (torch.arange(param.numel(), device=param.device) % 2)
                    param.data.view(-1).add_(sign.to(param.dtype), alpha=1e-4)
        for m, a in delta_rl_modules(model):
            if a.execution == "adapter":
                sign = 1.0 - 2.0 * (torch.arange(a.values.numel(), device=a.values.device) % 2)
                a.values.data.add_(sign, alpha=1e-4)
                continue
            flat, idx = m.weight.data.view(-1), a.linear_indices.long()
            flat[idx] = (flat[idx].view(torch.int16) + 1).view(flat.dtype)

    def _cross_against_old(self, lp_a, lp_p, lp_ap, device):
        """KL ~ 1/2 mean w (lp(t+aD) - lp(t)) (lp(t+P+aD) - lp(t+P)). The four forwards carry independent rounding
        noise, so it cancels in expectation and only the squared response to aD remains."""
        return self._cross_and_se(lp_a, lp_p, lp_ap, device)[0]

    def _cross_and_se(self, lp_a, lp_p, lp_ap, device):
        """Cross estimate and its standard error, treating responses (not tokens, which are correlated within a
        response) as the independent units of the ratio estimator sum(S_i) / sum(n_i)."""
        data = self.subset.rollout_data
        sums = [0.0] * 6  # sum S, sum n, sum S^2, sum S n, sum n^2, responses
        for k, (old, la, lp0, lap) in enumerate(zip(self.log_probs_old, lp_a, lp_p, lp_ap, strict=True)):
            mask = data["loss_masks"][k].to(old.device).bool()
            w = (old - data["rollout_log_probs"][k].to(old.device).float()).exp()
            seq = float(torch.where(mask, w * (la - old) * (lap - lp0), 0.0).sum())
            count = float(mask.sum())
            for j, value in enumerate((seq, count, seq * seq, seq * count, count * count, 1.0)):
                sums[j] += value
        total, n, s2, sn, n2, m = _all_reduce_sum(sums, device)
        if not n:
            return float("nan"), float("nan")
        if self.seq_unit:
            if self.ref_len is None:
                self.ref_len = n / m
            mean = total / m
            var = max(s2 - m * mean * mean, 0.0) / max(m - 1, 1)
            return 0.5 * mean / self.ref_len, 0.5 * math.sqrt(var / m) / self.ref_len
        ratio = total / n
        resid = max(s2 - 2 * ratio * sn + ratio * ratio * n2, 0.0)
        se = 0.5 * math.sqrt(m / max(m - 1, 1) * resid) / n
        return 0.5 * ratio, se

    def _after_realized(self, args, model, optimizer, round_):
        device = torch.device("cuda", torch.cuda.current_device())
        if self.alpha_prev is None:
            self.alpha_prev = args.delta_rl_kl_alpha_init
        self.steps = [shard.detach() - old for (_, _, shard), old in zip(self.shards, self.old_shards, strict=True)]
        alpha_trial = self.alpha_prev
        cross = args.delta_rl_kl_real_estimator == "cross"
        self.seq_unit = getattr(args, "delta_rl_kl_real_unit", "token") == "sequence"
        checks = {}
        lp_p = None
        if cross or args.delta_rl_kl_real_check_alphas:
            self._apply(args, model, optimizer, 0.0)
            self._shift(model)
            lp_p = self._policy_log_probs(args, model)
        for a_check in args.delta_rl_kl_real_check_alphas:
            self._apply(args, model, optimizer, a_check)
            lp_a = self._policy_log_probs(args, model)
            k3_c, _, _, n_c = self._k3_against_old(lp_a, device)
            self._shift(model)
            checks[f"kl_real_check_{a_check:g}"] = k3_c / n_c if n_c else float("nan")
            checks[f"kl_real_cross_{a_check:g}"] = self._cross_against_old(
                lp_a, lp_p, self._policy_log_probs(args, model), device
            )
        self._apply(args, model, optimizer, alpha_trial)
        lp_trial = self._policy_log_probs(args, model)
        k3, w_sum, w_sq, n_tok = self._k3_against_old(lp_trial, device)
        if not n_tok:
            raise RuntimeError("delta-rl realized KL measured no response tokens")
        kl_k3 = k3 / n_tok
        kl_trial, kl_cross_se = kl_k3, float("nan")
        if cross:
            self._shift(model)
            kl_trial, kl_cross_se = self._cross_and_se(lp_trial, lp_p, self._policy_log_probs(args, model), device)
        scheduled = scheduled_budget(
            args.delta_rl_kl_budget, args.delta_rl_kl_budget_final, args.delta_rl_kl_budget_steps, round_
        )
        budget = effective_budget(
            scheduled, self.mismatch_ema, args.delta_rl_kl_mismatch_floor, adjust=not args.delta_rl_kl_no_mismatch
        )
        alpha = realized_scale(
            kl_trial, alpha_trial, budget, args.delta_rl_kl_alpha_max, bias=getattr(args, "delta_rl_kl_real_bias", False)
        )
        if alpha != alpha_trial or cross:  # cross leaves P in the weights
            self._apply(args, model, optimizer, alpha)
        self.alpha_prev = alpha
        diff, n_diff = self.train_vs_forward
        stats = dict(
            kl_real_trial=kl_trial,
            kl_real_alpha_trial=alpha_trial,
            kl_real_k3_trial=kl_k3,
            kl_real_cross_se=kl_cross_se,
            kl_real_ref_len=self.ref_len if self.seq_unit else float("nan"),
            # Quadratic extrapolation from the trial point to the step taken (exact when alpha == alpha_trial).
            kl_real=kl_trial * (alpha / alpha_trial) ** 2,
            kl_real_n_tokens=n_tok,
            kl_real_is_weight_mean=w_sum / n_tok,
            kl_real_is_weight_ess_frac=(w_sum * w_sum) / (w_sq * n_tok) if w_sq else float("nan"),
            kl_real_train_vs_forward_abs=diff / n_diff if n_diff else float("nan"),
            kl_budget_sched=scheduled,
            kl_budget_eff=budget,
            kl_beta=self.mismatch_ema if self.mismatch_ema is not None else float("nan"),
            kl_alpha=alpha,
            kl_mismatch_raw=self.mismatch[0],
            kl_mismatch_valid_tokens=self.mismatch[1],
        )
        stats.update(checks)
        self.subset = self.log_probs_old = self.shards = self.old_shards = self.steps = None
        return {f"delta_kl/{key}": float(value) for key, value in stats.items()}

    @torch.no_grad()
    def after_step(self, args, model, optimizer, round_):
        """LograOptimizer.kl_scale on the Adam step D, then apply alpha (auto) and return Molt's statistics."""
        from .delta_rl import sync_merged_delta_rl_weights

        if args.delta_rl_kl_control == "realized":
            return self._after_realized(args, model, optimizer, round_)
        device = torch.device("cuda", torch.cuda.current_device())
        if not _all_reduce_min_int(int(bool(self.rows)), device):
            raise RuntimeError("delta-rl predicted KL requires probe inputs on every training rank")
        new_full = _full_main_values(self.params, self.shards)
        delta = {key: new_full[key] - self.old_full[key] for key in new_full}
        delta = {id(e[0]): delta[id(e[0].values)] for e in self.hf.entries}
        update_scale = 1.0  # Molt's target_norm normalization is not used: D is the Adam step itself.
        sum_full, sum_tok, n_tok = self.hf.predict(self.rows, delta, update_scale)
        tot = _all_reduce_sum([sum_full, sum_tok, float(n_tok)], device)
        pred = {"kl_pred": float("nan"), "kl_pred_tok": float("nan"), "n_tokens": 0}
        if tot[2] > 0:
            pred = {"kl_pred": 0.5 * tot[0] / tot[2], "kl_pred_tok": 0.5 * tot[1] / tot[2], "n_tokens": int(tot[2])}
        if not math.isfinite(pred["kl_pred"]):
            raise RuntimeError("delta-rl KL prediction is not finite; refusing an uncontrolled update")
        scheduled = scheduled_budget(
            args.delta_rl_kl_budget, args.delta_rl_kl_budget_final, args.delta_rl_kl_budget_steps, round_
        )
        budget = effective_budget(
            scheduled, self.mismatch_ema, args.delta_rl_kl_mismatch_floor, adjust=not args.delta_rl_kl_no_mismatch
        )
        alpha = step_scale(pred["kl_pred"], budget, args.delta_rl_kl_alpha_max)
        stats = dict(pred)
        stats.update(
            kl_budget_sched=scheduled,
            kl_budget_eff=budget,
            kl_beta=self.mismatch_ema if self.mismatch_ema is not None else float("nan"),
            kl_alpha_raw=alpha,
            kl_pred_unscaled=pred["kl_pred"],
            kl_mismatch_raw=self.mismatch[0],
            kl_mismatch_valid_tokens=self.mismatch[1],
        )
        applied = 1.0
        if args.delta_rl_kl_control == "auto":
            stats["kl_pred"] *= alpha * alpha
            stats["kl_pred_tok"] *= alpha * alpha
            applied = alpha
        stats["kl_alpha"] = applied
        if applied != 1.0:
            for (_, _, shard), old in zip(self.shards, self.old_shards, strict=True):
                shard.sub_(old).mul_(applied).add_(old)
            for opt in _optimizers(optimizer):
                opt._copy_main_params_to_model_params()
            for chunk in model:
                chunk.start_param_sync(force_sync=True)
            sync_merged_delta_rl_weights(args, model)
        self.rows = self.shards = self.old_shards = self.old_full = self.params = None
        return {f"delta_kl/{key}": float(value) for key, value in stats.items()}


_CONTROL = DeltaKLControl()


def get_delta_kl_control(args):
    return _CONTROL if getattr(args, "delta_rl_kl_control", "off") != "off" else None
