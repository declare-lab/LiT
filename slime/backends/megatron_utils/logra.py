"""LoGRA low-rank gradient sketches (arXiv 2610.06647) on Megatron, ported from its reference code (Molt, branch
logra: molt/trainer/logra/{projection,sketch_linear,optimizer}.py) with the configuration of
examples/scripts/logra/math.sh (rank 256, RowAdam, refreshed Rademacher projections, update_mode="target" with
target_norm 6e-5, betas (0.9, 0.95), relative eps 1e-8, master weights, preserve_layer_scale, max_sketch_norm 0).

Kept from Molt as is: one projection A (r x k, entries +-1/sqrt(r)) per weight matrix, seeded by
layer_seed(seed, round, name) and redrawn every update; the sketch S = G A^T accumulated during backward from the
projected layer input (S += dY^T (X A^T), X A^T in the compute dtype) without forming G; one sum all-reduce of S
per update; RowAdam (row second moment only, D normalized to RMS 1, U rescaled to ||Shat||); the update
W <- W - alpha * s * lr * U A with s = target_norm * ||W||_F / ||lr U A||_F over all sketched matrices; FP32
master weights rounded to nearest into the BF16 weights.

Predicted-KL control uses a finite-difference probe (the paper's 27B runs, Section 3.3: "a finite-difference
probe based on direct KL evaluations, rather than the JVP-based estimator"; that probe is not in the released
code): on Molt's probe rows (first --logra-kl-probe-seqs rows of the step's last micro-batch per rank, cut to their
last --logra-kl-probe-tokens tokens) the policy runs at theta and at the unit proposal theta + s * D, and
q = mean over response positions of the full-vocabulary KL(pi_theta || pi_theta+sD). Then alpha =
min(alpha_max, sqrt(budget / q)) with Molt's cosine budget schedule and rollout mismatch subtraction.

Differences from Molt, all forced by slime's setting:
- The RL loss, advantages and batch are slime's (GRPO here); Shat is the sketch of slime's already normalized loss
  gradient (Molt divides S by the step's action-token count; both are per-step scalars that target_norm removes).
- Projections are the Megatron fused linears; each HF matrix (q/k/v inside linear_qkv, gate/up inside linear_fc1)
  keeps its own A, S and RowAdam state, as in Molt.
- FP32 master rows are sharded over data parallel ranks and the BF16 weights are all-gathered after each update
  (Molt's FSDP shards rows the same way). Rollout weights are synchronized as full weights, not as (U, seed).
- LoGRA state (round, RowAdam rows, master weights) is not checkpointed; resuming a LoGRA run is refused.
"""

import contextlib
import hashlib
import logging
import math

import torch
import torch.distributed as dist
from megatron.core import mpu

logger = logging.getLogger(__name__)

KL_CONTROL_MODES = ("off", "diag", "fd", "jvp")


def add_logra_arguments(parser):
    parser.add_argument("--logra-rank", type=int, default=0, help="0 disables LoGRA; Molt math.sh: 256.")
    parser.add_argument("--logra-optimizer", choices=("rowadam", "sgd"), default="rowadam")
    parser.add_argument("--logra-projection", choices=("rademacher", "gaussian", "sparse"), default="rademacher")
    parser.add_argument("--logra-fixed-projection", action="store_true", help="Do not redraw A every update.")
    parser.add_argument("--logra-target-norm", type=float, default=6e-5, help="||dW||_F / ||W||_F per update.")
    parser.add_argument("--logra-lr", type=float, default=1e-4, help="LograConfig.lr (cancels with target_norm).")
    parser.add_argument("--logra-beta2", type=float, default=0.95)
    parser.add_argument("--logra-eps", type=float, default=1e-8, help="Relative RowAdam epsilon.")
    parser.add_argument(
        "--logra-kl-control",
        choices=KL_CONTROL_MODES,
        default="fd",
        help="fd: measured KL at the unit proposal (paper, Section 3.3); jvp: forward-AD prediction "
        "1/2 mean Var_pi(zdot) as in Molt kl_probe.py; diag: fd, logged only; off: no control.",
    )
    parser.add_argument(
        "--logra-kl-hf-path",
        type=str,
        default=None,
        help="jvp: unquantized HF checkpoint for the eager probe copy (default: --load, else --hf-checkpoint).",
    )
    parser.add_argument("--logra-kl-budget", type=float, default=2e-4)
    parser.add_argument("--logra-kl-budget-final", type=float, default=2e-5)
    parser.add_argument("--logra-kl-budget-steps", type=int, default=300)
    parser.add_argument("--logra-kl-alpha-max", type=float, default=3.0)
    parser.add_argument("--logra-kl-probe-seqs", type=int, default=2)
    parser.add_argument("--logra-kl-probe-tokens", type=int, default=4096)
    parser.add_argument("--logra-kl-no-mismatch", action="store_true")
    parser.add_argument("--logra-kl-mismatch-ema", type=float, default=0.3)
    parser.add_argument("--logra-kl-mismatch-floor", type=float, default=0.5)


def validate_logra_args(args):
    if not getattr(args, "logra_rank", 0):
        return
    if args.logra_rank < 0:
        raise ValueError("--logra-rank must be >= 0")
    if getattr(args, "delta_rl_density", 0) or getattr(args, "lora_rank", 0):
        raise ValueError("--logra-rank cannot be combined with Delta-RL or LoRA")
    for name in ("tensor_model_parallel_size", "pipeline_model_parallel_size", "context_parallel_size"):
        if getattr(args, name, 1) != 1:
            raise ValueError(f"LoGRA supports data parallelism only ({name} must be 1)")
    if not getattr(args, "bf16", False):
        raise ValueError("LoGRA keeps FP32 master weights for BF16 model weights: use --bf16")
    if not args.logra_target_norm > 0:
        raise ValueError("--logra-target-norm must be > 0 (Molt update_mode='target')")
    if not 0.0 <= args.logra_beta2 < 1.0:
        raise ValueError("--logra-beta2 must be in [0, 1)")
    if args.logra_kl_control != "off":
        if args.logra_kl_control in ("fd", "jvp") and not args.logra_kl_budget > 0:
            raise ValueError(f"--logra-kl-control {args.logra_kl_control} needs --logra-kl-budget > 0")
        if args.logra_kl_budget_final > 0 and args.logra_kl_budget_steps <= 0:
            raise ValueError("--logra-kl-budget-final needs --logra-kl-budget-steps > 0")
        if args.logra_kl_probe_seqs < 1 or args.logra_kl_probe_tokens < 0 or not args.logra_kl_alpha_max > 0:
            raise ValueError("invalid LoGRA KL probe settings")
        if getattr(args, "save_debug_train_data", None) is not None:
            raise ValueError("LoGRA KL control uses the training log-prob capture; drop --save-debug-train-data")
    from pathlib import Path

    if args.load and (Path(args.load) / "latest_checkpointed_iteration.txt").exists():
        raise ValueError("LoGRA state (round, RowAdam rows, master weights) is not checkpointed; cannot resume")


# ---- Molt projection.py, unchanged --------------------------------------------------------------------------

_MASK62 = (1 << 62) - 1


def layer_seed(base_seed, round_idx, name):
    """Stable per-(round, layer) seed. Deterministic across processes and restarts."""
    h = int.from_bytes(hashlib.blake2b(name.encode(), digest_size=8).digest(), "little")
    return (base_seed * 1_000_003 + round_idx * 7_919 + h) & _MASK62


def make_projection(r, k, seed, kind="rademacher"):
    """Return A in R^{r x k} (CPU, fp32) with E[A_mi^2] = 1/r."""
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed) & _MASK62)
    scale = 1.0 / math.sqrt(r)
    if kind == "rademacher":
        bits = torch.randint(0, 2, (r, k), generator=g, device="cpu", dtype=torch.uint8)
        return bits.to(torch.float32).mul_(2.0).sub_(1.0).mul_(scale)
    if kind == "gaussian":
        return torch.randn(r, k, generator=g, device="cpu", dtype=torch.float64).mul_(scale).to(torch.float32)
    u = torch.rand(r, k, generator=g, device="cpu", dtype=torch.float64)
    A = torch.zeros(r, k, device="cpu", dtype=torch.float32)
    A[u < 1.0 / 6.0] = -1.0
    A[u > 5.0 / 6.0] = 1.0
    return A.mul_(math.sqrt(3.0) * scale)


# ---- Molt optimizer.py LograOptimizer.merge arithmetic ------------------------------------------------------


def rowadam_direction(shat, v_row, beta2, row_t, eps):
    """RowAdam (update_mode target, eps_relative, preserve_layer_scale): returns U and the updated v_row."""
    row = shat.pow(2).mean(dim=1, keepdim=True)
    if v_row is None:
        v_row = torch.zeros_like(row)
    v_row.mul_(beta2).add_(row, alpha=1.0 - beta2)
    vr = (v_row / (1.0 - beta2 ** max(row_t, 1))).sqrt()
    eps_r = (eps * vr.mean()).clamp_min(torch.finfo(vr.dtype).tiny)
    d = 1.0 / (vr + eps_r)
    d = d / d.pow(2).mean().sqrt().clamp_min(torch.finfo(d.dtype).tiny)
    u = d * shat
    u = u * (shat.norm() / u.norm().clamp_min(torch.finfo(u.dtype).tiny))
    return u, v_row


def target_scale(update_sq, weight_sq, target_norm):
    """update_mode="target": scale the whole update to target_norm * ||W||_F."""
    raw = math.sqrt(update_sq)
    budget = target_norm * math.sqrt(weight_sq)
    return budget / (raw + 1e-30) if budget > 0 and raw > 0 else 1.0


@contextlib.contextmanager
def exact_fp32_matmul():
    """Molt delta_sync.exact_fp32_matmul: no TF32 in the merge GEMMs."""
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


# ---- slime glue ---------------------------------------------------------------------------------------------


class SketchedMatrix:
    """One HF weight matrix inside a Megatron linear: its rows there, projection A, sketch S and RowAdam row."""

    def __init__(self, name, rows, k, r, device):
        self.name, self.rows, self.k, self.r = name, rows.to(device), k, r
        self.S = torch.zeros(rows.numel(), r, device=device, dtype=torch.float32)
        self.v_row = None
        self.A_host = None
        self._Ac = None
        self.U = None

    def set_projection(self, A):
        self.A_host, self._Ac = A, None

    def cast_A(self, dtype):
        if self._Ac is None or self._Ac.dtype != dtype:
            self._Ac = self.A_host.to(device=self.S.device, dtype=dtype)
        return self._Ac


def _logra_forward_hook(module, inputs, output):
    plain = isinstance(output, torch.Tensor)  # plain nn.Linear (Qwen3.5 Gated DeltaNet projections)
    if plain:
        linear, bias, x = output, None, inputs[0]
    elif hasattr(module, "layer_norm_weight"):
        if module.te_return_bias:
            linear, bias, x = output
        else:
            (linear, x), bias = output
    else:
        (linear, bias), x = output, inputs[0]
    if torch.is_grad_enabled() and linear.requires_grad:
        with torch.no_grad():
            x2 = x.reshape(-1, x.shape[-1])
            hs = [x2 @ m.cast_A(x2.dtype).T for m in module.logra]
        module.logra_hooks += 1

        def accumulate(grad_out):
            g = grad_out.reshape(-1, grad_out.shape[-1])
            for m, h in zip(module.logra, hs, strict=True):
                m.S.add_((g.index_select(1, m.rows).T @ h).to(torch.float32))

        linear.register_hook(accumulate)
    return linear if plain else (linear, bias)


def inject_logra(model, args):
    if not getattr(args, "logra_rank", 0):
        return
    from types import MethodType

    from torch import nn

    from slime.utils import projection_layout as layout

    from .delta_rl import _embedding_activation_grad_hook, _flattened_frozen_output_forward, projection_rows, text_config

    # As in Molt: every linear of the language model (Qwen3.5 also the Gated DeltaNet projections).
    expected = len(layout.projection_shapes(text_config(args)))
    if args.logra_kl_control == "jvp" and layout.is_hybrid(text_config(args)):
        # The probe's HF eager copy would run fla's Triton DeltaNet kernels, which have no forward-AD rule.
        raise ValueError("LoGRA jvp KL control does not support Qwen3.5-style models; use --logra-kl-control fd")
    model.requires_grad_(False)
    # Molt's graph anchor: every weight is frozen, so make the activations require grad.
    model.embedding.register_forward_hook(_embedding_activation_grad_hook)
    model.output_layer._forward_impl = MethodType(_flattened_frozen_output_forward, model.output_layer)
    count = 0
    for name, module in model.named_modules():
        specs = projection_rows(args, name, layout.TARGETS)
        if not specs:
            continue
        if not (type(module) is nn.Linear or type(module).__name__.startswith("TE")) or hasattr(module, "logra"):
            raise ValueError(f"LoGRA requires unmodified Transformer Engine (or plain nn.Linear) linears: {name}")
        # Plain nn.Linear (Qwen3.5 DeltaNet projections) is still on CPU here; Megatron's later .cuda() moves
        # parameters only, not these sketch tensors, so place them on the training GPU directly.
        device = torch.device("cuda", torch.cuda.current_device())
        module.logra = [
            SketchedMatrix(hf_name, rows, module.weight.shape[1], args.logra_rank, device)
            for _, rows, hf_name in specs
        ]
        module.logra_hooks = 0
        if hasattr(module, "layer_norm_weight"):
            module.return_layernorm_output = True
        module.register_forward_hook(_logra_forward_hook)
        count += len(specs)
    if count != expected:
        raise ValueError(f"LoGRA expected {expected} projections, found {count}")
    logger.info("LoGRA rank %d sketches on %d projections", args.logra_rank, count)


def logra_modules(model):
    for chunk in model:
        for module in chunk.modules():
            if getattr(module, "logra", None) is not None:
                yield module


def _dp():
    return mpu.get_data_parallel_group(), mpu.get_data_parallel_world_size(), mpu.get_data_parallel_rank()


class LograState:
    """LograOptimizer for one training process: round counter, row counter, master shards, mismatch EMA."""

    def __init__(self):
        self.round = 0
        self.row_t = 0
        self.mismatch_ema = None
        self.master = {}  # id(module) -> FP32 rows of this DP rank
        self.jvp = None  # LograJVPProbe, built on the first jvp step

    def begin_step(self, args, model):
        """Draw this round's projections (Molt _reseed_and_reset; round 0 at install) and zero the sketches."""
        round_idx = 0 if args.logra_fixed_projection else self.round
        for module in logra_modules(model):
            for m in module.logra:
                if m.A_host is None or not args.logra_fixed_projection:
                    m.set_projection(
                        make_projection(m.r, m.k, layer_seed(args.seed, round_idx, m.name), args.logra_projection)
                    )
                m.S.zero_()
            module.logra_hooks = 0

    def _chunk(self, module):
        group, size, rank = _dp()
        rows = module.weight.shape[0]
        if rows % size:
            raise ValueError(f"LoGRA shards weight rows over DP: {rows} rows, {size} ranks")
        step = rows // size
        return slice(rank * step, (rank + 1) * step)

    @torch.no_grad()
    def _dense_update(self, module, scale):
        """dW (Megatron layout, FP32) = sum over the module's matrices of scale * U A at their rows."""
        dw = torch.zeros(module.weight.shape, device=module.weight.device, dtype=torch.float32)
        with exact_fp32_matmul():
            for m in module.logra:
                dw[m.rows] = (m.U * scale) @ m.A_host.to(dw.device)
        return dw

    @torch.no_grad()
    def _write(self, args, model, scale, commit):
        """weight <- bf16(master - scale * U A) on every rank; commit=True also moves the master."""
        group, size, _ = _dp()
        for module in logra_modules(model):
            chunk = self._chunk(module)
            key = id(module)
            if key not in self.master:
                self.master[key] = module.weight.data[chunk].to(torch.float32).clone()
            master = self.master[key]
            dw = self._dense_update(module, scale)[chunk]
            if commit:
                master.sub_(dw)
                local = master.to(module.weight.dtype)
            else:
                local = (master - dw).to(module.weight.dtype)
            del dw
            if size > 1:
                dist.all_gather_into_tensor(module.weight.data.view(-1), local.reshape(-1), group=group)
            else:
                module.weight.data.copy_(local)

    @torch.no_grad()
    def step(self, args, model, data_iterator, start, num_microbatches, captured):
        """One LograOptimizer.step: all-reduce sketches, RowAdam, target norm, KL scale, merge into the weights."""
        group, size, _ = _dp()
        device = torch.device("cuda", torch.cuda.current_device())
        modules = list(logra_modules(model))
        for module in modules:
            if module.logra_hooks != num_microbatches:
                raise RuntimeError(
                    f"LoGRA sketch hook ran {module.logra_hooks} times for {num_microbatches} micro-batches"
                )
        stats = {}
        if args.logra_kl_control != "off":
            from .delta_rl_kl import observe_mismatch

            raw, valid = observe_mismatch(data_iterator, start, num_microbatches, captured, device)
            if valid:
                rate = args.logra_kl_mismatch_ema
                self.mismatch_ema = raw if self.mismatch_ema is None else (1 - rate) * self.mismatch_ema + rate * raw
            stats.update(kl_mismatch_raw=raw, kl_mismatch_valid_tokens=valid)
            if args.logra_kl_control == "jvp":
                probe = jvp_probe_rows(args, data_iterator, start, num_microbatches)
            else:
                probe = probe_rows(args, data_iterator, start, num_microbatches)
        self.row_t += 1
        sketch_sq = update_sq = weight_sq = 0.0
        for module in modules:
            weight_sq += float(module.weight.data.float().pow(2).sum())
            for m in module.logra:
                if size > 1:
                    dist.all_reduce(m.S, group=group)
                shat = m.S
                sketch_sq += float(shat.pow(2).sum())
                if args.logra_optimizer == "rowadam":
                    u, m.v_row = rowadam_direction(shat, m.v_row, args.logra_beta2, self.row_t, args.logra_eps)
                else:
                    u = shat.clone()
                m.U = u.mul_(args.logra_lr)
                # ||U A||_F^2 = sum((U A A^T) * U); A A^T is r x r.
                A = m.A_host.to(device)
                with exact_fp32_matmul():
                    update_sq += float(((m.U @ (A @ A.T)) * m.U).sum())
        scale = target_scale(update_sq, weight_sq, args.logra_target_norm)
        stats.update(
            round=self.round,
            sketch_norm=math.sqrt(sketch_sq),
            weight_norm=math.sqrt(weight_sq),
            update_scale=scale,
            update_norm=args.logra_target_norm * math.sqrt(weight_sq),
        )
        alpha = 1.0
        if args.logra_kl_control != "off":
            from .delta_rl_kl import effective_budget, scheduled_budget, step_scale

            if args.logra_kl_control == "jvp":
                # Prediction for the unit proposal W - scale * U A at the current weights (Molt kl_probe.py).
                if self.jvp is None:
                    self.jvp = LograJVPProbe(args, model)
                kl, n_tok = self.jvp.predict(probe, scale)
            else:
                old = probe_kl_reference(args, model, probe)
                self._write(args, model, scale, commit=False)
                kl, n_tok = probe_kl(args, model, probe, old)
                del old
            scheduled = scheduled_budget(
                args.logra_kl_budget, args.logra_kl_budget_final, args.logra_kl_budget_steps, self.round
            )
            budget = effective_budget(
                scheduled, self.mismatch_ema, args.logra_kl_mismatch_floor, adjust=not args.logra_kl_no_mismatch
            )
            if not math.isfinite(kl):
                raise RuntimeError(f"LoGRA {args.logra_kl_control} KL is not finite; refusing an uncontrolled update")
            raw_alpha = step_scale(kl, budget, args.logra_kl_alpha_max)
            if args.logra_kl_control in ("fd", "jvp"):
                alpha = raw_alpha
            stats.update(
                kl_pred=kl * alpha * alpha,
                kl_pred_unscaled=kl,
                kl_probe_tokens=n_tok,
                kl_budget_sched=scheduled,
                kl_budget_eff=budget,
                kl_beta=self.mismatch_ema if self.mismatch_ema is not None else float("nan"),
                kl_alpha_raw=raw_alpha,
                kl_alpha=alpha,
            )
            stats["update_norm"] *= alpha
        self._write(args, model, scale * alpha, commit=True)
        for module in modules:
            for m in module.logra:
                m.U = None
        self.round += 1
        return {f"logra/{key}": float(value) for key, value in stats.items()}


# ---- finite-difference KL probe -----------------------------------------------------------------------------


def probe_rows(args, data_iterator, start, num_microbatches):
    """Molt KLProbe.stash/_slice: the first probe_seqs rows of the step's last micro-batch, last probe_tokens tokens,
    as a one-sample-per-micro-batch rollout dict for forward_only."""
    from .delta_rl_kl import _SubsetIterator

    it = data_iterator[0]
    data = it.rollout_data
    indices = it.micro_batch_indices[start + num_microbatches - 1][: args.logra_kl_probe_seqs]
    rows = {"tokens": [], "total_lengths": [], "response_lengths": [], "loss_masks": []}
    for i in indices:
        tokens, mask = data["tokens"][i], data["loss_masks"][i]
        response = mask.numel()
        limit = args.logra_kl_probe_tokens
        if limit > 0 and tokens.numel() > limit:
            tokens = tokens[-limit:]
            response = min(response, limit - 1)
            mask = mask[-response:]
        rows["tokens"].append(tokens)
        rows["total_lengths"].append(int(tokens.numel()))
        rows["response_lengths"].append(int(response))
        rows["loss_masks"].append(mask)
    return _SubsetIterator(rows, [[i] for i in range(len(indices))])


def _response_log_softmax(logits, total_lengths, response_lengths):
    assert logits.size(0) == 1 and len(total_lengths) == 1, "LoGRA probe runs one sequence per micro-batch"
    total, response = total_lengths[0], response_lengths[0]
    z = logits[0, total - response - 1 : total - 1].float()
    rollout_temperature = 1.0  # Molt KLProbe default temperature
    return (z / rollout_temperature).log_softmax(-1)


def _forward_probe(args, model, probe, fn):
    from .model import forward_only

    probe.reset()
    return forward_only(fn, args, model, [probe], [len(probe.micro_batch_indices)])


def probe_kl_reference(args, model, probe):
    """log pi_theta(. | s) at every probe response position (FP32, full vocabulary)."""

    def fn(logits, *, total_lengths, response_lengths, **_):
        return torch.empty((0,), device=logits.device), {
            "logp": [_response_log_softmax(logits, total_lengths, response_lengths)]
        }

    return _forward_probe(args, model, probe, fn)["logp"] if len(probe.micro_batch_indices) else []


def probe_kl(args, model, probe, reference):
    """Mean over kept response positions (all DP ranks) of KL(pi_theta || pi_trial), full vocabulary."""
    sums = [0.0, 0.0]
    if len(probe.micro_batch_indices):
        position = iter(range(len(reference)))

        def fn(logits, *, total_lengths, response_lengths, **_):
            k = next(position)
            new = _response_log_softmax(logits, total_lengths, response_lengths)
            old = reference[k]
            mask = probe.rollout_data["loss_masks"][k].to(new.device).bool()
            kl = torch.zeros(new.shape[0], device=new.device)
            for c in range(0, new.shape[0], 512):
                lo = old[c : c + 512]
                kl[c : c + 512] = (lo.exp() * (lo - new[c : c + 512])).sum(-1)
            return torch.empty((0,), device=logits.device), {
                "kl": [torch.stack([torch.where(mask, kl, 0.0).sum(), mask.sum().float()])]
            }

        for value in _forward_probe(args, model, probe, fn)["kl"]:
            sums[0] += float(value[0])
            sums[1] += float(value[1])
    tensor = torch.tensor(sums, dtype=torch.float64, device=torch.cuda.current_device())
    if dist.is_initialized():
        dist.all_reduce(tensor, group=mpu.get_data_parallel_group())
    total, n_tok = tensor.tolist()
    if not n_tok:
        raise RuntimeError("LoGRA KL probe found no response tokens")
    return total / n_tok, int(n_tok)


# ---- forward-mode (JVP) KL prediction, Molt kl_probe.py ------------------------------------------------------


def jvp_probe_rows(args, data_iterator, start, num_microbatches):
    """Molt KLProbe.stash/_slice as (tokens, attention mask, action mask) rows for the HF probe copy."""
    from .delta_rl_kl import slice_row

    it = data_iterator[0]
    data = it.rollout_data
    rows = []
    for i in it.micro_batch_indices[start + num_microbatches - 1][: args.logra_kl_probe_seqs]:
        device = torch.device("cuda", torch.cuda.current_device())
        tokens = data["tokens"][i].view(1, -1).to(device)
        act = data["loss_masks"][i].view(1, -1).to(device)
        rows.append(slice_row(tokens, torch.ones_like(tokens), act, args.logra_kl_probe_tokens))
    return rows


def _jvp_hf_path(args):
    import json
    from pathlib import Path

    for path in (getattr(args, "logra_kl_hf_path", None), getattr(args, "load", None), args.hf_checkpoint):
        if path and (Path(path) / "config.json").exists():
            if "quantization_config" in json.loads((Path(path) / "config.json").read_text()):
                continue  # an FP8 rollout export: the probe copy needs the BF16 base
            return path
    raise ValueError("LoGRA jvp needs an unquantized HF checkpoint (--logra-kl-hf-path)")


class LograJVPProbe:
    """HF eager copy of the policy (Megatron/TE kernels have no forward-AD rule). The sketched matrices are copied
    from the Megatron weights before every prediction; everything else is frozen and loaded once."""

    def __init__(self, args, model):
        from transformers import AutoModelForCausalLM

        device = torch.cuda.current_device()
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                _jvp_hf_path(args), dtype=torch.bfloat16, attn_implementation="eager", trust_remote_code=True
            )
            .to(device)
            .eval()
        )
        self.model.requires_grad_(False)
        hf_modules = dict(self.model.named_modules())
        self.entries = []  # (Megatron module, SketchedMatrix, HF linear)
        for module in logra_modules(model):
            for m in module.logra:
                hf = hf_modules[m.name]
                if hf.weight.shape != (m.rows.numel(), m.k):
                    raise RuntimeError(f"LoGRA jvp: {m.name} has shape {tuple(hf.weight.shape)} in HF")
                self.entries.append((module, m, hf))
        if len(self.entries) != len(set(id(e[2]) for e in self.entries)):
            raise RuntimeError("LoGRA jvp: two sketched matrices map to the same HF module")
        self.sync()

    @torch.no_grad()
    def sync(self):
        """HF weight of each sketched matrix = its rows of the (all-gathered) Megatron weight."""
        for module, m, hf in self.entries:
            hf.weight.data.copy_(module.weight.data.index_select(0, m.rows))

    @torch.no_grad()
    def predict(self, rows, scale):
        """q = 1/2 mean over probe response tokens (all DP ranks) of Var_pi(zdot), zdot the logit tangent along
        D = -scale U A per sketched matrix (output tangent -scale (x A^T) U^T, Molt _make_tangent_hook)."""
        import torch.autograd.forward_ad as fwAD

        from .delta_rl_kl import PROBE_TEMPERATURE, fisher_terms, kept_positions, math_sdpa, position_ids

        self.sync()

        def make_hook(m):
            def hook(module, inputs, output):
                x = fwAD.unpack_dual(inputs[0]).primal
                x2 = x.reshape(-1, x.shape[-1]).to(torch.float32)
                A = m.A_host.to(x2.device)
                with exact_fp32_matmul():
                    t = ((x2 @ A.T) @ m.U.T).mul_(-scale)
                prim = fwAD.unpack_dual(output).primal
                return output + fwAD.make_dual(torch.zeros_like(prim), t.reshape(prim.shape).to(prim.dtype))

            return hook

        handles = [hf.register_forward_hook(make_hook(m)) for _, m, hf in self.entries]
        sum_full = 0.0
        n_tok = 0
        try:
            with math_sdpa(), fwAD.dual_level():
                for seq, attn, act in rows:
                    z = self.model(
                        input_ids=seq, attention_mask=attn, position_ids=position_ids(attn), use_cache=False
                    ).logits
                    zp, zt = fwAD.unpack_dual(z)
                    if zt is None:
                        raise RuntimeError("LoGRA jvp: forward AD produced no tangent at the logits")
                    pos = kept_positions(seq, attn, act)
                    if pos.numel() == 0:
                        continue
                    f_full, _ = fisher_terms(zp[0], zt[0], pos, seq[0, pos + 1], PROBE_TEMPERATURE)
                    sum_full += f_full
                    n_tok += int(pos.numel())
        finally:
            for handle in handles:
                handle.remove()
        tensor = torch.tensor([sum_full, float(n_tok)], dtype=torch.float64, device=torch.cuda.current_device())
        if dist.is_initialized():
            dist.all_reduce(tensor, group=mpu.get_data_parallel_group())
        total, n = tensor.tolist()
        if not n:
            raise RuntimeError("LoGRA jvp probe found no response tokens")
        return 0.5 * total / n, int(n)


_STATE = LograState()


def get_logra(args):
    return _STATE if getattr(args, "logra_rank", 0) else None
