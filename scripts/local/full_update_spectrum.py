# Spectrum of a full-finetuning update: dW = FP32 master weight (distributed-optimizer checkpoint) - base weight, per HF
# matrix (q/k/v/o/gate/up/down). Reports rho_r = energy fraction of the top-r singular values and the matched-parameter
# density d_r = r(m+n)/(mn): random-mask sparse fine-tuning with d_r keeps an expected fraction d_r of ||dW||^2, the best
# rank-r approximation keeps rho_r, so sparse beats every rank-r LoRA on this target iff rho_r < d_r.
# The BF16 model weights are not used: 100 steps at lr ~1e-6 move a weight by about one BF16 ulp, so their difference
# is mostly rounding noise (itself high rank).
# Usage: full_update_spectrum.py CKPT_ITER_DIR BASE_HF_DIR OUT.json [r ...]
import glob
import json
import sys

import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open

ckpt, base_dir, out = sys.argv[1:4]
ranks = [int(x) for x in sys.argv[4:]] or [1, 16, 128]
torch.set_num_threads(32)

reader = dcp.FileSystemReader(ckpt)
meta = reader.read_metadata().state_dict_metadata
flat_key = next(k for k in meta if k.endswith(".param") and "optimizer.distributed" in k)
weight_keys = [k for k in meta if k.startswith(("embedding.", "decoder.")) and "_extra_state" not in k]
state = {flat_key: torch.empty(meta[flat_key].size, dtype=torch.float32)}
state.update({k: torch.empty(meta[k].size, dtype=meta[k].properties.dtype) for k in weight_keys})
dcp.load(state, storage_reader=reader)
master = state.pop(flat_key)

# BF16 model params, split per layer (the checkpoint stacks the 36 layers).
params = {}
for k, v in state.items():
    if k.startswith("decoder.layers."):
        for i in range(v.shape[0]):
            params[k.replace("decoder.layers.", f"decoder.layers.{i}.")] = v[i]
    else:
        params[k] = v
assert sum(p.numel() for p in params.values()) == master.numel(), "flat buffer does not hold exactly the model params"

# Place each param in the flat buffer: at each offset exactly one remaining param has bf16(master) == its bf16 weight.
probe = 4096
offsets, remaining, o = {}, dict(params), 0
while remaining:
    window = master[o : o + probe].to(torch.bfloat16)
    hits = [n for n, p in remaining.items() if torch.equal(window[: min(probe, p.numel())], p.reshape(-1)[:probe])]
    assert len(hits) == 1, f"offset {o}: {len(hits)} candidate params {hits[:4]}"
    n = hits[0]
    seg = master[o : o + remaining[n].numel()]
    assert torch.equal(seg.to(torch.bfloat16), remaining[n].reshape(-1)), f"{n} does not match its master slice"
    offsets[n] = o
    o += remaining.pop(n).numel()
print(f"placed {len(offsets)} params; bf16(master) == model weights for all of them")

base = {}
for f in glob.glob(f"{base_dir}/*.safetensors"):
    with safe_open(f, "pt") as s:
        for k in s.keys():
            base[k] = s.get_tensor(k) if (".layers." in k and k.endswith("proj.weight")) else None
cfg = json.load(open(f"{base_dir}/config.json"))
heads, groups, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
hidden = cfg["hidden_size"]


def master_of(name):
    p = params[name]
    return master[offsets[name] : offsets[name] + p.numel()].view(p.shape)


rows = []
for layer in range(cfg["num_hidden_layers"]):
    pre = f"decoder.layers.{layer}."
    qkv = master_of(pre + "self_attention.linear_qkv.weight").view(groups, (heads // groups + 2) * hd, hidden)
    q = qkv[:, : heads // groups * hd].reshape(-1, hidden)
    k = qkv[:, heads // groups * hd : (heads // groups + 1) * hd].reshape(-1, hidden)
    v = qkv[:, (heads // groups + 1) * hd :].reshape(-1, hidden)
    gate, up = master_of(pre + "mlp.linear_fc1.weight").chunk(2, dim=0)
    mats = {"q_proj": q, "k_proj": k, "v_proj": v, "o_proj": master_of(pre + "self_attention.linear_proj.weight"),
            "gate_proj": gate, "up_proj": up, "down_proj": master_of(pre + "mlp.linear_fc2.weight")}
    for name, w in mats.items():
        hf = f"model.layers.{layer}.{'self_attn' if name[0] in 'qkvo' else 'mlp'}.{name}.weight"
        dw = w - base[hf].float()
        assert dw.abs().max() < 0.05, f"{hf}: |dW| max {dw.abs().max():.3g}, layout mismatch?"
        s2 = torch.linalg.svdvals(dw).double().pow(2)
        m, n = dw.shape
        total = s2.sum().item()
        row = {"layer": layer, "matrix": name, "m": m, "n": n, "dw_fro": total**0.5, "w_fro": base[hf].float().norm().item(),
               "stable_rank": total / s2[0].item(), "nonzero_frac": (dw != 0).float().mean().item()}
        for r in ranks:
            row[f"rho_{r}"] = s2[:r].sum().item() / total
            row[f"d_{r}"] = r * (m + n) / (m * n)
        rows.append(row)
    print(f"layer {layer}: " + " ".join(f"{x['matrix']} rho16={x['rho_16']:.3f}/d16={x['d_16']:.4f}" for x in rows[-7:]))
json.dump(rows, open(out, "w"), indent=1)
