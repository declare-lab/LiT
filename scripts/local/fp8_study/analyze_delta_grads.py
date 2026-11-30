# Per-layer RL signal from saved Delta selected-coordinate gradients: RMS(grad)/RMS(W) per layer and module,
# and step-to-step cosine of each layer's gradient. Usage: analyze_delta_grads.py RUN_DIR
import glob, os, re, sys, torch
from safetensors import safe_open
from safetensors.torch import load_file
run = sys.argv[1]
files = sorted(glob.glob(f"{run}/delta_grads/step_*.safetensors"))
base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../model/Qwen3-4B-Base")
hf = {}
for f in glob.glob(f"{base}/*.safetensors"):
    with safe_open(f, "pt") as s:
        for k in s.keys():
            if ".layers." in k and k.endswith("proj.weight"):
                t = s.get_tensor(k).float()
                hf[k] = t.pow(2).mean().item(), t.numel()
def w_rms(layer, kind):
    parts = {"linear_qkv": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], "linear_proj": ["self_attn.o_proj"],
             "linear_fc1": ["mlp.gate_proj", "mlp.up_proj"], "linear_fc2": ["mlp.down_proj"]}[kind]
    ms, n = zip(*[hf[f"model.layers.{layer}.{p}.weight"] for p in parts])
    return (sum(m * k for m, k in zip(ms, n)) / sum(n)) ** 0.5
steps = [load_file(f) for f in files]
keys = sorted({k[:-5] for k in steps[0] if k.endswith(".grad")}, key=lambda k: (int(re.search(r"layers\.(\d+)\.", k).group(1)), k))
kinds = ["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"]
table = {}
for k in keys:
    layer = int(re.search(r"layers\.(\d+)\.", k).group(1)); kind = k.split(".")[-1]
    g = torch.stack([s[k + ".grad"] for s in steps])  # [steps, n]
    rel = g.pow(2).mean(1).sqrt() / w_rms(layer, kind)  # per step
    cos = torch.nn.functional.cosine_similarity(g[1:], g[:-1], dim=1) if len(steps) > 1 else torch.tensor([float("nan")])
    table[(layer, kind)] = (rel.mean().item(), cos.mean().item(), rel)
print(f"{len(steps)} steps; columns: RMS(grad)/RMS(W) x1e6 per module, then mean step-to-step cosine (all modules)")
print("layer " + " ".join(f"{k:>11s}" for k in kinds) + "   cos")
for layer in range(36):
    row = [table[(layer, k)][0] * 1e6 for k in kinds]
    print(f"{layer:5d} " + " ".join(f"{v:11.3f}" for v in row) + f"  {sum(table[(layer, k)][1] for k in kinds) / 4:6.3f}")
# Early vs late halves: does the per-layer profile move during training?
half = len(steps) // 2
if half:
    print("\nlayer-group means, first half vs second half of steps (RMS ratio x1e6 averaged over modules; cos)")
    for a, b in [(0, 1), (2, 4), (5, 9), (10, 14), (15, 19), (20, 24), (25, 29), (30, 34), (35, 35)]:
        sel = [(l, k) for l in range(a, b + 1) for k in kinds]
        e = sum(table[x][2][:half].mean().item() for x in sel) / len(sel) * 1e6
        l = sum(table[x][2][half:].mean().item() for x in sel) / len(sel) * 1e6
        c = sum(table[x][1] for x in sel) / len(sel)
        print(f"  {a:2d}-{b:2d}: {e:8.0f} -> {l:8.0f}   cos {c:.3f}")
