"""Lossless sparse diff of a merged HF checkpoint against its base model.

A Delta run's merged checkpoint differs from the base only at the selected coordinates, so
<run>/hf/model-*.safetensors (about 8 GB for Qwen3-4B) can be stored as the changed entries only:
<run>/hf_delta/delta.safetensors ("<tensor>.idx" int32 flat indices, "<tensor>.val" the merged values) and
<run>/hf_delta/meta.json (base path, shard layout, SHA-256 of every changed tensor of the original).

  pack RUN_DIR [...]        write hf_delta/ (the hf/ shards are not touched). A checkpoint whose diff is not sparse
                            (more than --max-frac of the weights changed, e.g. a merged LoRA) is reported and skipped.
                            Every written diff is read back, applied to the base and checked against the SHA-256.
  verify RUN_DIR [...]      base + hf_delta -> SHA-256 check only (works after the shards were deleted).
  restore RUN_DIR OUT_DIR   rebuild the model-*.safetensors shards (same tensors per shard, bit-identical tensors).

--jobs N packs N runs in parallel (each worker keeps one base model in memory, about 8 GB).
"""

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[3]
BASES = [ROOT / "model/Qwen3-4B-Base", ROOT / "model/Qwen3-4B-Instruct-2507", ROOT / "model/Qwen3-4B"]
_base_cache = {}


def shards(d):
    return sorted(Path(d).glob("model-*.safetensors")) or sorted(Path(d).glob("model.safetensors"))


def load_base(path):
    path = str(path)
    if path not in _base_cache:
        _base_cache.clear()
        tensors = {}
        for f in shards(path):
            tensors.update(load_file(str(f)))
        _base_cache[path] = tensors
    return _base_cache[path]


def bits(t):
    """Integer view of the raw bits (exact comparison, NaN-safe)."""
    return t.contiguous().view({1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def sha(t):
    return hashlib.sha256(bits(t).numpy().tobytes()).hexdigest()


def pick_base(run):
    """The candidate base whose first shard's tensors differ least from the run's."""
    first = load_file(str(shards(run / "hf")[0]))
    best = None
    for base in BASES:
        if not shards(base):
            continue
        with_names = {}
        for f in shards(base):
            with safe_open(str(f), "pt") as h:
                for name in h.keys():
                    if name in first:
                        with_names[name] = h.get_tensor(name)
        if set(with_names) != set(first) or any(with_names[n].shape != first[n].shape for n in first):
            continue
        changed = sum(int((bits(first[n]) != bits(with_names[n])).sum()) for n in first)
        total = sum(t.numel() for t in first.values())
        if best is None or changed / total < best[1]:
            best = (base, changed / total)
    return best


def apply(base, delta, name):
    out = base[name].clone()
    out.view(-1)[delta[name + ".idx"].long()] = delta[name + ".val"]
    return out


def check(run, base, meta):
    delta = load_file(str(run / "hf_delta/delta.safetensors"))
    for name, digest in meta["sha256"].items():
        if sha(apply(base, delta, name)) != digest:
            return f"SHA-256 mismatch at {name}"
    return None


def pack(run, max_frac):
    run = Path(run)
    out = run / "hf_delta"
    if (out / "meta.json").exists():
        return f"{run.name}\talready packed"
    if not shards(run / "hf"):
        return f"{run.name}\tno hf shards"
    picked = pick_base(run)
    if picked is None:
        return f"{run.name}\tSKIP no base with the same tensors"
    base_path, frac = picked
    if frac > max_frac:
        return f"{run.name}\tSKIP dense (first shard: {frac:.1%} of the weights differ from {base_path.name})"
    base = load_base(base_path)
    delta, digests, layout, changed, total, size = {}, {}, {}, 0, 0, 0
    for f in shards(run / "hf"):
        with safe_open(str(f), "pt") as h:
            layout[f.name] = {"tensors": list(h.keys()), "metadata": h.metadata() or {}}
        size += f.stat().st_size
        for name, t in load_file(str(f)).items():
            b = base.get(name)
            if b is None or b.shape != t.shape or b.dtype != t.dtype:
                return f"{run.name}\tSKIP tensor {name} has no counterpart in {base_path.name}"
            total += t.numel()
            idx = (bits(t).view(-1) != bits(b).view(-1)).nonzero().squeeze(1)
            if idx.numel():
                changed += idx.numel()
                delta[name + ".idx"] = idx.to(torch.int32) if t.numel() < 2**31 else idx
                delta[name + ".val"] = t.contiguous().view(-1)[idx].clone()
                digests[name] = sha(t)
    if changed / total > max_frac:
        return f"{run.name}\tSKIP dense ({changed / total:.1%} of the weights differ from {base_path.name})"
    out.mkdir(exist_ok=True)
    save_file(delta, str(out / "delta.safetensors"))
    meta = {"base": str(base_path), "changed": changed, "total": total, "shards_bytes": size,
            "layout": layout, "sha256": digests}
    error = check(run, base, meta)
    if error:
        (out / "delta.safetensors").unlink()
        return f"{run.name}\tFAILED {error}"
    (out / "meta.json").write_text(json.dumps(meta))
    packed = (out / "delta.safetensors").stat().st_size
    return (f"{run.name}\tOK base={base_path.name} changed={changed} ({changed / total:.4%}) "
            f"tensors={len(digests)} {size / 1e9:.2f}G -> {packed / 1e6:.1f}M verified")


def verify(run):
    run = Path(run)
    meta = json.loads((run / "hf_delta/meta.json").read_text())
    error = check(run, load_base(meta["base"]), meta)
    return f"{run.name}\t{'FAILED ' + error if error else 'OK ' + str(len(meta['sha256'])) + ' tensors'}"


def restore(run, out_dir):
    run, out_dir = Path(run), Path(out_dir)
    meta = json.loads((run / "hf_delta/meta.json").read_text())
    base = load_base(meta["base"])
    delta = load_file(str(run / "hf_delta/delta.safetensors"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for shard, info in meta["layout"].items():
        tensors = {}
        for name in info["tensors"]:
            tensors[name] = apply(base, delta, name) if name in meta["sha256"] else base[name]
            if name in meta["sha256"] and sha(tensors[name]) != meta["sha256"][name]:
                raise RuntimeError(f"SHA-256 mismatch at {name}")
        save_file(tensors, str(out_dir / shard), metadata=info["metadata"] or None)
    return f"{run.name}\trestored {len(meta['layout'])} shards to {out_dir}"


def _pack(args):
    try:
        return pack(*args)
    except Exception as e:  # one bad run must not stop the batch
        return f"{Path(args[0]).name}\tERROR {type(e).__name__}: {e}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["pack", "verify", "restore"])
    p.add_argument("paths", nargs="+")
    p.add_argument("--max-frac", type=float, default=0.05)
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 8) // max(a.jobs, 1) // 4))
    if a.command == "restore":
        print(restore(a.paths[0], a.paths[1]))
        sys.exit()
    if a.command == "verify":
        for path in a.paths:
            print(verify(path), flush=True)
        sys.exit()
    work = [(path, a.max_frac) for path in a.paths]
    if a.jobs == 1:
        for item in work:
            print(_pack(item), flush=True)
    else:
        with ProcessPoolExecutor(a.jobs) as pool:
            for line in pool.map(_pack, work):
                print(line, flush=True)
