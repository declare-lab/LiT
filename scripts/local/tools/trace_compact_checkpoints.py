"""Lossless TRACE archive / reconstruction (CPU only).

pack RUN: verify a LoRA merge against every exported tensor and store sparse
rounding corrections if needed. Delta uses the pre-existing hf_delta archive.
verify RUN: reconstruct every tensor using compact ancestors, checking hashes.
restore RUN OUTPUT: write an ordinary, independently loadable HF model.
No command deletes checkpoints. Native adapters are never modified.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def sha_tensor(t):
    return hashlib.sha256(memoryview(t.contiguous().view(torch.uint8).numpy())).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(p, obj):
    p = Path(p)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(p)


def layout(hf):
    result = {}
    for p in sorted(hf.glob('*.safetensors')):
        with safe_open(p, framework='pt') as f:
            result[p.name] = {'tensors': list(f.keys()), 'metadata': f.metadata() or {}}
    if not result:
        raise ValueError(f'No HF weight shards at {hf}')
    return result


def complete_frozen_assets(run, base):
    """Carry Qwen3.5's unused vision/MTP tensors into the temporary HF export."""
    run, base = Path(run).resolve(), Path(base).resolve()
    index_path = run / 'hf/model.safetensors.index.json'
    index = json.loads(index_path.read_text())
    resolver = Resolver(compact=False)
    try:
        _, base_map = resolver.description(base)
        if not isinstance(base_map, dict) or 'weight_map' in base_map:
            raise ValueError('Expected a materialized input base for export completion')
        # During a sequence the input base always exists in normal HF format.
        if resolver.description(base)[0] != 'hf':
            raise ValueError('Input base must be materialized until packing is complete')
        missing = set(base_map) - set(index['weight_map'])
        if any(not n.startswith(('model.visual.', 'mtp.')) for n in missing):
            raise ValueError(f'Trainer export omitted text weights: {sorted(missing)[:5]}')
        if not missing:
            return
        tensors = {n: resolver.tensor(base, n).contiguous() for n in sorted(missing)}
        shard = 'model-frozen-assets.safetensors'
        save_file(tensors, str(run / 'hf' / shard), metadata={'format': 'pt'})
        index['weight_map'].update({n: shard for n in missing})
        index.setdefault('metadata', {})['total_size'] = index.get('metadata', {}).get('total_size', 0) + sum(t.numel() * t.element_size() for t in tensors.values())
        write_json(index_path, index)
    finally:
        resolver.close()


def lora_merge(base, name, adapter, config):
    module = name.removesuffix('.weight').replace('model.language_model.', 'model.', 1)
    key = 'base_model.model.' + module
    akey, bkey = key + '.lora_A.weight', key + '.lora_B.weight'
    if akey not in adapter:
        return base
    a, b = adapter[akey], adapter[bkey]
    rank = config.get('rank_pattern', {}).get(module, config['r'])
    alpha = config.get('alpha_pattern', {}).get(module, config['lora_alpha'])
    # These archived TRACE runs all use rank 1, ordinary alpha/r scaling,
    # FP32 merge and BF16 rounding at the end of EACH task round.
    if rank != 1 or config.get('use_rslora') or config.get('fan_in_fan_out'):
        raise ValueError('Only the audited rank-1 TRACE format is supported')
    if a.shape != (rank, base.shape[1]) or b.shape != (base.shape[0], rank):
        raise ValueError(f'Adapter shape mismatch: {name}')
    return (base.float() + (b.float() @ a.float()) * (alpha / rank)).to(base.dtype)


def export_base(base, target, name, meta):
    """Record audited Qwen3.5 loader/export casts without altering source weights."""
    if base.shape != target.shape:
        raise ValueError(f'Base shape mismatch: {name}: {base.shape} != {target.shape}')
    if base.dtype != target.dtype:
        # These frozen vectors are FP32 in the released checkpoint but BF16 in
        # the existing trainer export. Preserve that export bit-for-bit, and
        # keep the original (pre-cast) base hash for lineage verification.
        if not (name.startswith('model.language_model.layers.')
                and name.endswith(('.linear_attn.A_log', '.linear_attn.norm.weight'))
                and base.ndim == 1 and base.numel() <= 4096
                and base.dtype == torch.float32 and target.dtype == torch.bfloat16):
            raise ValueError(f'Unaudited base dtype mismatch: {name}: {base.dtype} != {target.dtype}')
        meta.setdefault('export_dtype', {})[name] = 'bfloat16'
        return base.to(torch.bfloat16)
    return base


def restore_export_dtype(tensor, name, meta):
    dtype = meta.get('export_dtype', {}).get(name)
    if dtype is None:
        return tensor
    if dtype != 'bfloat16':
        raise ValueError(f'Unsupported archived export dtype: {dtype}')
    return tensor.to(torch.bfloat16)


class Resolver:
    def __init__(self, compact=True):
        self.compact = compact
        self.stack = ExitStack()
        self.handles, self.models, self.adapters = {}, {}, {}

    def close(self):
        self.stack.close()

    def tensor_file(self, path, name):
        path = str(path)
        if path not in self.handles:
            self.handles[path] = self.stack.enter_context(safe_open(path, framework='pt'))
        return self.handles[path].get_tensor(name)

    def description(self, hf):
        hf = Path(hf).resolve()
        if hf not in self.models:
            run = hf.parent
            kind = None
            for candidate in ('hf_lora', 'hf_delta'):
                if (run / candidate / 'meta.json').exists() and (self.compact or not list(hf.glob('*.safetensors'))):
                    kind = candidate
                    break
            if kind:
                meta = json.loads((run / kind / 'meta.json').read_text())
                for p, digest in meta.get('source_sha256', {}).items():
                    if sha_file(p) != digest:
                        raise ValueError(f'Archive source changed: {p}')
                if kind == 'hf_lora':
                    self.adapters[hf] = load_file(meta['adapter'])
                self.models[hf] = (kind, meta)
            else:
                idx = hf / 'model.safetensors.index.json'
                if idx.exists():
                    wm = json.loads(idx.read_text())['weight_map']
                else:
                    wm = {n: s for s, entry in layout(hf).items() for n in entry['tensors']}
                self.models[hf] = ('hf', wm)
        return self.models[hf]

    def tensor(self, hf, name, ancestors=()):
        hf = Path(hf).resolve()
        if hf in ancestors:
            raise ValueError(f'Circular model lineage: {hf}')
        kind, meta = self.description(hf)
        if kind == 'hf':
            return self.tensor_file(hf / meta[name], name)
        t = self.tensor(meta['base'], name, ancestors + (hf,))
        if kind == 'hf_lora':
            if sha_tensor(t) != meta['base_sha256'][name]:
                raise ValueError(f'Base tensor mismatch: {hf} / {name}')
            t = restore_export_dtype(t, name, meta)
            t = lora_merge(t, name, self.adapters[hf], meta['adapter_config'])
            if name in meta['corrections']:
                p = hf.parent / 'hf_lora/corrections.safetensors'
                t = t.clone()
                t.view(-1)[self.tensor_file(p, name + '.idx').long()] = self.tensor_file(p, name + '.val')
            expected = meta['sha256'][name]
        else:
            if 'base_sha256' in meta and sha_tensor(t) != meta['base_sha256'][name]:
                raise ValueError(f'Delta base tensor mismatch: {hf} / {name}')
            t = restore_export_dtype(t, name, meta)
            expected = meta['sha256'].get(name)
            if expected is not None:
                p = hf.parent / 'hf_delta/delta.safetensors'
                t = t.clone()
                t.view(-1)[self.tensor_file(p, name + '.idx').long()] = self.tensor_file(p, name + '.val')
            expected = meta.get('tensor_sha256', {}).get(name, expected)
        if expected is not None and sha_tensor(t) != expected:
            raise ValueError(f'Restored tensor mismatch: {hf} / {name}')
        return t


def pack(run):
    run = Path(run).resolve()
    out = run / 'hf_lora'
    if (out / 'meta.json').exists():
        return {'run': run.name, 'status': 'already packed'}
    adapters = list(run.glob('hf.megatron/iter_*/adapter/adapter_model.safetensors'))
    if len(adapters) != 1:
        raise ValueError(f'Expected exactly one final adapter: {run}')
    adapter_file = adapters[0]
    config_file = adapter_file.with_name('adapter_config.json')
    config = json.loads(config_file.read_text())
    adapter = load_file(str(adapter_file))
    base = str(Path(config['base_model_name_or_path']).resolve())
    source = {str(p): sha_file(p) for p in (adapter_file, config_file)}
    shards = layout(run / 'hf')
    meta = {'format_version': 1, 'base': base, 'adapter': str(adapter_file),
            'adapter_config': config, 'source_sha256': source, 'layout': shards,
            'base_sha256': {}, 'sha256': {}, 'corrections': [],
            'merge': 'rank1-fp32-alpha-over-r-then-original-dtype-each-round'}
    resolver = Resolver(compact=False)
    corrections = {}
    count, total = 0, 0
    try:
        for shard, info in shards.items():
            with safe_open(run / 'hf' / shard, framework='pt') as f:
                for name in info['tensors']:
                    target = f.get_tensor(name)
                    b = resolver.tensor(base, name)
                    meta['base_sha256'][name] = sha_tensor(b)
                    b = export_base(b, target, name, meta)
                    predicted = lora_merge(b, name, adapter, config)
                    # Compare raw storage bits, including NaNs and signed zero.
                    storage = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[target.element_size()]
                    idx = (predicted.contiguous().view(storage).view(-1) !=
                           target.contiguous().view(storage).view(-1)).nonzero().flatten()
                    total += target.numel()
                    if idx.numel():
                        if (idx.numel() / target.numel() > 0.01 and target.numel() > 1_000_000) or count + idx.numel() > 1_000_000:
                            raise ValueError(f'Unexpected dense merge mismatch in {name}: {idx.numel()}')
                        corrections[name + '.idx'] = idx.to(torch.int32)
                        corrections[name + '.val'] = target.flatten()[idx].clone()
                        meta['corrections'].append(name)
                        count += idx.numel()
                        predicted = predicted.clone()
                        predicted.view(-1)[idx] = corrections[name + '.val']
                    meta['sha256'][name] = sha_tensor(target)
                    if sha_tensor(predicted) != meta['sha256'][name]:
                        raise ValueError(f'Roundtrip failed: {name}')
        # Reject unconsumed A/B names rather than silently losing an adapter.
        all_names = {n.replace('model.language_model.', 'model.', 1) for n in meta['sha256']}
        for name in adapter:
            weight = name.removeprefix('base_model.model.').split('.lora_')[0] + '.weight'
            if weight not in all_names:
                raise ValueError(f'Unconsumed adapter: {name}')
        out.mkdir(exist_ok=True)
        if corrections:
            save_file(corrections, str(out / 'corrections.safetensors'))
            stored = load_file(str(out / 'corrections.safetensors'))
            if any(sha_tensor(stored[n]) != sha_tensor(t) for n, t in corrections.items()):
                raise ValueError('LoRA correction file roundtrip failed')
            meta['source_sha256'][str(out / 'corrections.safetensors')] = sha_file(out / 'corrections.safetensors')
        meta['correction_count'] = count
        meta['total_elements'] = total
        meta['verified_against_original_export'] = True
        write_json(out / 'meta.json', meta)
        return {'run': run.name, 'status': 'verified', 'corrections': count, 'tensors': len(meta['sha256'])}
    finally:
        resolver.close()


def pack_delta(run, base):
    """Archive one sparse task update against its actual input model (4B/8B/9B)."""
    run, base = Path(run).resolve(), str(Path(base).resolve())
    out = run / 'hf_delta'
    if (out / 'meta.json').exists():
        return {'run': run.name, 'status': 'already packed'}
    meta = {'format_version': 2, 'base': base, 'layout': layout(run / 'hf'),
            'sha256': {}, 'base_sha256': {}, 'tensor_sha256': {}, 'changed': 0, 'total': 0}
    resolver = Resolver(compact=False)
    delta = {}
    try:
        for shard, info in meta['layout'].items():
            with safe_open(run / 'hf' / shard, framework='pt') as f:
                for name in info['tensors']:
                    target = f.get_tensor(name)
                    b = resolver.tensor(base, name)
                    meta['base_sha256'][name] = sha_tensor(b)
                    b = export_base(b, target, name, meta)
                    storage = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[target.element_size()]
                    idx = (b.contiguous().view(storage).view(-1) != target.contiguous().view(storage).view(-1)).nonzero().flatten()
                    meta['total'] += target.numel()
                    meta['changed'] += idx.numel()
                    # Large non-sparse changes indicate an incompatible base/conversion.
                    if idx.numel() > max(1_000_000, target.numel() * 0.05):
                        raise ValueError(f'Unexpected dense Delta change: {name}')
                    meta['tensor_sha256'][name] = sha_tensor(target)
                    if idx.numel():
                        delta[name + '.idx'] = idx.to(torch.int32) if target.numel() < 2**31 else idx
                        delta[name + '.val'] = target.flatten()[idx].clone()
                        meta['sha256'][name] = meta['tensor_sha256'][name]
        out.mkdir(exist_ok=True)
        save_file(delta, str(out / 'delta.safetensors'))
        # Read persisted values back and validate every output tensor locally.
        stored = load_file(str(out / 'delta.safetensors'))
        for name, digest in meta['tensor_sha256'].items():
            b = resolver.tensor(base, name)
            b = restore_export_dtype(b, name, meta)
            if name in meta['sha256']:
                b = b.clone()
                b.view(-1)[stored[name + '.idx'].long()] = stored[name + '.val']
            if sha_tensor(b) != digest:
                raise ValueError(f'Delta disk roundtrip failed: {name}')
        meta['verified_against_original_export'] = True
        meta['source_sha256'] = {str(out / 'delta.safetensors'): sha_file(out / 'delta.safetensors')}
        write_json(out / 'meta.json', meta)
        return {'run': run.name, 'status': 'verified', 'changed': meta['changed']}
    finally:
        resolver.close()


def verify(run, output=None):
    run = Path(run).resolve()
    resolver = Resolver(compact=True)
    kind, meta = resolver.description(run / 'hf')
    if kind not in ('hf_lora', 'hf_delta'):
        raise ValueError(f'No compact representation: {run}')
    if output:
        output = Path(output).resolve()
        in_place = output == run / 'hf'
        if in_place and any(output.glob('*.safetensors')):
            raise ValueError('In-place restore refuses to overwrite existing weights')
        if not in_place and output.exists() and any(output.iterdir()):
            raise ValueError('Restore destination must be empty')
        output.mkdir(parents=True, exist_ok=True)
        for p in (run / 'hf').iterdir():
            if not in_place and p.is_file() and p.suffix not in ('.safetensors', '.bin', '.pt'):
                shutil.copy2(p, output / p.name)
    digests = {}
    try:
        for shard, info in meta['layout'].items():
            tensors = {}
            for name in info['tensors']:
                t = resolver.tensor(run / 'hf', name)
                digests[name] = sha_tensor(t)
                if output:
                    tensors[name] = t.contiguous()
            if output:
                save_file(tensors, str(output / shard), metadata=info['metadata'] or None)
        # Full hashes also cover unchanged tensors in old Delta sparse packs.
        proof = {'format': kind, 'status': 'verified', 'tensor_sha256': digests,
                 'compact_meta_sha256': sha_file(run / kind / 'meta.json')}
        write_json(run / kind / 'verification.json', proof)
        return {'run': run.name, 'status': 'verified', 'tensors': len(digests)}
    finally:
        resolver.close()


def prune(run):
    """Remove only a verified round's temporary HF shards; never shared model weights."""
    run = Path(run).resolve()
    repo = Path(__file__).resolve().parents[3]
    if run.parent != repo / 'runs' or not run.name.startswith('trace-') or '-round' not in run.name:
        raise ValueError('Pruning is restricted to TRACE task-round run directories')
    if list(run.glob('hf.megatron/iter_*/*.distcp')):
        raise ValueError('Unexpected full Megatron save; refusing to hide a storage configuration error')
    native = list(run.glob('hf.megatron/iter_*/adapter_checkpoint.json'))
    if len(native) != 1:
        raise ValueError('Expected a final portable-adapter-only checkpoint')
    kind = 'hf_lora' if (run / 'hf_lora/meta.json').exists() else 'hf_delta'
    meta = json.loads((run / kind / 'meta.json').read_text())
    if meta.get('verified_against_original_export') is not True:
        raise ValueError('Archive has not passed a full tensor roundtrip')
    for p, digest in meta.get('source_sha256', {}).items():
        if sha_file(p) != digest:
            raise ValueError(f'Changed archive source: {p}')
    adapter = native[0].parent / ('adapter/adapter_model.safetensors' if kind == 'hf_lora' else 'delta_rl.safetensors')
    if not adapter.is_file():
        raise ValueError('Original per-task adapter must be retained')
    digests = meta['sha256'] if kind == 'hf_lora' else meta['tensor_sha256']
    shards = list((run / 'hf').glob('*.safetensors'))
    if not shards:
        return {'run': run.name, 'status': 'already compact'}
    if {f.name for f in shards} != set(meta['layout']):
        raise ValueError('Unexpected HF shard set')
    files = []
    for f in shards:
        if f.is_symlink() or f.stat().st_nlink != 1:
            raise ValueError('Refusing to remove symlinked/shared weights')
        with safe_open(f, framework='pt') as h:
            if set(h.keys()) != set(meta['layout'][f.name]['tensors']):
                raise ValueError('HF shard tensor set changed')
            for n in h.keys():
                if sha_tensor(h.get_tensor(n)) != digests[n]:
                    raise ValueError(f'HF export changed after packing: {n}')
        files.append({'path': str(f), 'bytes': f.stat().st_size})
    write_json(run / 'hf_prune_manifest.json', {'verified': True, 'files': files})
    for f in shards:
        f.unlink()
    write_json(run / 'ARCHIVED_ADAPTER_ONLY.json', {'format': kind, 'base': meta['base'], 'optimizer_saved': False})
    return {'run': run.name, 'status': 'pruned', 'bytes': sum(f['bytes'] for f in files)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['pack', 'pack-delta', 'verify', 'restore', 'prune'])
    p.add_argument('run')
    p.add_argument('output', nargs='?')
    p.add_argument('--threads', type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if a.command == 'restore' and not a.output:
        p.error('restore requires OUTPUT')
    if a.command == 'pack':
        result = pack(a.run)
    elif a.command == 'pack-delta':
        if not a.output:
            p.error('pack-delta requires the actual input base directory')
        result = pack_delta(a.run, a.output)
    elif a.command == 'prune':
        result = prune(a.run)
    else:
        result = verify(a.run, a.output if a.command == 'restore' else None)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
