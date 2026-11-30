"""Use released eval data, excluding normalized prompt overlap with train/test."""
import hashlib
import json
import sys
from pathlib import Path
from transformers import AutoTokenizer


def main():
    out = Path(sys.argv[1]); plan = json.loads((out / 'plan.json').read_text())
    root = out.parents[1]
    raw = root / 'data/raw/trace/TRACE-Benchmark/LLM-CL-Benchmark_5000'
    tok = AutoTokenizer.from_pretrained(plan['jobs'][0]['model'])
    norm = lambda s: ' '.join(s.split())
    def clip(s):
        ids = tok.encode(s, add_special_tokens=False)
        return s if len(ids) <= 1024 else tok.decode(ids[:128] + ids[-896:])
    audit = {}
    for task in plan['jobs'][0]['tasks']:
        paths = {s: raw / task / f'{s}.json' for s in ['train', 'eval', 'test']}
        data = {s: json.loads(p.read_text()) for s, p in paths.items()}
        forbidden = {norm(clip(r['prompt'])) for s in ['train', 'test'] for r in data[s]}
        seen = set(); rows = []; rejected = 0; duplicates = 0
        for index, r in enumerate(data['eval']):
            prompt = clip(r['prompt']); key = norm(prompt)
            if key in forbidden:
                rejected += 1; continue
            if key in seen:
                duplicates += 1; continue
            seen.add(key)
            rows.append(dict(index=index, task=task, messages=[dict(role='user', content=prompt)], answer=r['answer']))
        if task in plan['selection_tasks']:
            assert rows and not (seen & forbidden)
            dest = Path(plan['validation_data']) / task / 'test.jsonl'
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Compatibility filename only; source/split is explicitly official eval.
            dest.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
        else:
            assert task == 'FOMC' and not rows
        audit[task] = dict(original_eval_rows=len(data['eval']), kept=len(rows),
                           overlap_removed=rejected, duplicate_eval_removed=duplicates,
                           normalized_prompt_overlap_after_filter=0,
                           source_sha256={s: hashlib.sha256(p.read_bytes()).hexdigest() for s, p in paths.items()})
    (out / 'validation_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps({t: a['kept'] for t, a in audit.items()}))


if __name__ == '__main__': main()
