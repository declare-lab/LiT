"""Original raw SFT tokenization with an audit of the exact ordered training batch."""
import hashlib
import json
import os
from pathlib import Path
from scripts.local.continual.raw_sft_rollout import tokenize_samples


def generate_rollout(args, rollout_id, data_buffer, evaluation=False):
    assert not evaluation
    groups = data_buffer.get_samples(args.rollout_batch_size)
    samples = [s for (s,) in groups]
    tokenize_samples(args, samples)
    digest = hashlib.sha256()
    for s in samples:
        digest.update(json.dumps([s.tokens, s.loss_mask], separators=(',', ':')).encode())
    out = Path(os.environ['GEOMETRY_OUT']) / 'batches.jsonl'
    with out.open('a') as f:
        f.write(json.dumps(dict(step=rollout_id+1, count=len(samples), sha256=digest.hexdigest()))+'\n')
    return groups
