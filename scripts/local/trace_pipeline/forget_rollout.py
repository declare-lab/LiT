"""Finite, ordered SFT stream: never cycle B or drop its final partial batch."""
import copy
import os
from pathlib import Path

from scripts.local.continual.cached_sft_rollout import tokenize_samples
from scripts.local.trace_pipeline.common import write


def generate_rollout(args, rollout_id, data_buffer, evaluation=False):
    assert not evaluation and not args.rollout_shuffle
    left = len(data_buffer) - data_buffer.sample_offset
    assert left > 0, 'Finite task stream exhausted; refusing to repeat data'
    take = min(100, left)
    groups = data_buffer.get_samples(take)
    assert data_buffer.epoch_id == 0
    tokenize_samples(args, [s for (s,) in groups])
    # A last batch with < DP samples needs masked padding, never repeated learning.
    while len(groups) < 4:
        sample = copy.deepcopy(groups[-1][0])
        sample.index = max(s[0].index for s in groups) + 1
        sample.remove_sample = True
        groups.append([sample])
    args.global_batch_size = len(groups)
    path = Path(os.environ['FORGET_SEQUENCE']) / 'stream_progress.json'
    write(path, dict(data=args.prompt_data, consumed=data_buffer.sample_offset,
                    unique_stream_length=len(data_buffer), real_batch=take,
                    masked_padding=len(groups) - take, rollout_id=rollout_id))
    return groups
