"""Exact memoization of existing SFT token IDs and masks across repeated epochs.

No change to sample order, batching, truncation, precision, or the underlying
tokenizer/mask algorithm. Cached lists are copied before assigning to Samples.
"""
from collections import OrderedDict
import json
import os

_CACHE = OrderedDict()
_SIGNATURE = None
MAX_ENTRIES = 8192


def tokenize_samples(args, samples):
    global _SIGNATURE
    raw = os.environ.get('RAW_SFT', '0') == '1'
    signature = (str(args.hf_checkpoint), getattr(args, 'loss_mask_type', None), raw)
    if signature != _SIGNATURE:
        _CACHE.clear()
        _SIGNATURE = signature
        # The underlying tokenizers are process globals too. A base transition
        # must reset both layers even if this function is used outside the runner.
        from scripts.local.continual import raw_sft_rollout
        from slime.rollout import sft_rollout
        raw_sft_rollout.TOKENIZER = None
        sft_rollout.TOKENIZER = sft_rollout.PROCESSOR = sft_rollout.MASK_GENERATOR = None
        sft_rollout.SAMPLE_PRINTED = False
    if raw:
        from scripts.local.continual.raw_sft_rollout import tokenize_samples as original
    else:
        from slime.rollout.sft_rollout import tokenize_samples as original
    keys = [json.dumps([s.prompt, s.metadata.get('tools')], ensure_ascii=False) for s in samples]
    missing = {}
    for key, sample in zip(keys, samples, strict=True):
        if key not in _CACHE:
            missing.setdefault(key, sample)
    if missing:
        original(args, list(missing.values()))
        for key, sample in missing.items():
            _CACHE[key] = (tuple(sample.tokens), tuple(sample.loss_mask), sample.response_length, sample.reward)
    for key, sample in zip(keys, samples, strict=True):
        tokens, mask, length, reward = _CACHE[key]
        sample.tokens = list(tokens)
        sample.loss_mask = list(mask)
        sample.response_length = length
        sample.reward = reward
        _CACHE.move_to_end(key)
    while len(_CACHE) > MAX_ENTRIES:
        _CACHE.popitem(last=False)
    return samples


def generate_rollout(args, rollout_id, data_buffer, evaluation=False):
    assert not evaluation
    groups = data_buffer.get_samples(args.rollout_batch_size)
    tokenize_samples(args, [sample for (sample,) in groups])
    return groups
