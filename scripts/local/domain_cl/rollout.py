"""Exact 15,000-example SFT pass: 234 full batches and one 24-example tail."""
from scripts.local.continual.cached_sft_rollout import tokenize_samples as cached

def tokenize_samples(args,samples):
    # NLL uses all 500 fixed test examples in one DP schedule, without dropping 52.
    args.global_batch_size=len(samples)
    return cached(args,samples)

def generate_rollout(args,rollout_id,data_buffer,evaluation=False):
    assert not evaluation and 0 <= rollout_id < 235
    n=min(64,15000-rollout_id*64)
    args.rollout_batch_size=args.global_batch_size=n
    groups=data_buffer.get_samples(n)
    assert len(groups)==n
    tokenize_samples(args,[s for (s,) in groups])
    return groups
