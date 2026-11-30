"""DAPO training rewards (arXiv 2503.14476): +1/-1 correctness plus soft overlong punishment.

Used through --custom-reward-post-process-path, so it only shapes training rewards;
evaluation keeps the plain 0/1 rule reward. Advantages are then group-normalized
with mean and std, as in DAPO/GRPO.
"""

import os

import torch

# DAPO uses L_max=20480 with a 4096-token buffer, i.e. 20% of the hard limit.
BUFFER_FRACTION = float(os.environ.get("DAPO_OVERLONG_BUFFER_FRACTION", "0.2"))


def overlong_penalty(length, max_length, buffer):
    if length <= max_length - buffer:
        return 0.0
    if length <= max_length:
        return (max_length - buffer - length) / buffer
    return -1.0


def dapo_reward_post_process(args, samples):
    raw = [sample.get_reward_value(args) for sample in samples]
    max_length = args.rollout_max_response_len
    buffer = max(1, int(BUFFER_FRACTION * max_length))
    shaped = [
        (1.0 if r > 0.5 else -1.0) + overlong_penalty(s.response_length, max_length, buffer)
        for r, s in zip(raw, samples, strict=True)
    ]
    n = args.n_samples_per_prompt
    if len(shaped) % n:
        raise ValueError(f"DAPO group normalization needs complete groups: {len(shaped)} samples, n={n}")
    rewards = torch.tensor(shaped, dtype=torch.float).view(-1, n)
    rewards = (rewards - rewards.mean(-1, keepdim=True)) / (rewards.std(-1, keepdim=True) + 1e-6)
    return raw, rewards.flatten().tolist()
