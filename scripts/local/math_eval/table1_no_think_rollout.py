"""Text-only adapter for preformatted evaluation inputs, including Qwen3.5.

Qwen3.5 has an HF vision processor. Dataset otherwise requires conversation
lists when that processor is present, although these six benchmarks are text.
Disable only that unused processor inside this evaluation worker; retain the
original tokenizer, generator, sampling parameters, native adapters and RM.
"""


def generate_rollout(args, rollout_id, data_source, evaluation=False):
    assert evaluation and args.num_rollout == 0
    assert all(c.apply_chat_template is False and not c.multimodal_keys for c in args.eval_datasets)
    from slime.rollout import sglang_rollout as rollout
    original = rollout.load_processor
    rollout.load_processor = lambda *a, **kw: None
    try:
        return rollout.generate_rollout(args, rollout_id, data_source, evaluation=True)
    finally:
        rollout.load_processor = original
