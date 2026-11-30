"""Evaluation-only entry point for the Table 1 empty-think ablation.

Use the original checkpoint/adapter rollout path, with num_rollout=0 to avoid
constructing an optimizer. No training or checkpoint saves are performed.
"""
import json
import os
from pathlib import Path

import ray

from slime.observability.logging_utils import configure_logger, finish_tracking, init_tracking
from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args


def validate(args):
    assert args.num_rollout == 0 and args.no_load_optim and args.no_load_rng
    assert args.seed == args.rollout_seed == 42
    assert args.eval_function_path == 'scripts.local.math_eval.table1_no_think_rollout.generate_rollout'
    assert args.actor_num_gpus_per_node == args.rollout_num_gpus_per_engine == 1
    assert args.offload_train
    assert args.bf16 and not getattr(args, 'fp8_format', None)
    from slime.backends.megatron_utils.lora import validate_lora_checkpoint
    from slime.backends.megatron_utils.delta_rl import validate_delta_rl_checkpoint
    validate_lora_checkpoint(args, args.load)
    validate_delta_rl_checkpoint(args, args.load)
    assert len(args.eval_datasets) == 6
    for c in args.eval_datasets:
        assert c.temperature == 1.0 and c.top_p == .95 and c.top_k == -1
        assert c.max_response_len == 16384 and c.rm_type == 'math'
        assert c.apply_chat_template is False
        for line in Path(c.path).read_text().splitlines():
            row = json.loads(line)
            assert row['prompt'].endswith('<|im_start|>assistant\n')
            assert '<think>\n\n</think>' not in row['prompt']


def evaluate(args):
    validate(args)
    out = Path(os.environ['SLIME_RUN_DIR'])
    if os.environ.get('TABLE1_VALIDATE_ONLY') == '1':
        (out / 'arguments_validated.json').write_text(json.dumps(vars(args), indent=2, default=str))
        print('TABLE1_ARGUMENTS_VALIDATED', flush=True)
        return
    source = Path(args.load)
    base = os.environ.get('SLIME_EVAL_BASE') == '1'
    if base:
        assert source.resolve() == Path(args.hf_checkpoint).resolve()
        assert not getattr(args, 'delta_rl_density', 0)
        assert (source / 'config.json').exists()
        args.skip_eval_before_train = False
    else:
        assert (source / 'latest_checkpointed_iteration.txt').read_text().strip() == '99'
    configure_logger()
    pgs = create_placement_groups(args)
    init_tracking(args)
    manager, _ = create_rollout_manager(args, pgs['rollout'])
    try:
        actor, critic = create_training_models(args, pgs, manager)
        assert critic is None and args.start_rollout_id == (0 if base else 100)
        if args.offload_rollout:
            ray.get(manager.onload_weights.remote())
        actor.update_weights()
        if args.offload_rollout:
            ray.get(manager.onload_kv.remote())
        manifest = dict(checkpoint=str(source if base else source / 'iter_0000099'),
                        completed_training_updates=0 if base else 100,
                        additional_training_updates=0, optimizer_created=False,
                        seed=args.seed, rollout_seed=args.rollout_seed,
                        lora_rollout=getattr(args, 'lora_rollout', None),
                        delta_execution=getattr(args, 'delta_rl_execution', None),
                        checkpoint_coordinate_seed=getattr(args, 'delta_rl_random_seed', None),
                        precision='bfloat16', gpu=os.environ['CUDA_VISIBLE_DEVICES'],
                        datasets=[vars(c) for c in args.eval_datasets])
        (out / 'loaded_checkpoint.json').write_text(json.dumps(manifest, indent=2, default=str))
        print('TABLE1_CHECKPOINT_LOADED', json.dumps(manifest, default=str), flush=True)
        ray.get(manager.eval.remote(0 if base else 99))
        (out / 'evaluation_finished.json').write_text(json.dumps(dict(success=True)))
    finally:
        ray.get(manager.dispose.remote())
        finish_tracking(args)
        ray.shutdown()


if __name__ == '__main__':
    evaluate(parse_args())
