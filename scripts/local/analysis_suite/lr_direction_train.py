"""Replay only the final TRACE task from an audited native persistent adapter."""
import os,time
from pathlib import Path
import ray,torch
from safetensors.torch import load_file
from scripts.local.analysis_suite.train import AdapterActor
from scripts.local.trace_pipeline.common import read,write
from slime.backends.megatron_utils.update_weight.common import named_params_and_buffers
from slime.observability.logging_utils import configure_logger,init_tracking,finish_tracking
from slime.ray.placement_group import create_placement_groups,create_rollout_manager,create_training_models
from slime.utils.arguments import parse_args

class ProbeActor(AdapterActor):
    @torch.no_grad()
    def restore_probe(self):
        out=Path(os.environ['SUITE_JOB']);plan=read(out/'plan.json')
        self.capture_round_initialization()
        weights=dict(named_params_and_buffers(self.args,self.model))
        source=Path(plan['source_native']);saved=load_file(str(source/'delta_rl.safetensors'))
        assert set(saved)=={n for n in weights if '.delta_rl.' in n}
        for name,value in saved.items():
            if name.endswith('.values'):weights[name].copy_(value)
            else:assert torch.equal(weights[name].cpu(),value),name
        from slime.backends.megatron_utils.delta_rl import sync_merged_delta_rl_weights
        sync_merged_delta_rl_weights(self.args,self.model)
        result=self.reset_optimizer_only()
        expected=read(Path(plan['reference_sequence'])/'round7/transition.json')['ranks'][0]['optimizer_reset']
        for key in ['parameters_sha256','support_sha256']:assert result[key]==expected[key],key
        assert self.args.lr==float(plan['lr'])
        assert sum(p.numel() for c in self.model for p in c.parameters() if p.requires_grad)==40954
        return dict(result,lr=self.args.lr,native_restored=str(source))

def main(args):
    out=Path(os.environ['SUITE_JOB']);plan=read(out/'plan.json');configure_logger();init_tracking(args)
    pgs=create_placement_groups(args);rollout,_=create_rollout_manager(args,pgs['rollout'])
    group,critic=create_training_models(args,pgs,rollout,actor_cls=ProbeActor)
    assert critic is None and len(group._actor_handlers)==8
    audits=ray.get([a.restore_probe.remote() for a in group._actor_handlers]);write(out/'restore_audit.json',dict(ranks=audits))
    folder=out/'round7';folder.mkdir(exist_ok=True)
    ray.get([a.configure_trace_round.remote(str(folder),args.hf_checkpoint,273,str(Path(plan['data'])/'round7/test.jsonl'),initial=False) for a in group._actor_handlers])
    ray.get(rollout.begin_resident_sft_round.remote(str(Path(plan['data'])/'round7/train.jsonl'),str(folder),str(folder/'hf.megatron')))
    started=time.monotonic()
    for step in range(273):
        batch=ray.get(rollout.generate.remote(step));ray.get(group.async_train(step,batch))
        ray.get(rollout.cleanup_rollout_data.remote(step));group.clear_memory();group.update_weights()
        write(out/'progress.json',dict(task='20Minuten',step=step+1,total_steps=273,seconds=time.monotonic()-started))
    group.save_model(272,force_sync=True)
    from scripts.local.tools.trace_compact_checkpoints import complete_frozen_assets
    complete_frozen_assets(folder,args.hf_checkpoint)
    write(out/'training_complete.json',dict(updates=273,seconds=time.monotonic()-started))
    # Exit trainer before evaluator starts, leaving headroom for the original queue.
    ray.get(rollout.dispose.remote());finish_tracking(args);ray.shutdown()

if __name__=='__main__':
    from scripts.local.analysis_suite.lr_direction_train import main as run
    run(parse_args())
