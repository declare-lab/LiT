"""Isolated SimpleQA geometry / persistent TRACE budget trainer."""
import copy,json,os,random,time
from pathlib import Path
import numpy as np
import ray,torch
from scripts.local.trace_persistent_sweep.train import TraceResidentActor
from scripts.local.continual.trace_full_resident import FullTraceResidentActor
from scripts.local.tools.trace_geometry_train import GeometryActor
from scripts.local.tools.trace_geometry_full_train import FullGeometryActor
from scripts.local.trace_pipeline.common import read,write
from slime.observability.logging_utils import configure_logger,init_tracking,finish_tracking
from slime.ray.placement_group import create_placement_groups,create_rollout_manager,create_training_models
from slime.utils.arguments import parse_args

class Instrumentation:
    def initialize_suite(self):
        self.out=Path(os.environ['SUITE_JOB']);self.plan=read(self.out/'plan.json')
        identity=self.capture_round_initialization()
        if self.plan.get('backend')=='dense-gather':
            from scripts.local.analysis_suite.merged_memory import verify_gradients
            identity['selected_gradient_preflight']=verify_gradients()
        assert self.args.lr==float(self.plan['lr'])
        assert self.args.seed==self.args.rollout_seed==42
        assert sum(p.numel() for c in self.model for p in c.parameters() if p.requires_grad)==self.plan['trainable_parameters']
        self.geometry_out=self.out;self.calls=0
        points=set(self.plan['points'])
        if points:
            import slime.backends.megatron_utils.model as training
            original=training.train_one_step
            def wrapped(*args,**kwargs):
                step=int(args[1])+1
                assert int(args[2])==0,'One optimizer step per rollout required'
                self.calls+=1
                if step in points:self.take_snapshot(step,'before')
                result=original(*args,**kwargs)
                if step in points:self.take_snapshot(step,'after')
                return result
            training.train_one_step=wrapped
            self.take_snapshot(0,'initial')
        return dict(identity,lr=self.args.lr,parameters=self.plan['trainable_parameters'],rank1_alpha2=self.args.lora_rank==1 and self.args.lora_alpha==2 if self.args.lora_rank else None)
    def begin_suite_stage(self,k,steps,folder,test):
        result=self.configure_trace_round(folder,self.args.hf_checkpoint,steps,test,initial=False)
        if k:result['optimizer_reset']=self.merge_and_reset() if self.plan['method']=='full' else self.reset_optimizer_only()
        return result
    def finish_suite(self):
        if self.plan['points']:assert self.calls==sum(self.plan['steps'])
        return dict(optimizer_steps=self.calls,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())

class AdapterActor(Instrumentation,TraceResidentActor):
    def init(self,args,*a,**kw):
        plan=read(Path(os.environ['SUITE_JOB'])/'plan.json')
        if plan['kind']=='trace' and args.delta_rl_density:
            from scripts.local.analysis_suite.merged_memory import install
            install()
        return super().init(args,*a,**kw)
    def capture_round_initialization(self):
        # Persistent training never resets to initial A/B or values. Avoid the
        # legacy redundant clone (16 GiB at the largest sparse budget).
        a=self.args
        assert a.debug_train_only and not a.offload_train and a.seed==42
        assert torch.distributed.get_world_size()==int(os.environ['SLIME_RESIDENT_DP'])
        if a.lora_rank:assert a.lora_rank==1 and a.lora_alpha==2 and a.lora_init_seed==42
        else:assert a.delta_rl_selection=='random' and a.delta_rl_random_seed==42 and a.delta_rl_execution=='merged'
        self._cpu_rng=torch.get_rng_state();self._cuda_rng=torch.cuda.get_rng_state()
        self._python_rng=random.getstate();self._numpy_rng=np.random.get_state()
        from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
        self._tracker_rng=copy.deepcopy(get_cuda_rng_tracker().get_states())
        self._original_base=a.hf_checkpoint;self._fixed_signature=self.signature()
        return dict(pid=os.getpid(),optimizer_reset_preflight=self.reset_optimizer_only())
    def take_snapshot(self,step,side):GeometryActor.snapshot(self,step,side)

class FullActor(Instrumentation,FullTraceResidentActor):
    def take_snapshot(self,step,side):FullGeometryActor.snapshot(self,f'{step:03d}_{side}')

def main(args):
    out=Path(os.environ['SUITE_JOB']);plan=read(out/'plan.json')
    assert not (out/'training_complete.json').exists()
    configure_logger();init_tracking(args);pgs=create_placement_groups(args)
    rollout,_=create_rollout_manager(args,pgs['rollout'])
    group,critic=create_training_models(args,pgs,rollout,actor_cls=FullActor if plan['method']=='full' else AdapterActor)
    assert critic is None and len(group._actor_handlers)==plan['dp']
    def call(name,*vals):return ray.get([getattr(a,name).remote(*vals) for a in group._actor_handlers])
    write(out/'initialization_audit.json',dict(ranks=call('initialize_suite')))
    started=time.monotonic()
    for k,(task,steps) in enumerate(zip(plan['tasks'],plan['steps'],strict=True)):
        folder=out/f'round{k}';folder.mkdir(exist_ok=True)
        data=Path(plan['data'])/f'round{k}'
        write(folder/'transition.json',dict(ranks=call('begin_suite_stage',k,steps,str(folder),str(data/'test.jsonl'))))
        ray.get(rollout.begin_resident_sft_round.remote(str(data/'train.jsonl'),str(folder),str(folder/'hf.megatron')))
        refs=None
        if plan['kind']=='simpleqa':
            refs=ray.get(rollout.sft_test_data.remote(str(data/'test.jsonl')))
            group.sft_test_nll(0,refs)
        for step in range(steps):
            batch=ray.get(rollout.generate.remote(step));ray.get(group.async_train(step,batch))
            interval=34 if plan['kind']=='simpleqa' else 50
            if refs is not None and ((step+1)%interval==0 or step+1==steps):group.sft_test_nll((step+1)*128,refs)
            ray.get(rollout.cleanup_rollout_data.remote(step));group.clear_memory();group.update_weights()
            write(out/'progress.json',dict(task=task,round=k,step=step+1,total_steps=steps,seconds=time.monotonic()-started))
        group.save_model(steps-1,force_sync=True)
        from scripts.local.tools import trace_compact_checkpoints as compact
        compact.complete_frozen_assets(folder,args.hf_checkpoint)
        write(folder/'training_complete.json',dict(task=task,updates=steps))
        if plan['kind']=='trace':
            group.clear_memory();write(out/'eval_gate.json',dict(round=k))
            deadline=time.monotonic()+21600
            while not (out/'eval'/f'round{k}'/'complete.json').exists():
                assert not (out/'evaluation_failed.json').exists(),'Evaluation failed'
                assert time.monotonic()<deadline,'Evaluation gate timeout'
                time.sleep(5)
    write(out/'training_complete.json',dict(ranks=call('finish_suite'),seconds=time.monotonic()-started))
    ray.get(rollout.dispose.remote());finish_tracking(args);ray.shutdown()

if __name__=='__main__':
    from scripts.local.analysis_suite.train import main as run
    run(parse_args())
