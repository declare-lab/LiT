"""Full FT prefix and Py150 geometry snapshots, isolated from completed PEFT runs."""
import hashlib
import json
import os
from pathlib import Path
import time

import ray
import torch
from safetensors.torch import save_file
from scripts.local.continual.trace_full_resident import FullTraceResidentActor
from scripts.local.continual.resident_sft import write
from scripts.local.tools.trace_geometry_train import POINTS
from slime.backends.megatron_utils.update_weight.common import named_params_and_buffers
from slime.observability.logging_utils import configure_logger,init_tracking,finish_tracking
from slime.ray.placement_group import create_placement_groups,create_rollout_manager,create_training_models
from slime.utils.arguments import parse_args


class FullGeometryActor(FullTraceResidentActor):
    def initialize_geometry(self):
        result=self.capture_round_initialization()
        self.out=Path(os.environ['GEOMETRY_OUT'])
        self.stage=-1;self.calls=[0]*4
        import slime.backends.megatron_utils.model as training
        original=training.train_one_step
        def wrapped(*args,**kwargs):
            step=int(args[1])+1
            assert int(args[2])==0
            self.calls[self.stage]+=1
            if self.stage==3 and step in POINTS:self.snapshot(f'{step:03d}_before')
            result=original(*args,**kwargs)
            if self.stage==3 and step in POINTS:self.snapshot(f'{step:03d}_after')
            return result
        training.train_one_step=wrapped
        return result

    def setup_stage(self,stage,steps,folder):
        self.stage=stage
        result=self.configure_trace_round(folder,self.args.hf_checkpoint,steps,
                         str(Path(self.args.hf_checkpoint).parents[1]/'data/trace'/f'round{stage}'/'test.jsonl'),initial=False)
        if stage:
            result['reset']=self.merge_and_reset()
        if stage==3:self.snapshot('000_initial')
        return result

    @torch.no_grad()
    def snapshot(self,name):
        from slime.backends.megatron_utils.update_weight.hf_weight_iterator_direct import HfWeightIteratorDirect
        path=self.out/'snapshots'/f'{name}.safetensors'
        path.parent.mkdir(exist_ok=True)
        assert not path.exists(),path
        iterator=HfWeightIteratorDirect(self.args,self.model,
                    type(self.hf_config).__name__.lower() if self.args.model_name is None else self.args.model_name,
                    None,transform_ue8m0=False)
        tensors={}
        for chunk in iterator.get_hf_weight_chunks(dict(named_params_and_buffers(self.args,self.model)),progress_desc='Full geometry snapshot'):
            if torch.distributed.get_rank()==0:
                for key,value in chunk:tensors[key]=value.detach().cpu().contiguous()
        if torch.distributed.get_rank()==0:
            count=sum(t.numel() for t in tensors.values())
            assert count==int(os.environ['TRACE_EXPECTED_PARAMS']),(count,len(tensors))
            save_file(tensors,path)
            hashes={key:hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest() for key,value in tensors.items()}
            write(path.with_suffix('.json'),dict(tensors=len(tensors),parameters=count,tensor_sha256=hashes))
        torch.distributed.barrier()

    def completed(self):
        expected=[1,1,1,1] if os.environ.get('GEOMETRY_SMOKE')=='1' else [195,117,273,195]
        assert self.calls==expected,self.calls
        return dict(updates=self.calls,parameters=sum(p.numel() for chunk in self.model for p in chunk.parameters() if p.requires_grad))


def main(args):
    configure_logger();out=Path(os.environ['GEOMETRY_OUT']);init_tracking(args)
    pgs=create_placement_groups(args)
    rollout,_=create_rollout_manager(args,pgs['rollout'])
    group,critic=create_training_models(args,pgs,rollout,actor_cls=FullGeometryActor)
    assert critic is None
    actors=group._actor_handlers
    def collective(name,*values):return ray.get([getattr(a,name).remote(*values) for a in actors])
    write(out/'initialization_audit.json',dict(ranks=collective('initialize_geometry')))
    started=time.monotonic()
    for stage,(task,steps) in enumerate(zip(['C-STANCE','FOMC','MeetingBank','Py150'],[195,117,273,195],strict=True)):
        folder=out/f'round{stage}';folder.mkdir(exist_ok=True)
        write(folder/'settings.json',dict(task=task,ranks=collective('setup_stage',stage,steps,str(folder))))
        data=Path(args.hf_checkpoint).parents[1]/'data/trace'/f'round{stage}'/'train.jsonl'
        # Use exactly the same stage data source recreation as the PEFT replay.
        ray.get(rollout.begin_resident_sft_round.remote(str(data),str(folder),str(folder/'unused_save')))
        for step in range(1 if os.environ.get('GEOMETRY_SMOKE')=='1' else steps):
            batch=ray.get(rollout.generate.remote(step))
            ray.get(group.async_train(step,batch))
            ray.get(rollout.cleanup_rollout_data.remote(step))
            group.clear_memory();group.update_weights()
            write(out/'progress.json',dict(stage=stage,task=task,step=step+1,total=steps,seconds=time.monotonic()-started))
        if stage<2:collective('snapshot',f'prefix_round{stage}')
        write(folder/'complete.json',dict(task=task,updates=steps))
    write(out/'complete.json',dict(ranks=collective('completed'),seconds=time.monotonic()-started))
    ray.get(rollout.dispose.remote());finish_tracking(args);ray.shutdown()


if __name__=='__main__':
    from scripts.local.tools.trace_geometry_full_train import main as run_main
    run_main(parse_args())
