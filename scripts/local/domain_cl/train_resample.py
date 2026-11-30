"""DP4 resident sequential domain SFT with generation gates and exact epoch accounting."""
import json
import os
import time
from pathlib import Path
import ray
import torch
from scripts.local.continual.resident_sft import ResidentSFTActor,write
from slime.observability.logging_utils import configure_logger,finish_tracking,init_tracking
from slime.ray.placement_group import create_placement_groups,create_rollout_manager,create_training_models
from slime.utils.arguments import parse_args

class OriginalDomainActor(ResidentSFTActor):
    def configure_round(self,folder,base,test_path,initial):
        if not initial:self.set_round_output(folder,base)
        os.environ['SLIME_SFT_TEST_DATA']=test_path
        if hasattr(self,'_sft_test_tasks'):del self._sft_test_tasks
        count=sum(p.numel() for c in self.model for p in c.parameters() if p.requires_grad)
        assert count==int(os.environ['DOMAIN_EXPECTED_PARAMS']),(count,os.environ['DOMAIN_EXPECTED_PARAMS'])
        return dict(trainable_parameters=count,lr=self.args.lr,seed=self.args.seed,
                    coordinate_seed=self.args.delta_rl_random_seed,lora_seed=self.args.lora_init_seed,pid=os.getpid())


class DomainActor(OriginalDomainActor):
    def capture_round_initialization(self):
        from scripts.local.domain_cl.resample import state_signature
        result=super().capture_round_initialization()
        self._task_index=0
        self._task_signature=state_signature(self.model,'lora' if self.args.lora_rank else 'delta')
        result.update(task_index=0,task_seed=42,adapter_signature=self._task_signature)
        return result

    @torch.no_grad()
    def merge_and_reset(self):
        from scripts.local.domain_cl.resample import refresh,task_seeds
        previous_signature=self._task_signature
        result=super().merge_and_reset()
        self._task_index+=1
        seed=task_seeds()[self._task_index]
        changes=refresh(self.model,self.args,seed)
        assert changes['after']['sha256']!=previous_signature['sha256']
        self._task_signature=changes['after']
        # The parent constructed fresh Adam before sampling the new A; synchronize master copies.
        self.optimizer.reload_model_params()
        self.weights_backuper.backup('actor')
        for opt in getattr(self.optimizer,'chained_optimizers',[self.optimizer]):
            assert opt.optimizer is None or not opt.optimizer.state
        result.update(reused_sparse_indices=False,task_index=self._task_index,task_seed=seed,
            previous_task_signature=previous_signature,adapter_signature=self._task_signature,resampling=changes)
        signatures=[None]*torch.distributed.get_world_size()
        torch.distributed.all_gather_object(signatures,self._task_signature)
        assert all(s==signatures[0] for s in signatures),'DP replicas have different adapters/supports'
        return result

    def configure_round(self,*args):
        from scripts.local.domain_cl.resample import task_seeds
        result=super().configure_round(*args)
        result.update(task_index=self._task_index,task_seed=task_seeds()[self._task_index],
            adapter_signature=self._task_signature,fresh_support_each_task=not bool(self.args.lora_rank))
        return result


def main(args):
    from scripts.local.tools import trace_compact_checkpoints as compact
    configure_logger();sequence=Path(os.environ['DOMAIN_SEQUENCE']);plan=json.loads((sequence/'plan.json').read_text())
    assert args.num_rollout==235 and args.global_batch_size==args.rollout_batch_size==64
    assert args.lr==2e-4 and args.seed==args.rollout_seed==42
    pgs=create_placement_groups(args);init_tracking(args)
    rollout,_=create_rollout_manager(args,pgs['rollout'])
    group,critic=create_training_models(args,pgs,rollout,actor_cls=DomainActor)
    actors=group._actor_handlers;assert critic is None and len(actors)==4
    def collective(method,*values):return ray.get([getattr(a,method).remote(*values) for a in actors])
    identities=collective('capture_round_initialization');base=args.hf_checkpoint
    assert all(i['adapter_signature']==identities[0]['adapter_signature'] for i in identities)
    def gate(k):
        group.clear_memory()
        write(sequence/'eval_gate.json',dict(round=k,phase='waiting'))
        write(sequence/'train_progress.json',dict(round=k,phase='evaluation'))
        while not (sequence/'eval'/f'round{k}'/'complete.json').exists():
            if (sequence/'evaluation_failed.json').exists():raise RuntimeError('Evaluation failed; stopping at task boundary')
            time.sleep(2)
        write(sequence/'eval_gate.json',dict(round=k,phase='completed'))
    gate(-1)
    for k,task in enumerate(plan['tasks']):
        folder=sequence.parent/f'{sequence.name}-round{k}';folder.mkdir(exist_ok=True)
        assert not (folder/'test_nll.jsonl').exists(),'Refuse historical/partial overwrite'
        data=Path(plan['data'])/f'round{k}'
        if k:
            changes=collective('merge_and_reset');checks=collective('verify_export',base)
            for c,v,ident in zip(changes,checks,identities,strict=True):
                assert c['pid']==ident['pid'];c.update(v)
            write(folder/'resident_transition.json',dict(ranks=changes))
        settings=collective('configure_round',str(folder),base,str(data/'test.jsonl'),k==0)
        if k:ray.get(rollout.begin_resident_sft_round.remote(str(data/'train.jsonl'),str(folder),str(folder/'hf.megatron')))
        os.environ['SLIME_RUN_DIR']=str(folder)
        write(folder/'effective_settings.json',dict(task=task,method=plan['method'],ranks=settings,batch=64,
            tail_batch=24,epochs=3,examples=15000,updates=235,data_parallel_size=4,resident=True,base=base))
        refs=ray.get(rollout.sft_test_data.remote(str(data/'test.jsonl')))
        group.sft_test_nll(0,refs)
        started=time.monotonic()
        for step in range(235):
            write(sequence/'train_progress.json',dict(round=k,task=task,phase='training',step=step,total_steps=235,examples=min(step*64,15000)))
            batch=ray.get(rollout.generate.remote(step));ray.get(group.async_train(step,batch))
            ray.get(rollout.cleanup_rollout_data.remote(step));group.clear_memory();group.update_weights()
        group.sft_test_nll(15000,refs)
        group.save_model(234,force_sync=True);ray.get(rollout.save.remote(234))
        compact.complete_frozen_assets(folder,base)
        assert list(folder.glob('hf.megatron/iter_*/adapter_checkpoint.json'))
        assert not list(folder.glob('hf.megatron/iter_*/*.distcp'))
        write(folder/'training_complete.json',dict(round=k,task=task,updates=235,examples=15000,base=base,seconds=time.monotonic()-started))
        base=str(folder/'hf');gate(k)
    write(sequence/'training_complete.json',dict(rounds=4,updates=940,examples=60000))
    write(sequence/'train_progress.json',dict(round=3,phase='completed'))
    ray.get(rollout.dispose.remote());finish_tracking(args);ray.shutdown()

if __name__=='__main__':main(parse_args())
