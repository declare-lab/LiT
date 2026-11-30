"""New adapter initialization/support at each task; master seed42, distinct task sub-seeds."""
import hashlib
import math
import random
import torch


def task_seeds():
    rng=random.Random(42)
    return [42]+[rng.randrange(1,2**31) for _ in range(3)]


def state_signature(model,method):
    from slime.backends.megatron_utils.lora import LowRankBranch
    h=hashlib.sha256();count=0
    for k,chunk in enumerate(model):
        for name,module in chunk.named_modules():
            if method=='delta':
                adapter=getattr(module,'delta_rl',None)
                if adapter is None:continue
                value=adapter.linear_indices
            else:
                if not isinstance(module,LowRankBranch):continue
                value=module.A
            h.update(f'{k}/{name}'.encode());h.update(value.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
            count+=value.numel()
    assert count>0
    return dict(sha256=h.hexdigest(),elements=count)


@torch.no_grad()
def refresh(model,args,seed):
    """Called only AFTER previous updates were merged and a zero-update adapter installed."""
    from slime.backends.megatron_utils.lora import LowRankBranch
    from slime.backends.megatron_utils.delta_rl import finalize_delta_rl
    method='lora' if args.lora_rank else 'delta'
    before=state_signature(model,method)
    if method=='lora':
        args.lora_init_seed=seed
        devices=[torch.cuda.current_device()] if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            for chunk in model:
                for module in chunk.modules():
                    if isinstance(module,LowRankBranch):
                        assert not torch.count_nonzero(module.B)
                        torch.nn.init.kaiming_uniform_(module.A,a=math.sqrt(5))
                        module.B.zero_()
        overlap=None;total=None
    else:
        args.delta_rl_random_seed=seed
        old=[]
        for chunk in model:
            for module in chunk.modules():
                a=getattr(module,'delta_rl',None)
                if a is not None:
                    assert not torch.count_nonzero(a.values),'Never discard unmerged updates'
                    old.append((a,a.linear_indices.detach().cpu().clone()))
        finalize_delta_rl(args,model,fresh=True)
        overlap=0;total=0
        for a,previous in old:
            current=a.linear_indices.detach().cpu()
            pos=torch.searchsorted(previous,current).clamp_max(len(previous)-1)
            overlap+=int((previous[pos]==current).sum());total+=len(current)
            assert not torch.equal(previous,current),'Task reused an identical support'
        assert total>0 and overlap<total
    after=state_signature(model,method)
    assert before['sha256']!=after['sha256'],'Task did not obtain a new initialization/support'
    return dict(method=method,task_seed=seed,before=before,after=after,coordinate_overlap=overlap,coordinates=total)
