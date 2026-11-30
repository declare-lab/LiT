"""TRACE: retain one adapter and one support throughout; reset only Adam/scheduler."""
import copy
import dataclasses
import gc
import hashlib
import os
import random
import time
import numpy as np
import torch
from scripts.local.continual.resident_sft import ResidentSFTActor
from slime.backends.megatron_utils.update_weight.common import named_params_and_buffers

class PersistentTraceActor(ResidentSFTActor):
    def signature(self):
        params=hashlib.sha256(); support=hashlib.sha256(); bases=hashlib.sha256()
        ids={}
        for name,p in named_params_and_buffers(self.args,self.model):
            if p.requires_grad:
                params.update(name.encode()); params.update(p.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
                ids[name]=id(p)
        for k,chunk in enumerate(self.model):
            for name,m in chunk.named_modules():
                a=getattr(m,'delta_rl',None)
                if a is not None:
                    support.update(f'{k}/{name}'.encode())
                    support.update(a.linear_indices.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
                    bases.update(a.base_values.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
        return dict(parameters_sha256=params.hexdigest(),support_sha256=support.hexdigest(),
                    delta_base_sha256=bases.hexdigest(),parameter_ids=ids)

    def capture_round_initialization(self):
        result=super().capture_round_initialization()
        self._fixed_signature=self.signature()
        self._original_base=self.args.hf_checkpoint
        result['optimizer_reset_preflight']=self.reset_optimizer_only()
        return result

    @torch.no_grad()
    def reset_optimizer_only(self):
        started=time.monotonic()
        assert self.args.hf_checkpoint == self._original_base
        before=self.signature()
        assert before['support_sha256']==self._fixed_signature['support_sha256']
        assert before['delta_base_sha256']==self._fixed_signature['delta_base_sha256']
        assert before['parameter_ids']==self._fixed_signature['parameter_ids']
        # Rebuild optimizer only.
        from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
        from slime.backends.megatron_utils.model import get_optimizer_param_scheduler
        self.optimizer.zero_grad()
        for chunk in self.model:
            chunk.zero_grad_buffer()
        del self.opt_param_scheduler, self.optimizer
        gc.collect()
        config = OptimizerConfig(**{
            f.name: getattr(self.args, f.name) for f in dataclasses.fields(OptimizerConfig)
            if hasattr(self.args, f.name)
        })
        config.timers = None
        self.optimizer = get_megatron_optimizer(
            config=config, model_chunks=self.model,
            use_gloo_process_groups=self.args.enable_gloo_process_groups,
            **({'config_overrides': {}} if self.args.delta_rl_density else {}),
        )
        self.opt_param_scheduler = get_optimizer_param_scheduler(self.args, self.optimizer)
        self.optimizer.reload_model_params()
        for opt in getattr(self.optimizer, 'chained_optimizers', [self.optimizer]):
            assert opt.optimizer is None or not opt.optimizer.state, 'Fresh Adam must have no inherited moments'
        assert self.opt_param_scheduler.num_steps == 0
        torch.set_rng_state(self._cpu_rng)
        torch.cuda.set_rng_state(self._cuda_rng)
        random.setstate(self._python_rng)
        np.random.set_state(self._numpy_rng)
        from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
        get_cuda_rng_tracker().set_states(copy.deepcopy(self._tracker_rng))
        self.weights_backuper.backup('actor')
        after=self.signature()
        assert before==after, 'Optimizer reset changed learned adapter or support'
        hashes=[None]*torch.distributed.get_world_size()
        torch.distributed.all_gather_object(hashes,{k:v for k,v in after.items() if k!='parameter_ids'})
        assert all(h==hashes[0] for h in hashes), 'DP replicas disagree'
        return dict(pid=os.getpid(),fresh_optimizer=True,optimizer_step_reset=True,
                    adapter_parameters_preserved=True,fixed_support=True,
                    parameters_sha256=after['parameters_sha256'],support_sha256=after['support_sha256'],
                    original_base=self._original_base,dp_identical=True,seconds=time.monotonic()-started)
