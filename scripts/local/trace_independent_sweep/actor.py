"""Pair each LR with exactly the reference task's initial A or coordinate set."""
import json
import os
from pathlib import Path
import torch
from scripts.local.trace_independent.actor import IndependentActor as OriginalActor


class IndependentActor(OriginalActor):
    @torch.no_grad()
    def begin_independent_task(self, k, folder, steps, test_path):
        from slime.backends.megatron_utils.lora import LowRankBranch
        plan = json.loads((Path(os.environ['TRACE_SEQUENCE']) / 'plan.json').read_text())
        assert abs(self.args.lr - float(plan['lr'])) < 1e-15
        if plan['method'] == 'lora':
            branches = [m for c in self.model for m in c.modules() if isinstance(m, LowRankBranch)]
            assert self.args.lora_rank == 1 and self.args.lora_alpha == 2
            assert len(branches) == 252 and all(m.scale == 2 for m in branches)
        result = super().begin_independent_task(k, folder, steps, test_path)
        if torch.distributed.get_rank() == 0:
            reference = Path(plan['reference_sequence'])
            source = reference.parent / f'{reference.name}-round{k}' / 'initialization.pt'
            old = torch.load(source, map_location='cpu', weights_only=True)
            new = torch.load(Path(folder) / 'initialization.pt', map_location='cpu', weights_only=True)
            assert old.keys() == new.keys()
            assert all(torch.equal(old[n], new[n]) for n in old), 'LR sweep changed initial A/support'
            paired = [dict(reference=str(source), exact_match=True, tensors=len(new))]
        else:
            paired = [None]
        torch.distributed.broadcast_object_list(paired, src=0)
        result.update(paired_initialization=paired[0], lora_alpha=plan['lora_alpha'],
                      requested_lr=plan['lr'])
        return result
