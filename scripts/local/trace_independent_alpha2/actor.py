"""Alpha-only ablation; verify actual branch scales and paired initializations."""
import json
import os
from pathlib import Path

import torch

from scripts.local.trace_independent.actor import IndependentActor as OriginalActor


class IndependentActor(OriginalActor):
    @torch.no_grad()
    def begin_independent_task(self, k, folder, steps, test_path):
        from slime.backends.megatron_utils.lora import LowRankBranch

        assert self.args.lora_rank == 1 and self.args.lora_alpha == 2
        branches = [m for chunk in self.model for m in chunk.modules()
                    if isinstance(m, LowRankBranch)]
        assert len(branches) == 252
        assert all(m.scale == 2 and m.A.shape[0] == 1 for m in branches)
        result = super().begin_independent_task(k, folder, steps, test_path)
        if torch.distributed.get_rank() == 0:
            plan = json.loads((Path(os.environ['TRACE_SEQUENCE']) / 'plan.json').read_text())
            reference = Path(plan['reference_sequence'])
            source = reference.parent / f'{reference.name}-round{k}' / 'initialization.pt'
            old = torch.load(source, map_location='cpu', weights_only=True)
            new = torch.load(Path(folder) / 'initialization.pt', map_location='cpu', weights_only=True)
            assert old.keys() == new.keys()
            assert all(torch.equal(old[n], new[n]) for n in old), 'Alpha ablation changed initial A'
            paired = [dict(reference=str(source), exact_initial_A_match=True, tensors=len(new))]
        else:
            paired = [None]
        torch.distributed.broadcast_object_list(paired, src=0)
        result.update(lora_alpha=2, lora_rank=1, actual_branch_scale=2,
                      paired_initialization=paired[0])
        return result
