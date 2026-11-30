import json,sys
from pathlib import Path
import torch
from scripts.local.tools import trace_compact_checkpoints as compact

def main():
    torch.set_num_threads(2)
    seq=Path(sys.argv[1]);plan=json.loads((seq/'plan.json').read_text());base=Path(plan['model'])
    # Explicit per-run opt-in: supplement NLL only after training releases its four GPUs.
    # Fail closed before pruning if any requested stage cannot be evaluated.
    if (seq/'nll_required.json').exists():
        from scripts.local.domain_cl.nll_eval import evaluate_sequence
        evaluate_sequence(seq)
        assert (seq/'nll_eval/complete.json').exists()
    for k in range(4):
        folder=seq.parent/f'{seq.name}-round{k}'
        assert (folder/'training_complete.json').exists() and (seq/'eval'/f'round{k}'/'complete.json').exists()
        if plan['method']=='lora':result=compact.pack(folder)
        else:result=compact.pack_delta(folder,base)
        (folder/'archive_complete.json').write_text(json.dumps(result,indent=2)+'\n')
        base=folder/'hf'
    # All chain inputs have been checked before deleting any temporary export.
    for k in range(4):compact.prune(seq.parent/f'{seq.name}-round{k}')
    (seq/'archive_complete.json').write_text(json.dumps(dict(rounds=4,compact=True))+'\n')
if __name__=='__main__':main()
