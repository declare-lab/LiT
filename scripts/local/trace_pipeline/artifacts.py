"""Verify every archived tensor before pruning any temporary HF weights."""
import sys
from pathlib import Path
import torch
from scripts.local.trace_pipeline.common import read, write
from scripts.local.tools import trace_compact_checkpoints as compact

def main():
    torch.set_num_threads(2)
    command, path, *extra=sys.argv[1:]; path=Path(path)
    if command=='restore':
        compact.verify(path,extra[0]); return
    plan=read(path/'plan.json')
    for k in range(len(plan['tasks'])):
        folder=path.parent/f'{path.name}-round{k}'
        if not (folder/'archive_complete.json').exists():
            proof=compact.pack(folder) if plan['method']=='lora' else compact.pack_delta(folder,plan['model'])
            write(folder/'archive_complete.json',proof)
        compact.prune(folder)
    write(path/'archive_complete.json',dict(rounds=len(plan['tasks'])))

if __name__=='__main__': main()
