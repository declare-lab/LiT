"""Sequentially copy immutable Full snapshots off Lustre before tensor mmap access."""
import hashlib
import json
import os
from pathlib import Path
import time

CACHE=Path(os.environ.get('GEOMETRY_FULL_CACHE','/tmp/trace-geometry-full-20261124-cache'))

def resolve(source):
    target=CACHE/source.name;proof=target.with_suffix('.cache.json')
    if target.exists() and proof.exists():
        r=json.loads(proof.read_text());st=source.stat()
        if r['source']==str(source.resolve()) and r['size']==st.st_size==target.stat().st_size and r['source_mtime_ns']==st.st_mtime_ns:return target
    return source


def stage(out):
    CACHE.mkdir(exist_ok=True)
    sources=[out/'full/snapshots/000_initial.safetensors']+[out/f'full/snapshots/{s:03d}_{side}.safetensors' for s in [1,50,100,150,195] for side in ['before','after']]
    for i,source in enumerate(sources):
        if resolve(source)==source:
            st=source.stat();target=CACHE/source.name;tmp=target.with_suffix('.copying');digest=hashlib.sha256()
            with source.open('rb',buffering=0) as a,tmp.open('wb',buffering=0) as b:
                while chunk:=a.read(32*1024*1024):b.write(chunk);digest.update(chunk)
            assert tmp.stat().st_size==st.st_size and source.stat().st_mtime_ns==st.st_mtime_ns
            copied=hashlib.sha256()
            with tmp.open('rb') as f:
                while chunk:=f.read(32*1024*1024):copied.update(chunk)
            assert digest.digest()==copied.digest()
            tmp.replace(target)
            target.with_suffix('.cache.json').write_text(json.dumps(dict(source=str(source.resolve()),size=st.st_size,source_mtime_ns=st.st_mtime_ns,sha256=digest.hexdigest())))
        from scripts.local.tools.trace_geometry_eval import write
        write(out/'cache_progress.json',dict(completed=i+1,total=len(sources),last=source.name,utc=time.time()))
