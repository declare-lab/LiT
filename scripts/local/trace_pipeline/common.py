"""Configuration and process helpers for the 4B/9B TRACE pipeline."""
import json
import os
from pathlib import Path
import re
import string
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
PY = ROOT / '.venv/bin/python'
SCORE_PY = Path(os.environ.get('SCORE_PY', str(PY)))
EVAL_PY = Path(os.environ.get('EVAL_PY', str(PY)))
MODULE = 'scripts.local.trace_pipeline'
TASKS = ['C-STANCE', 'FOMC', 'MeetingBank', 'Py150', 'ScienceQA', 'NumGLUE-cm', 'NumGLUE-ds', '20Minuten']
EPOCHS = [5, 3, 7, 5, 3, 5, 5, 7]
GRID = ['3e-5', '5e-5', '1e-4', '2e-4', '5e-4', '1e-3', '2e-3']
ORDER = ['2e-4', '5e-4', '1e-3', '2e-3', '1e-4', '5e-5', '3e-5']
MODELS = {
    '4b': dict(name='Qwen3-4B-Base', model_cfg='qwen3-4B', parameters=2064384, remove_empty_think=True),
    '9b': dict(name='Qwen3.5-9B-Base', model_cfg='qwen3.5-9B', parameters=2704896, remove_empty_think=False),
}

def read(p):
    return json.loads(Path(p).read_text())

def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines()]

def write(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n'); temp.replace(p)

def write_rows(p, records):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))

def env(gpus='', **extra):
    result = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpus), OMP_NUM_THREADS='2',
                  OPENBLAS_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
                  PYTHONPATH=str(ROOT), CUDA_HOME='/usr/local/cuda-12.9',
                  TRITON_LIBCUDA_PATH='/usr/local/nvidia/lib64', HF_ALLOW_CODE_EVAL='1')
    for k in ['RAY_ADDRESS', 'TRACE_SEQUENCE', 'FORGET_SEQUENCE', 'FORGET_DATA', 'LOAD_DIR', 'TOOL_KEY']:
        result.pop(k, None)
    result.update({k:str(v) for k,v in extra.items()})
    return result

def stop(proc):
    import psutil
    try:
        parent = psutil.Process(proc.pid)
        owned = parent.children(recursive=True) + [parent]
    except psutil.NoSuchProcess:
        return
    for p in reversed(owned):
        try: p.terminate()
        except psutil.NoSuchProcess: pass
    _, alive = psutil.wait_procs(owned, timeout=10)
    for p in alive:
        try: p.kill()
        except psutil.NoSuchProcess: pass

def start(command, log, environment):
    log = Path(log); log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as stream:
        return subprocess.Popen(list(map(str, command)), cwd=ROOT, env=environment,
            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)

def run(command, log, environment=None, timeout=7200):
    p = start(command, log, environment or env())
    try:
        rc = p.wait(timeout=timeout)
        if rc: raise RuntimeError(f'Command exited {rc}; log: {log}')
    finally:
        if p.poll() is None: stop(p)

def idle(gpu):
    return not subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid',
                                       '--format=csv,noheader,nounits'], text=True).strip()

def learning_rates(plan, key, method):
    rates = plan['models'][key].get('learning_rates', {}).get(method, plan['grid'])
    assert rates and len(rates) == len(set(rates)) and set(rates) <= set(plan['grid'])
    order = [lr for lr in plan['order'] if lr in rates]
    assert len(order) == len(rates) and set(order) == set(rates)
    return order

def choose(candidates, expected_rates=None):
    expected_rates = GRID if expected_rates is None else expected_rates
    assert expected_rates and len(expected_rates) == len(set(expected_rates))
    assert len(candidates) == len(expected_rates) and {r['lr'] for r in candidates} == set(expected_rates)
    return min(candidates, key=lambda r: (-r['average_score'], r['average_content_nll'], float(r['lr'])))

def canonical(name):
    return name.replace('model.language_model.', 'model.', 1)

def exact_answer(text):
    # Diagnostic normalized exact match, NOT the official SimpleQA LLM judge.
    text = text.casefold().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())

def checkpoints(size):
    assert size > 0
    return sorted(set([0, *range(1000, size + 1, 1000), size]))
