import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(os.environ['TRACE_GENERAL_OUT']).resolve()
HARNESS = ROOT.parent / 'lm-evaluation-harness'
HF_CACHE = Path(os.environ.get('HF_HOME', str(Path.home() / '.cache/huggingface')))
PY = ROOT / '.venv/bin/python'
EVAL_PY = Path(os.environ.get('EVAL_PY', str(Path(__file__).resolve().parents[3] / '.venv/bin/python')))


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    temp.replace(path)


def chat_prompt(tokenizer, prompt):
    text = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': prompt}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    suffix = '<|im_start|>assistant\n<think>\n\n</think>\n\n'
    if read(OUT / 'plan.json')['remove_empty_think'] and text.endswith(suffix):
        text = text[:-len('<think>\n\n</think>\n\n')]
    assert text.endswith('<|im_start|>assistant\n') if read(OUT / 'plan.json')['remove_empty_think'] else text.endswith(suffix)
    return text


def job_named(name):
    return next(j for j in read(OUT / 'plan.json')['jobs'] if j['name'] == name)
