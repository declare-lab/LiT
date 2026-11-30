"""Fresh TRACE budget study with square-root LR scaling; preserve old runs."""
import argparse
import copy
import csv
import hashlib
import math
import shutil
from pathlib import Path

from scripts.local.trace_pipeline.common import ROOT, read, write

SOURCE = ROOT / 'runs/simpleqa-full-geometry-and-trace-budgets-20261124'
OUT = ROOT / 'runs/trace-8b-budget-adam-sqrt-20261125'


def prepare():
    assert not (OUT / 'plan.json').exists(), 'Refuse to overwrite an existing study'
    original = read(SOURCE / 'plan.json')
    plan = copy.deepcopy(original)
    plan['simpleqa'] = []
    plan['order'] = 'Nine LiT budgets then Full; fresh original base for each sequence'
    plan['source_plan'] = str(SOURCE / 'plan.json')
    plan['scaling'] = dict(
        formula='eta(K)=1e-3 * sqrt(2727936 / K)',
        reference_parameters=2727936, reference_lr=.001,
        interpretation='Equal single-step update Frobenius norm assuming comparable RMS Adam-normalized updates across supports; heuristic, not validated optimal',
        measured_q_correction=False, full_lr='5e-5',
        full_lr_basis='Retain user-selected Full rate; not extrapolated from sparse formula',
        authorization='User requested all budget settings rerun after square-root derivation on 2026-11-25',
    )
    for before, job in zip(original['trace_budgets'], plan['trace_budgets'], strict=True):
        if job['method'] == 'delta':
            job['lr'] = format(.001 * math.sqrt(2727936 / job['trainable_parameters']), '.15g')
        assert {k:v for k,v in before.items() if k != 'lr'} == {k:v for k,v in job.items() if k != 'lr'}
        assert job['dp'] == 8 and job['seed'] == 42 and len(job['steps']) == 8
    write(OUT / 'plan.json', plan)
    shutil.copy2(SOURCE / 'base_cache_verified.json', OUT / 'base_cache_verified.json')
    fields = ['name', 'requested_percent', 'actual_percent', 'trainable_parameters', 'density', 'lr']
    with (OUT / 'budget_learning_rates.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k:job[k] for k in fields} for job in plan['trace_budgets'])
    paths = [Path(__file__), *(ROOT / 'scripts/local/analysis_suite' / name for name in
             ['control.py', 'train.py', 'launcher.sh', 'merged_memory.py', 'budget_report.py'])]
    fingerprints = {}
    for path in paths:
        destination = OUT / 'source_snapshot' / path.name
        destination.parent.mkdir(exist_ok=True)
        shutil.copy2(path, destination)
        fingerprints[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    write(OUT / 'source_fingerprints.json', fingerprints)
    write(OUT / 'status.json', dict(phase='prepared'))
    report()
    print(OUT)


def report():
    from scripts.local.analysis_suite import budget_report
    budget_report.OUT = OUT
    budget_report.main()


def run():
    # Reuse the already exercised trainer/evaluator and redirect BOTH report and
    # queue roots. Never mix results with the historical inverse-budget study.
    from scripts.local.analysis_suite import control, budget_report
    for filename, expected in read(OUT / 'source_fingerprints.json').items():
        assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == expected, filename
    control.OUT = OUT
    budget_report.OUT = OUT
    control.main('budgets-direct')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'run', 'report'])
    args = parser.parse_args()
    {'prepare': prepare, 'run': run, 'report': report}[args.action]()
