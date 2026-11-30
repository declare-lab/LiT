"""Append two user-requested tiny budgets without restarting the active queue."""
import argparse
import copy
import csv
import fcntl
import hashlib
import math
import os
import shutil
import time
import traceback
from pathlib import Path

from scripts.local.analysis_suite.budget_sqrt import OUT
from scripts.local.trace_pipeline.common import ROOT, read, write

EXT = OUT / 'tiny_budget_extension'
NAMES = ['trace-lit-pct0.00005', 'trace-lit-pct0.00001']


def prepare():
    import ast
    from transformers import AutoConfig
    from slime.utils import projection_layout
    assert not (EXT / 'plan.json').exists(), 'Refuse duplicate extension'
    plan = read(OUT / 'plan.json')
    original = copy.deepcopy(plan)
    cfg = AutoConfig.from_pretrained(plan['trace_budgets'][0]['model'], local_files_only=True)
    sizes = {n: o*i for n, (o, i) in projection_layout.projection_shapes(cfg).items()}
    total = sum(sizes.values())
    assert total == plan['target_projection_parameters']
    tree = ast.parse((ROOT / 'slime/backends/megatron_utils/delta_rl.py').read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'allocate_counts')
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), '<native allocation>', 'exec'), namespace)
    tiny_tree = ast.parse((ROOT / 'scripts/local/analysis_suite/tiny_budget_train.py').read_text())
    tiny_function = next(n for n in tiny_tree.body if isinstance(n, ast.FunctionDef) and n.name == 'allocate_counts')
    tiny_namespace = {}
    exec(compile(ast.Module(body=[tiny_function], type_ignores=[]), '<tiny allocation>', 'exec'), tiny_namespace)
    allocate_counts = tiny_namespace['allocate_counts']
    jobs = []
    audits = []
    for percent, name in zip([.00005, .00001], NAMES, strict=True):
        assert all(j['name'] != name for j in plan['trace_budgets'])
        job = copy.deepcopy(plan['trace_budgets'][0])
        count = round(plan['full_parameters'] * percent / 100)
        density = count / total
        while int(density * total) != count:
            density = math.nextafter(density, math.inf)
        job.update(name=name, requested_percent=percent, actual_percent=100*count/plan['full_parameters'],
                   trainable_parameters=count, density=density,
                   lr=format(.001*math.sqrt(2727936/count), '.15g'),
                   projection_allocation='Hamilton; repair zero-count projections to minimum one and remove surplus from most over-quota projections, preserving exact global K')
        counts = allocate_counts(sizes, density)
        assert sum(counts.values()) == count and min(counts.values()) >= 1
        try:
            native = namespace['allocate_counts'](sizes, density)
            assert native == counts
            repaired = False
        except ValueError:
            repaired = True
        jobs.append(job)
        audits.append(dict(name=name, count=count, projection_count=len(counts),
                           min_count=min(counts.values()), max_count=max(counts.values()),
                           required_minimum_one_repair=repaired, counts=counts))
    write(EXT / 'original_plan.json', original)
    write(EXT / 'allocation_checks.json', audits)
    write(EXT / 'plan.json', dict(jobs=jobs, order='After the original active queue releases queue.lock',
                                  formula=plan['scaling']['formula'], created=time.time()))
    plan['trace_budgets'].extend(jobs)
    plan['order'] = 'Original nine LiT budgets and Full, followed by LiT 0.00005% and 0.00001%'
    write(OUT / 'plan.json', plan)
    fields = ['name', 'requested_percent', 'actual_percent', 'trainable_parameters', 'density', 'lr']
    with (OUT / 'budget_learning_rates.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k:j[k] for k in fields} for j in plan['trace_budgets'])
    fingerprints = {}
    for name in ['tiny_budget_train.py', 'tiny_budget_queue.py']:
        source = ROOT / 'scripts/local/analysis_suite' / name
        shutil.copy2(source, EXT / name)
        fingerprints[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
    write(EXT / 'source_fingerprints.json', fingerprints)
    from scripts.local.analysis_suite.budget_sqrt import report
    report()
    print([(j['name'], j['trainable_parameters'], j['lr']) for j in jobs])


def run():
    from scripts.local.analysis_suite import control, budget_report
    control.OUT = OUT
    budget_report.OUT = OUT
    write(EXT / 'process.json', dict(pid=os.getpid(), phase='waiting_for_original_queue'))
    # The active controller cached its original plan. Take its existing lock
    # only after it finishes, then execute just the two additional sequences.
    with (OUT / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for file in [OUT / 'source_fingerprints.json', EXT / 'source_fingerprints.json']:
            for filename, expected in read(file).items():
                assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == expected, filename
        if (OUT / 'complete.json').exists():
            shutil.copy2(OUT / 'complete.json', EXT / 'original_queue_complete.json')
            (OUT / 'complete.json').unlink()
        write(OUT / 'queue_process.json', dict(pid=os.getpid(), mode='tiny-budget-extension'))
        write(EXT / 'process.json', dict(pid=os.getpid(), phase='running'))
        previous_start = control.start

        def start(command, log, environment):
            if str(command[0]) == 'bash':
                launcher = Path(command[1])
                assert launcher.parent.name in NAMES
                content = launcher.read_text()
                assert 'scripts.local.analysis_suite.train' in content
                launcher.write_text(content.replace('scripts.local.analysis_suite.train',
                                                    'scripts.local.analysis_suite.tiny_budget_train'))
            return previous_start(command, log, environment)

        control.start = start
        errors = []
        for job in read(EXT / 'plan.json')['jobs']:
            try:
                control.execute(job)
            except Exception:
                errors.append(dict(job=job['name'], traceback=traceback.format_exc()))
                write(EXT / 'failures.json', errors)
            budget_report.main()
        all_done = all((OUT / 'training' / j['name'] / 'complete.json').exists()
                       for j in read(OUT / 'plan.json')['trace_budgets'])
        write(EXT / 'process.json', dict(pid=os.getpid(), phase='finished', failures=errors))
        write(OUT / 'status.json', dict(phase='completed' if all_done else 'completed_with_failures', failures=errors))
        if all_done:
            write(OUT / 'complete.json', dict(complete=True, total_sequences=12))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'run'])
    args = parser.parse_args()
    {'prepare': prepare, 'run': run}[args.action]()
