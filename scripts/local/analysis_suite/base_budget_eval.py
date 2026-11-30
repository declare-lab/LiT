"""Queue the untrained base-model TRACE baseline after the budget experiments."""
import csv
import fcntl
import os
import time
import traceback
from pathlib import Path

import psutil

from scripts.local.analysis_suite.budget_sqrt import OUT
from scripts.local.trace_pipeline.common import read, write, TASKS

DEST = OUT / 'base_model'


def dependency_alive(dependency):
    try:
        process = psutil.Process(dependency['pid'])
        return (process.create_time() == dependency['create_time']
                and process.status() != psutil.STATUS_ZOMBIE)
    except psutil.NoSuchProcess:
        return False


def main():
    from scripts.local.analysis_suite import control
    from scripts.local.trace_pipeline.worker import evaluate
    with (DEST / 'queue.lock').open('a') as own_lock:
        fcntl.flock(own_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (DEST / 'complete.json').exists():
            return
        plan = read(DEST / 'plan.json')
        write(DEST / 'process.json', dict(pid=os.getpid()))
        while any(dependency_alive(d) for d in plan['dependencies']):
            write(DEST / 'status.json', dict(phase='queued_after_budget_experiments', utc=time.time()))
            time.sleep(15)
        with (OUT / 'queue.lock').open('a') as shared_lock:
            fcntl.flock(shared_lock, fcntl.LOCK_EX)
            # Resource ownership/status are separate from the training queue.
            control.OUT = DEST
            gpus = control.acquire(8)
            try:
                proof = read(OUT / 'base_cache_verified.json')
                for filename, expected in proof['stats'].items():
                    actual = Path(filename).stat()
                    assert actual.st_size == expected['size'] and actual.st_mtime_ns == expected['mtime_ns']
                model = proof['cache']
                write(DEST / 'status.json', dict(phase='evaluating', model=plan['model'],
                                               loaded_model=model, gpus=gpus, utc=time.time()))
                result = evaluate(model, DEST / 'evaluation', plan['data'], TASKS, gpus,
                                  resident=True, generation_only=True)
                assert [r['task'] for r in result['rows']] == TASKS
                scores = {r['task']: r['score'] for r in result['rows']}
                record = dict(method='Base', trainable_parameters=0, training_updates=0,
                              **scores, OP=result['average_score'], BWT=None)
                write(DEST / 'results.json', record)
                with (DEST / 'results.csv').open('w') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(record))
                    writer.writeheader()
                    writer.writerow(record)
                write(DEST / 'complete.json', dict(complete=True, **record))
                write(DEST / 'status.json', dict(phase='completed', utc=time.time()))
            finally:
                control.release(gpus)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        write(DEST / 'failed.json', dict(traceback=traceback.format_exc()))
        write(DEST / 'status.json', dict(phase='failed', utc=time.time()))
        raise
