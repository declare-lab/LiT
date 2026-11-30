"""Lower/higher LR controls for the destructive final task at fixed sparse budget."""
import fcntl,json,os,time,traceback,math
from pathlib import Path
from scripts.local.trace_pipeline.common import ROOT,PY,env,start,stop,read,write,TASKS
from scripts.local.trace_pipeline.worker import evaluate
OUT=ROOT/'runs/trace-lit-pct0.0005-lr-direction-20261125'
REFERENCE=ROOT/'runs/simpleqa-full-geometry-and-trace-budgets-20261124/training/trace-lit-pct0.0005'

def main():
    OUT.mkdir(exist_ok=True)
    with (OUT/'queue.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(OUT/'process.json',dict(pid=os.getpid(),gpus=list(range(8)),sharing='Shares the GPU node with the original low-budget queue; no claim ownership is changed. Evaluator per-GPU locks serialize generation.'))
        source=read(REFERENCE/'plan.json');base=read(REFERENCE/'complete.json')
        previous={r['task']:r['score'] for r in read(REFERENCE/'eval/round6/scores.json')['rows']}
        results=[dict(factor=1.,lr=source['lr'],scores=base['matrix'][-1],source=str(REFERENCE),reused=True)]
        write(OUT/'plan.json',dict(reference=str(REFERENCE),source_native=str(REFERENCE/'round6/hf.megatron/iter_0000194'),factors=[.1,1.,2.],scope='Same task7 checkpoint, native adapter/support, seed42, DP8, 273 steps of task8 only. Tests the final-transition LR; not an optimum for the entire sequence.',previous_scores=previous))
        for factor,label in [(.1,'lower_10x'),(2.,'higher_2x')]:
            dest=OUT/label
            if (dest/'complete.json').exists():results.append(read(dest/'complete.json'));continue
            assert not (dest/'plan.json').exists(),'Refuse overwrite unfinished diagnostic'
            spec=dict(source,lr=format(float(source['lr'])*factor,'.15g'),reference_sequence=str(REFERENCE),source_native=str(REFERENCE/'round6/hf.megatron/iter_0000194'),name=label,points=[],smoke_only=False,diagnostic_last_task_only=True)
            write(dest/'plan.json',spec)
            launcher=(ROOT/'scripts/local/analysis_suite/launcher.sh').read_text().replace('scripts.local.analysis_suite.train','scripts.local.analysis_suite.lr_direction_train')
            (dest/'launcher.sh').write_text(launcher)
            folder=dest/'round7'
            e=env('0,1,2,3,4,5,6,7',SUITE_JOB=dest,GEOMETRY_OUT=dest,TRACE_EXPECTED_PARAMS=40954,SLIME_RESIDENT_DP=8,SEED=42,DELTA_SEED=42,RAW_SFT=1,DENSITY=source['density'],DELTA_BACKEND='compact-h2',LORA_RANK=1,SFT_DATA='trace/round7',RUN_NAME=folder.relative_to(ROOT/'runs'),INIT_DIR=source.get('loaded_model',source['model']),SAVE_HF=folder/'hf',SAVE_ADAPTER_ONLY=1,RECOMPUTE=1,MAX_TOKENS_PER_GPU=8192,MODEL_CFG='qwen3-8B',ROLLOUT_FN='scripts.local.tools.trace_geometry_rollout.generate_rollout')
            p=start(['bash',dest/'launcher.sh','delta',128,spec['lr'],'0,1,2,3,4,5,6,7',17,34944],dest/'launcher.log',e)
            write(dest/'process.json',dict(pid=p.pid))
            try:
                while p.poll() is None:
                    progress=read(dest/'progress.json') if (dest/'progress.json').exists() else {}
                    write(OUT/'status.json',dict(phase='training',candidate=label,lr=spec['lr'],progress=progress,utc=time.time()));time.sleep(10)
                assert p.returncode==0 and (dest/'training_complete.json').exists(),str(dest)
                batches=[json.loads(x) for x in (dest/'batches.jsonl').read_text().splitlines()]
                reference=[json.loads(x) for x in (REFERENCE/'batches.jsonl').read_text().splitlines()][-273:]
                assert batches==reference,'Diagnostic consumed different training examples/order'
                metrics=[json.loads(x) for x in (folder/'metrics.jsonl').read_text().splitlines()];metrics=[r for r in metrics if 'train/loss' in r]
                assert len(metrics)==273 and all(math.isfinite(r['train/loss']) for r in metrics)
                historical=[json.loads(x) for x in (REFERENCE/'round7/metrics.jsonl').read_text().splitlines()];historical=[r for r in historical if 'train/loss' in r]
                assert abs(metrics[0]['train/loss']-historical[0]['train/loss'])<.005,'Initial loss differs from source checkpoint'
                write(OUT/'status.json',dict(phase='evaluating',candidate=label))
                score=evaluate(folder/'hf',dest/'evaluation',source['data'],TASKS,list(range(8)),resident=True,generation_only=True)
                result=dict(factor=factor,lr=spec['lr'],scores={r['task']:r['score'] for r in score['rows']},source=str(dest),first_training_loss=metrics[0]['train/loss'],last20_training_loss=sum(r['train/loss'] for r in metrics[-20:])/20,identical_training_batches=True)
                write(dest/'complete.json',result);results.append(result)
            finally:
                if p.poll() is None:stop(p)
            write(OUT/'results.json',results)
        for r in results:
            r['new_task_score']=r['scores']['20Minuten'];r['old_task_mean']=sum(r['scores'][t] for t in previous)/7
            r['old_task_mean_change']=sum(r['scores'][t]-v for t,v in previous.items())/7
            r['OP']=sum(r['scores'].values())/8
        write(OUT/'results.json',results);write(OUT/'complete.json',dict(complete=True));write(OUT/'status.json',dict(phase='completed'))
if __name__=='__main__':
    try:main()
    except BaseException:
        write(OUT/'failed.json',dict(traceback=traceback.format_exc()));write(OUT/'status.json',dict(phase='failed'));raise
