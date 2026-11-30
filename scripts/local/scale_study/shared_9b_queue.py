"""Two four-GPU workers claim the next 8B/9B experiment from one persistent queue.

Adopts the existing Delta GRPO train and 8B LoRA math4 processes without
interrupting them. A training job includes its final six-benchmark evaluation.
No method is tied to a GPU group. STOP prevents new phases/jobs after active work.
"""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]
STATE = ROOT / "runs/shared-9b-queue-20261115"
MATH4 = {"amc23", "minerva_math", "olympiadbench", "college_math"}


def identity(pid):
    try:
        raw = (Path("/proc") / str(pid) / "stat").read_text()
        fields = raw[raw.rfind(")") + 2:].split()
        return {"pid": pid, "start_ticks": fields[19], "state": fields[0]}
    except FileNotFoundError:
        return None


def alive(process):
    current = identity(process["pid"])
    return bool(current and current["state"] != "Z" and current["start_ticks"] == process["start_ticks"])


def eval_complete(run, math4=False):
    folder = ROOT / "runs" / (("eval-math4-" if math4 else "") + run)
    path = folder / "eval_metrics.jsonl"
    if not path.exists():
        return False
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("step") == 100 and (MATH4 if math4 else {"math500", "aime2025"}) <= row.keys():
            return True
    return False


def train_complete(run):
    path = ROOT / "runs" / run / "checkpoints"
    latest = path / "latest_checkpointed_iteration.txt"
    return (latest.exists() and latest.read_text().strip() == "99"
            and (path / "iter_0000099").is_dir() and eval_complete(run))


def idle(gpus):
    result = subprocess.run(["nvidia-smi", "-i", gpus, "--query-compute-apps=pid", "--format=csv,noheader"],
                            capture_output=True, text=True)
    return result.returncode == 0 and not result.stdout.strip()


def claim(state, lane):
    """Single controller assigns a pending experiment once, regardless of method."""
    if not state["pending"]:
        return False
    job = state["pending"].pop(0)
    lane.update(run=job["run"], method=job["method"], algo=job["algo"],
                model=job.get("model", "qwen3.5-9b"), lr=job.get("lr", "2e-4"),
                cseed=job.get("cseed", "1"), extra_env=job.get("extra_env", []),
                phase="train", status="ready", processes=[])
    return True


def save(state):
    state["updated_utc"] = datetime.now(timezone.utc).isoformat()
    temporary = STATE / "status.json.tmp"
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(STATE / "status.json")


def log(message):
    with (STATE / "queue.log").open("a") as stream:
        stream.write(f"{datetime.now(timezone.utc).isoformat()} {message}\n")


def start(lane, children):
    gpus, number, run = lane["gpus"], str(lane["lane"]), lane["run"]
    env = dict(os.environ)
    if lane["phase"] == "train":
        if (ROOT / "runs" / run).exists() or (ROOT / "runs" / ("eval-math4-" + run)).exists():
            raise RuntimeError(f"Refusing to mix existing records: {run}")
        script = "scripts/local/scale_study/run.sh"
        args = [gpus, number, lane.get("model", "qwen3.5-9b"), lane["method"], lane["algo"],
                *lane.get("extra_env", [])]
        for key in ["ALPHA_MAX", "KL_BUDGET_X", "DET", "KL_UNIT", "KL_BIAS", "CSEED"]:
            env.pop(key, None)
        env.update(NOKL="1", LR_SET=lane.get("lr", "2e-4"), DAPO_OVERLONG_BUFFER_FRACTION="0.2")
        if lane.get("cseed", "1") is not None:
            env["CSEED"] = str(lane.get("cseed", "1"))
    else:
        if not train_complete(run):
            raise RuntimeError(f"Final checkpoint/builtin evaluation missing: {run}")
        script = "scripts/local/math_eval/eval_ckpt.sh"
        args = [gpus, number, run]
    # Read the complete launcher now: later edits cannot move a running shell's file offset.
    snapshot = (ROOT / script).read_text()
    (STATE / f"{run}-{lane['phase']}-launcher.sh").write_text(snapshot)
    with (STATE / f"{run}-{lane['phase']}.log").open("a") as stream:
        process = subprocess.Popen(["bash", "-c", snapshot, script, *args], cwd=ROOT, env=env,
                                   stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    children[process.pid] = process
    lane.update(status="running", processes=[identity(process.pid)])
    log(f"START {run} phase={lane['phase']} gpus={gpus} pid={process.pid}")


def initialize():
    path = STATE / "status.json"
    if path.exists():
        return json.loads(path.read_text())
    plan = json.loads((STATE / "handoff.json").read_text())
    lanes = [dict(gpus=item["gpus"], lane=item["lane"], run=item["adopt_run"],
                  phase=item["adopt_phase"], status="running", processes=item["processes"])
             for item in plan["lanes"]]
    pending = [dict(**job, run=f"scale-qwen3.5-9b-{job['method']}-{job['algo']}-cs1-nokl-lr2e-4")
               for job in plan["pending"]]
    return dict(lanes=lanes, pending=pending, completed=[], failed=[])


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = initialize()
        children = {}
        log("SHARED QUEUE START; first available four-GPU group claims next job")
        save(state)
        while True:
            stopped = (STATE / "STOP").exists()
            for lane in state["lanes"]:
                if lane["status"] == "running":
                    for item in lane["processes"]:
                        if item["pid"] in children:
                            children[item["pid"]].poll()
                    if any(alive(item) for item in lane["processes"]):
                        continue
                    valid = train_complete(lane["run"]) if lane["phase"] == "train" else eval_complete(lane["run"], True)
                    log(f"FINISH {lane['run']} phase={lane['phase']} validated={valid}")
                    if not valid:
                        state["failed"].append(dict(run=lane["run"], phase=lane["phase"],
                                                    reason="process exited without complete checkpoint/evaluation"))
                        lane["status"] = "idle"
                    elif lane["phase"] == "train":
                        lane.update(phase="math4", status="ready", processes=[])
                    else:
                        state["completed"].append(lane["run"])
                        lane["status"] = "idle"
                    save(state)
                if stopped or not idle(lane["gpus"]):
                    continue
                if lane["status"] == "idle":
                    if not claim(state, lane):
                        continue
                    save(state)
                if lane["status"] == "ready":
                    try:
                        if lane["phase"] == "math4" and eval_complete(lane["run"], True):
                            state["completed"].append(lane["run"])
                            lane["status"] = "idle"
                        else:
                            start(lane, children)
                    except Exception as exc:
                        state["failed"].append(dict(run=lane["run"], phase=lane["phase"], reason=str(exc)))
                        log(f"FAILED {lane['run']}: {exc}")
                        lane["status"] = "idle"
                    save(state)
            save(state)
            if all(lane["status"] == "idle" for lane in state["lanes"]) and not state["pending"]:
                log(f"QUEUE FINISHED completed={len(state['completed'])} failed={len(state['failed'])}")
                break
            if stopped and all(lane["status"] != "running" for lane in state["lanes"]):
                log("STOP marker: remaining phases/jobs preserved in status.json")
                break
            time.sleep(15)


if __name__ == "__main__":
    main()
