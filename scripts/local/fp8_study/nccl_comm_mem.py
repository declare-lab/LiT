# Device memory of one extra single-rank NCCL communicator (usage: GPU=7 CUDA_VISIBLE_DEVICES=7 TAG=x [NCCL_MAX_NCHANNELS=1] python nccl_comm_mem.py).
import os, subprocess, torch, torch.distributed as dist
def used():
    torch.cuda.synchronize()
    out = subprocess.check_output(["nvidia-smi", "-i", os.environ.get("GPU", "0"), "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]).decode()
    return sum(int(m) for p, m in (l.split(",") for l in out.strip().splitlines()) if int(p) == os.getpid())
os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=os.environ.get("PORT", "29912"))
dist.init_process_group("nccl", rank=0, world_size=1, device_id=torch.device("cuda:0"))
x = torch.ones(1024, device="cuda"); dist.all_reduce(x); base = used()
gs = [dist.new_group([0], backend="nccl") for _ in range(3)]
for g in gs: dist.all_reduce(x, group=g)
print(os.environ.get("TAG"), "per extra comm MiB:", (used() - base) / 3, flush=True)
dist.destroy_process_group()
