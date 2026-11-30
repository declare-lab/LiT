# Occupy device memory so that exactly LEAVE_MIB stay free (emulates a smaller card), then hold it forever.
import os, time, torch
leave = int(os.environ.get("LEAVE_MIB", "24564")) << 20
torch.zeros(1, device="cuda")
free, total = torch.cuda.mem_get_info()
block = torch.empty(free - leave, dtype=torch.uint8, device="cuda")
free, total = torch.cuda.mem_get_info()
print(f"blocker holds {block.numel() >> 20} MiB; free now {free >> 20} MiB of {total >> 20} MiB", flush=True)
while True:
    time.sleep(3600)
