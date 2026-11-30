"""Per-step peak GPU memory and wall-clock bookkeeping for every training rank.

Two memory views are recorded:
- device: whole-GPU used memory sampled by NVML in a background thread, so it
  covers rollout (SGLang) and training phases of the colocated step;
- train: PyTorch allocator peaks inside the training phase of this process.
Values are reduced with MAX over all ranks before logging.
"""

import threading
import time

import torch
import torch.distributed as dist

_GIB = 1 << 30


class StepResourceMonitor:
    def __init__(self, interval=0.5):
        self.device = torch.cuda.current_device()
        self.start = time.time()
        self.step_start = self.start
        self._peak = 0
        self._lock = threading.Lock()
        self._interval = interval
        threading.Thread(target=self._sample, daemon=True, name="step-resource-monitor").start()

    def _sample(self):
        while True:
            try:
                used = torch.cuda.device_memory_used(self.device)
            except Exception:
                return
            with self._lock:
                self._peak = max(self._peak, used)
            time.sleep(self._interval)

    def begin_train(self):
        torch.cuda.reset_peak_memory_stats()

    @torch.no_grad()
    def pop_metrics(self):
        with self._lock:
            device_peak, self._peak = self._peak, 0
        now = time.time()
        values = torch.tensor(
            [
                device_peak / _GIB,
                torch.cuda.max_memory_allocated() / _GIB,
                torch.cuda.max_memory_reserved() / _GIB,
                now - self.step_start,
            ],
            device=torch.cuda.current_device(),
            dtype=torch.float64,
        )
        if dist.is_initialized():
            dist.all_reduce(values, op=dist.ReduceOp.MAX)
        self.step_start = now
        device_peak, allocated, reserved, wall = values.tolist()
        return {
            "perf/device_peak_mem_gib": device_peak,
            "perf/train_peak_allocated_gib": allocated,
            "perf/train_peak_reserved_gib": reserved,
            "perf/step_wall_time": wall,
            "perf/elapsed_wall_time": now - self.start,
        }
