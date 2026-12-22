"""Synchronized wall time and explicitly identified memory measurements."""

import resource
import sys
import threading
import time


def synchronize(device):
    import torch
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def measure_call(call, device):
    import torch
    samples = []
    stop = threading.Event()
    def memory():
        if device == "cuda":
            return torch.cuda.memory_allocated()
        if device == "mps":
            return torch.mps.current_allocated_memory()
        return 0
    def sample():
        while not stop.wait(0.005):
            samples.append(memory())
    synchronize(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    samples.append(memory())
    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    started = time.perf_counter()
    try:
        result = call()
        synchronize(device)
    finally:
        seconds = time.perf_counter() - started
        stop.set()
        worker.join()
    samples.append(memory())
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else max(samples)
    return result, {"decision_seconds": seconds,
                    "peak_accelerator_memory_bytes": peak if device != "cpu" else None,
                    "memory_measurement": "cuda_allocator_peak" if device == "cuda" else
                    "mps_allocator_sampled_5ms" if device == "mps" else "process_lifetime_peak_rss",
                    "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)}
