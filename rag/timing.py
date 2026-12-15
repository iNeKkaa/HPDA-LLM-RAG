"""GPU-aware timers: synchronize CUDA before reading the clock so we time
kernels, not just their asynchronous launch."""
import time
from contextlib import contextmanager

import torch


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@contextmanager
def timed(store: dict, key: str):
    _sync()
    t0 = time.perf_counter()
    yield
    _sync()
    store[key] = store.get(key, 0.0) + (time.perf_counter() - t0)


def percentiles(values, ps=(50, 95, 99)):
    import numpy as np
    a = np.asarray(values, dtype=float)
    return {f"p{p}": float(np.percentile(a, p)) for p in ps} | {"mean": float(a.mean())}
