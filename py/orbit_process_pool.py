"""Single-core numerical workers and temporary shared NumPy matrices (Linux)."""
import mmap
import os
import tempfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import accumulate
from math import prod
from multiprocessing import get_context

import numpy as np
from threadpoolctl import threadpool_limits


@dataclass(frozen=True)
class Matrices:
    path: str
    shapes: tuple
    dtype: str

    @contextmanager
    def open(self, write=False):
        dtype = np.dtype(self.dtype)
        sizes = [prod(shape)*dtype.itemsize for shape in self.shapes]
        with open(self.path, 'r+b' if write else 'rb') as f:
            mem = mmap.mmap(f.fileno(), sum(sizes), access=mmap.ACCESS_WRITE if write else mmap.ACCESS_READ)
        # The arrays own the mapping via .base. Explicitly closing it while a
        # caller still holds an array would leave a dangling NumPy data pointer.
        yield tuple(np.ndarray(s, dtype, mem, offset) for s, offset in
                    zip(self.shapes, accumulate(sizes, initial=0)))


@contextmanager
def shared_matrices(shapes, dtype=np.float32):
    """Pass the descriptor, never the mapped views, to workers. No named file survives a kill."""
    shapes = tuple(tuple(s) for s in shapes)
    dtype = np.dtype(dtype)
    if dtype.hasobject or not shapes or any(not s or min(s) <= 0 for s in shapes):
        raise ValueError('fixed-size numeric arrays with positive dimensions required')
    with tempfile.TemporaryFile(dir='/dev/shm') as f:
        # Reserve tmpfs now: an undersized /dev/shm must not SIGBUS a worker mid-write.
        os.posix_fallocate(f.fileno(), 0, sum(map(prod, shapes))*dtype.itemsize)
        yield Matrices(f'/proc/{os.getpid()}/fd/{f.fileno()}', shapes, dtype.str)


def worker_cpus(count):
    cpus = sorted(os.sched_getaffinity(0))
    if not 1 <= count <= min(8, len(cpus)):
        raise ValueError(f'workers must be in [1, {min(8, len(cpus))}] for affinity {cpus}')
    return cpus[:count]


def _pin(cpus, slot, setup, args):
    with slot.get_lock():
        cpu = cpus[slot.value]
        slot.value += 1
    os.sched_setaffinity(0, {cpu})
    threadpool_limits(limits=1)
    if setup is not None:
        setup(*args)
    threadpool_limits(limits=1)


@contextmanager
def workers(count, setup=None, initargs=()):
    """Yield map(fn, jobs) -> unordered (job, result) iterator with bounded backpressure."""
    cpus = worker_cpus(count)
    ctx = get_context('spawn')  # never fork a live OpenMP/Torch process
    env = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS',
           'NUMEXPR_NUM_THREADS')
    saved = {k: os.environ.get(k) for k in env}
    try:
        os.environ.update(dict.fromkeys(env, '1'))  # before imports during spawn
        with ProcessPoolExecutor(count, mp_context=ctx, initializer=_pin,
                                 initargs=(cpus, ctx.Value('i', 0), setup, initargs)) as pool:
            def dispatch(fn, jobs):
                it = iter(jobs)
                pending = {}
                try:
                    while True:
                        while len(pending) < count:
                            try:
                                job = next(it)
                            except StopIteration:
                                break
                            pending[pool.submit(fn, job)] = job
                        if not pending:
                            break
                        done, _ = wait(pending, return_when=FIRST_COMPLETED)
                        for future in done:
                            yield pending.pop(future), future.result()
                finally:
                    for future in pending:
                        future.cancel()
                    # Keep the owner's shared descriptors alive until in-flight jobs detach.
                    if pending:
                        wait(pending)
            yield dispatch
    finally:
        for k, value in saved.items():
            if value is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = value
