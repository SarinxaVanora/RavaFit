"""Bounded CPU concurrency: single shared geometry solve owns extra rows."""
from contextlib import contextmanager
import os


def _integer(name, fallback):
    try:
        return max(1, int(os.environ.get(name, fallback)))
    except (ValueError, TypeError):
        return fallback


def prepare_pool():
    """Run before importing Numba. Keep legacy worker budget outside geometry."""
    cpus = os.cpu_count() or 1
    initial = _integer("NUMBA_NUM_THREADS", 2 if cpus >= 8 else 1)
    desired = min(cpus, 4, _integer("RAVAFIT_GEOMETRY_THREADS", 4))
    maximum = max(initial, desired) if initial > 1 and cpus >= 8 else initial
    os.environ["NUMBA_NUM_THREADS"] = str(maximum)
    return min(initial, maximum)


@contextmanager
def geometry_rows():
    """Raised only inside the verified transaction's shared geometry lock."""
    from numba import config, get_num_threads, set_num_threads
    old = get_num_threads()
    desired = min(int(config.NUMBA_NUM_THREADS), 4, _integer("RAVAFIT_GEOMETRY_THREADS", 4))
    new = max(old, desired) if old > 1 else old
    if new != old:
        set_num_threads(new)
    try:
        yield
    finally:
        if new != old:
            set_num_threads(old)
