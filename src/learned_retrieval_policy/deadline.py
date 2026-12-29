from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
from time import monotonic

LOCAL_WORKERS = 8
IO_WORKERS = 16

_local_workers = ThreadPoolExecutor(max_workers=LOCAL_WORKERS, thread_name_prefix="lrp-local")
_io_workers = ThreadPoolExecutor(max_workers=IO_WORKERS, thread_name_prefix="lrp-io")
_io_slots = BoundedSemaphore(IO_WORKERS)


class PoolSaturatedError(TimeoutError):
    """Raised immediately when every blocking remote I/O worker slot is occupied."""


def _wait(future, deadline):
    try:
        result = future.result(timeout=max(0, deadline - monotonic()))
    except TimeoutError:
        future.cancel()
        raise
    if monotonic() >= deadline:
        raise TimeoutError
    return result


def bounded(deadline, function, *args, **kwargs):
    """Limit waiting for a single local blocking operation, never an entire stateful loop."""
    if monotonic() >= deadline:
        raise TimeoutError
    return _wait(_local_workers.submit(function, *args, **kwargs), deadline)


def bounded_io(deadline, function, *args, **kwargs):
    """Run a blocking remote provider call on a separate bounded pool with fail-fast admission."""
    if monotonic() >= deadline:
        raise TimeoutError
    if not _io_slots.acquire(blocking=False):
        raise PoolSaturatedError("Remote provider worker pool is saturated")

    def run():
        try:
            return function(*args, **kwargs)
        finally:
            _io_slots.release()

    try:
        future = _io_workers.submit(run)
    except Exception:
        _io_slots.release()
        raise
    return _wait(future, deadline)
