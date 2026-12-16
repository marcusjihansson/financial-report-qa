from concurrent.futures import ThreadPoolExecutor
from time import monotonic

_workers = ThreadPoolExecutor(max_workers=8)


def bounded(deadline, function, *args, **kwargs):
    """Limit waiting for a single blocking operation, never an entire stateful loop."""
    if monotonic() >= deadline:
        raise TimeoutError
    future = _workers.submit(function, *args, **kwargs)
    try:
        result = future.result(timeout=max(0, deadline - monotonic()))
    except TimeoutError:
        future.cancel()
        raise
    if monotonic() >= deadline:
        raise TimeoutError
    return result
