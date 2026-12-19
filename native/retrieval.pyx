"""Internal buffer interface. Callers must not mutate inputs during search."""
from libc.stddef cimport ptrdiff_t
from libc.stdint cimport uintptr_t

import numpy as np

cdef extern from "dense.hpp" namespace "retrieval":
    void scalar_topk(const float*, const float*, size_t, size_t, size_t,
                     ptrdiff_t*) except + nogil


def search(const float[:, ::1] docs not None, const float[::1] query not None,
           Py_ssize_t k):
    cdef Py_ssize_t n = docs.shape[0], width = docs.shape[1]
    if width == 0 or query.shape[0] != width:
        raise ValueError("Expected matching positive widths")
    k = min(n, max(k, 0))
    result = np.empty(k, dtype=np.intp)
    cdef ptrdiff_t[::1] ids = result
    if k:
        if <uintptr_t>&docs[0, 0] % sizeof(float) or <uintptr_t>&query[0] % sizeof(float):
            raise ValueError("Expected aligned float buffers")
        with nogil:
            scalar_topk(&docs[0, 0], &query[0], n, width, k, &ids[0])
    return result
