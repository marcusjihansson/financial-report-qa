"""Internal buffer interface. Callers must not mutate inputs during search."""
from libc.stddef cimport ptrdiff_t
from libc.stdint cimport uintptr_t, uint8_t, int8_t

import numpy as np

cdef extern from "dense.hpp" namespace "retrieval":
    cdef enum Backend:
        scalar
        avx2
        avx512
        vnni
        popcnt
    void binary_topk(const uint8_t*, const uint8_t*, size_t, size_t,
                     size_t, ptrdiff_t*, int) except + nogil
    bint available(int) noexcept
    void dense_topk(const float*, const float*, size_t, size_t, size_t,
                    ptrdiff_t*, int) except + nogil
    void int8_topk(const uint8_t*, const int8_t*, const float*, size_t,
                   size_t, size_t, ptrdiff_t*, int) except + nogil


_fp = {"scalar": scalar, "avx2": avx2, "avx512": avx512}
_byte = {"scalar": scalar, "vnni": vnni}
_bits = {"scalar": scalar, "popcnt": popcnt}


def binary_backends():
    return tuple(name for name, code in _bits.items() if available(code))


def search_binary(const uint8_t[:, ::1] docs not None, const uint8_t[::1] query not None,
                  Py_ssize_t k, backend="auto"):
    cdef int code = resolve(_bits, backend)
    cdef Py_ssize_t n = docs.shape[0], width = docs.shape[1]
    if not 0 < width <= 8192 or query.shape[0] != width:
        raise ValueError("Invalid packed widths")
    k = min(n, max(k, 0))
    result = np.empty(k, dtype=np.intp)
    cdef ptrdiff_t[::1] ids = result
    if k:
        with nogil:
            binary_topk(&docs[0, 0], &query[0], n, width, k, &ids[0], code)
    return result


def backends():
    return tuple(name for name, code in {**_fp, **_byte}.items() if available(code))


cdef int resolve(dict choices, str name) except -1:
    if name == "auto":
        return next(code for code in reversed(choices.values()) if available(code))
    if name not in choices or not available(choices[name]):
        raise ValueError(f"Unsupported backend: {name}")
    return choices[name]


def search(const float[:, ::1] docs not None, const float[::1] query not None,
           Py_ssize_t k, backend="scalar"):
    cdef int code = resolve(_fp, backend)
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
            dense_topk(&docs[0, 0], &query[0], n, width, k, &ids[0], code)
    return result


def search_int8(const uint8_t[:, ::1] docs not None, const int8_t[::1] query not None,
                const float[::1] scales not None, Py_ssize_t k, backend="auto"):
    cdef int code = resolve(_byte, backend)
    cdef Py_ssize_t n = docs.shape[0], width = docs.shape[1]
    if not 0 < width <= 65536 or query.shape[0] != width or scales.shape[0] != n:
        raise ValueError("Invalid INT8 dimensions")
    k = min(n, max(k, 0))
    result = np.empty(k, dtype=np.intp)
    cdef ptrdiff_t[::1] ids = result
    if k:
        if <uintptr_t>&scales[0] % sizeof(float):
            raise ValueError("Expected aligned scales")
        with nogil:
            int8_topk(&docs[0, 0], &query[0], &scales[0], n, width, k, &ids[0], code)
    return result
