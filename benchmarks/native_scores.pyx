# distutils: language = c++
# distutils: extra_compile_args = -O3 -std=c++17
import numpy as np

cdef extern from "scores.hpp" namespace "retrieval":
    void score(const float*, float*, size_t, size_t) noexcept nogil


def match(const float[:, :, ::1] vectors):
    """Score C-contiguous float32 unit vectors, shape (batch, 5, width)."""
    cdef Py_ssize_t n = vectors.shape[0], width = vectors.shape[2]
    if vectors.shape[1] != 5 or width == 0:
        raise ValueError("Expected three document and two fact vectors")
    result = np.empty((n, 3, 2), dtype=np.float32)
    cdef float[:, :, ::1] output = result
    if n:
        with nogil:
            score(&vectors[0, 0, 0], &output[0, 0, 0], n, width)
    return result
