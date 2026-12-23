"""Compare equivalent scoring kernels on pre-normalised synthetic vectors."""

from statistics import median
from timeit import repeat

import numpy as np
from native_scores import match


def numpy_match(vectors):
    dots = vectors[:, :3] @ vectors[:, 3:].swapaxes(1, 2)
    return np.clip(dots, 0, 1, out=dots)


def microseconds(fn, x):
    iterations = max(10, 10000 // len(x))
    samples = repeat(lambda: fn(x), number=iterations, repeat=7)
    return median(samples) * 1e6 / iterations


def main():
    rng = np.random.default_rng(42)
    for batch in (1, 64, 4096):
        x = rng.standard_normal((batch, 5, 128), dtype=np.float32)
        x /= np.linalg.norm(x, axis=2, keepdims=True)
        np.testing.assert_allclose(match(x), numpy_match(x), atol=1e-6)
        reference, native = microseconds(numpy_match, x), microseconds(match, x)
        print(
            f"batch={batch:4} NumPy={reference:8.2f} µs  C++={native:8.2f} µs  "
            f"ratio={reference / native:.2f}x"
        )


if __name__ == "__main__":
    main()
