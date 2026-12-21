"""Build the optional C++17/Cython scoring and retrieval kernels in place."""

from __future__ import annotations

import os
import subprocess
import sys
import sysconfig
from pathlib import Path


def main() -> None:
    from Cython.Build import cythonize
    from setuptools import Extension, setup

    repo_root = Path(__file__).resolve().parents[1]
    bench_dir = repo_root / "benchmarks"

    subprocess.run(
        [sys.executable, "-m", "Cython.Build.Cythonize", "-i", "native_scores.pyx"],
        cwd=bench_dir,
        check=True,
    )

    built = bench_dir / f"native_scores{sysconfig.get_config_var('EXT_SUFFIX')}"
    if not built.is_file():
        raise FileNotFoundError(built)
    print(f"Built native kernel: {built}")

    os.chdir(repo_root)
    extension = Extension(
        "learned_retrieval_policy.search._retrieval",
        ["native/retrieval.pyx", "native/src/dense.cpp"],
        include_dirs=["native/include"],
        depends=["native/include/dense.hpp", "native/include/topk.hpp"],
        language="c++",
        extra_compile_args=["-O3", "-std=c++17", "-ffp-contract=off"],
    )
    setup(
        script_args=["build_ext", "--inplace"],
        packages=[],
        package_dir={"": "src"},
        ext_modules=cythonize([extension], build_dir="build/cython", language_level=3),
    )


if __name__ == "__main__":
    main()
