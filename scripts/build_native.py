"""Build the optional C++17/Cython scoring kernel in benchmarks/."""

from __future__ import annotations

import subprocess
import sys
import sysconfig
from pathlib import Path


def main() -> None:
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


if __name__ == "__main__":
    main()
