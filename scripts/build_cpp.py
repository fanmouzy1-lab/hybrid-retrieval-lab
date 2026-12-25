"""Build the two native retrieval baselines with a C++17 compiler."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("bruteforce_search", "single_layer_ann")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default=os.environ.get("CXX", "g++"))
    args = parser.parse_args()
    compiler = shutil.which(args.compiler)
    if compiler is None:
        parser.error(f"C++ compiler not found: {args.compiler}. Install a C++17 compiler such as GCC or Clang.")

    bin_dir = ROOT / "bin"
    bin_dir.mkdir(exist_ok=True)
    suffix = ".exe" if sys.platform == "win32" else ""

    for target in TARGETS:
        source = ROOT / "cpp" / f"{target}.cpp"
        executable = bin_dir / f"{target}{suffix}"
        subprocess.run(
            [compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", str(source), "-o", str(executable)],
            check=True,
        )
        print(f"Built {executable.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
