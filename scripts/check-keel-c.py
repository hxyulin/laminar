#!/usr/bin/env python3
"""Compare a trusted Keel checkout's C programs with Clang on the host."""

import argparse
import subprocess
import tempfile
from pathlib import Path


def run(command):
    return subprocess.run(command, capture_output=True, timeout=30, check=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keel", required=True, type=Path, help="Keel source tree")
    parser.add_argument("--laminar", required=True, type=Path)
    args = parser.parse_args()
    programs = sorted((args.keel / "crates/keel-c/tests/programs").glob("*.c"))
    if not programs:
        parser.error("no Keel C programs found")
    failures = 0
    with tempfile.TemporaryDirectory(prefix="laminar_cc_") as root:
        for source in programs:
            runs = []
            for compiler in (["clang", "-std=c11", "-w"], [args.laminar, "cc"]):
                binary = Path(root) / f"{source.stem}-{len(runs)}"
                result = run([*compiler, source, "-lm", "-o", binary])
                if result.returncode:
                    print(source.name, result.stderr.decode(errors="replace"))
                    break
                result = run([binary])
                runs.append((result.returncode, result.stdout))
            if len(runs) != 2 or runs[0] != runs[1] or runs[0][0] < 0:
                print(f"{source.name}: mismatch or build failure {str(runs)[:400]}")
                failures += 1
    print(f"{len(programs) - failures}/{len(programs)} C programs matched Clang")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
