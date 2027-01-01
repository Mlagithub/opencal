#!/usr/bin/env python3
"""Run ctest per label and print pass/fail/skip counts.

Labels match the test targets (unit, simulation, mpi, gpu) plus the unlabeled
repository gates.  The command fails on any failed test or when skipped tests
exceed ``--max-skip`` (default 5), so skipped coverage cannot silently grow.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys

LABELS = ("unit", "simulation", "mpi", "gpu")


def run_ctest(base: list[str], label: str | None, extra: list[str]) -> tuple[int, int, int, int]:
    cmd = list(base)
    if label is None:
        cmd += ["-LE", "^(unit|simulation|mpi|gpu)$"]
        name = "unlabeled"
    else:
        cmd += ["-L", f"^{label}$"]
        name = label
    proc = subprocess.run(cmd + extra, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    failed = 0
    total = 0
    m = re.search(r"(\d+) tests? failed out of (\d+)", out)
    if m:
        failed, total = int(m.group(1)), int(m.group(2))
    else:
        m = re.search(r"Total Tests:/s*(/d+)", out)
        if m:
            total = int(m.group(1))
        if "No tests were found" in out:
            total = 0
    skipped = len(re.findall(r"\(Skipped\)", out))
    passed = max(total - failed - skipped, 0)
    print(f"[ctest:{name}] total={total} passed={passed} failed={failed} skipped={skipped}")
    if proc.returncode != 0:
        sys.stdout.write(out)
        return 1, total, failed, skipped
    return 0, total, failed, skipped


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", required=True)
    parser.add_argument("--config", default="")
    parser.add_argument("--max-skip", type=int, default=5)
    args = parser.parse_args()

    base = ["ctest", "--test-dir", args.test_dir, "--output-on-failure"]
    if args.config:
        base += ["-C", args.config]
    extra: list[str] = []

    rc = 0
    total_skip = 0
    for label in (*LABELS, None):
        code, _total, _failed, skipped = run_ctest(base, label, extra)
        rc = rc or code
        total_skip += skipped
    if total_skip > args.max_skip:
        print(f"[ctest] skipped tests {total_skip} exceed limit {args.max_skip}")
        rc = 1
    return 1 if rc else 0


if __name__ == "__main__":
    raise SystemExit(main())
