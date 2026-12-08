#!/usr/bin/env python3
"""Compare two OpenCAL output directories.

CSV files are compared column-by-column (max absolute / relative error);
other artifacts are compared by SHA-256.  The script exits non-zero when a
CSV column exceeds the tolerance or a non-CSV file differs.

Usage:
    python tools/compare_outputs.py baseline/ candidate/ [--rtol 1e-12]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import sys
from pathlib import Path

# Run-specific artifacts: logs carry timestamps and the metadata manifest
# records the absolute output directory, so neither is comparable across runs.
SKIP_SUFFIXES = {".log"}
SKIP_NAMES = {"metadata.yaml"}


def numeric_columns(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            return [], []
        rows = [row for row in reader if row]
    return header, rows


def compare_csv(base: Path, cand: Path, rtol: float) -> list[str]:
    errors: list[str] = []
    base_header, base_rows = numeric_columns(base)
    cand_header, cand_rows = numeric_columns(cand)

    if base_header != cand_header:
        errors.append(f"{base.name}: header mismatch")
        return errors
    if len(base_rows) != len(cand_rows):
        errors.append(
            f"{base.name}: row count {len(base_rows)} != {len(cand_rows)}"
        )
        return errors

    worst_abs = 0.0
    worst_rel = 0.0
    worst_col = 0
    for row_index, (brow, crow) in enumerate(zip(base_rows, cand_rows)):
        if len(brow) != len(crow):
            errors.append(f"{base.name}:{row_index + 2}: column count mismatch")
            return errors
        for col, (b, c) in enumerate(zip(brow, crow)):
            try:
                bv = float(b)
                cv = float(c)
            except ValueError:
                if b != c:
                    errors.append(
                        f"{base.name}:{row_index + 2}:{base_header[col]} "
                        f"'{b}' != '{c}'"
                    )
                    return errors
                continue
            abs_err = abs(bv - cv)
            rel_err = abs_err / max(abs(bv), 1e-300)
            if abs_err > worst_abs:
                worst_abs = abs_err
            if rel_err > worst_rel:
                worst_rel = rel_err
            if abs_err > rtol and rel_err > rtol:
                worst_col = col
                errors.append(
                    f"{base.name}:{row_index + 2}:{base_header[col]} "
                    f"{bv:.17g} != {cv:.17g} (abs={abs_err:.3e}, "
                    f"rel={rel_err:.3e})"
                )
                if len(errors) >= 20:
                    errors.append("... more CSV differences suppressed")
                    return errors

    print(
        f"  {base.name}: max_abs={worst_abs:.3e} max_rel={worst_rel:.3e} "
        f"(col {base_header[worst_col] if base_header else '?'})"
    )
    return errors


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _comparable(path: Path) -> bool:
    return path.suffix.lower() not in SKIP_SUFFIXES and path.name not in SKIP_NAMES


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--rtol", type=float, default=1e-12)
    args = parser.parse_args()

    if not args.baseline.is_dir() or not args.candidate.is_dir():
        print("baseline and candidate must be directories", file=sys.stderr)
        return 2

    base_files = {
        p.relative_to(args.baseline): p
        for p in args.baseline.rglob("*")
        if p.is_file() and _comparable(p)
    }
    cand_files = {
        p.relative_to(args.candidate): p
        for p in args.candidate.rglob("*")
        if p.is_file() and _comparable(p)
    }

    missing = sorted(base_files.keys() - cand_files.keys())
    extra = sorted(cand_files.keys() - base_files.keys())
    errors: list[str] = [f"missing: {p}" for p in missing]
    errors += [f"extra: {p}" for p in extra]

    for rel in sorted(base_files.keys() & cand_files.keys()):
        if rel.suffix.lower() == ".csv":
            errors += compare_csv(base_files[rel], cand_files[rel], args.rtol)
        else:
            if digest(base_files[rel]) != digest(cand_files[rel]):
                errors.append(f"{rel}: binary/hash mismatch")

    if errors:
        print(f"FAIL ({len(errors)} difference(s), rtol={args.rtol:g})")
        for error in errors[:50]:
            print("  " + error)
        return 1

    print(f"PASS (rtol={args.rtol:g})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
