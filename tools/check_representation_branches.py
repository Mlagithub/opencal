"""Keep runtime representation branches from growing.

The representation layer exposes a hot-path concept (`StateLayer`); upper
layers must be parameterised on it instead of branching on `RepresentationKind`.
The counts below are a frozen baseline: they may only go down.  Run from
anywhere:

    py -3 tools/check_representation_branches.py
"""
from pathlib import Path
import argparse
import re
import sys

SCANNED_SUFFIXES = {".hpp", ".cpp", ".h", ".cu", ".cuh", ".inl"}
# Count only comparisons and switch labels: `==`/`!=` against an enumerator,
# a `case` label, or the enumerator on the left of a comparison.  Type
# annotations, declarations and the enum definition itself do not branch and
# are not counted.  This is a heuristic gate, not a substitute for review: a
# branch hidden behind an alias variable is not seen.
BRANCH = re.compile(
    r"(?:==|!=)\s*RepresentationKind::"
    r"|case\s+RepresentationKind::"
    r"|RepresentationKind::\w+\s*(?:==|!=)"
)
# Frozen at 2026-12-29 (occurrence counts of the branch pattern above; a line
# with two branches counts twice).
BASELINE_TOTAL = 30
BASELINE_PIPELINE = 11


def scan(root: Path) -> tuple[int, int, dict[str, int]]:
    total = 0
    pipeline = 0
    per_dir: dict[str, int] = {}
    for base in ("include", "src"):
        for path in sorted((root / base).rglob("*")):
            if path.suffix not in SCANNED_SUFFIXES or not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            count = len(BRANCH.findall(text))
            if count == 0:
                continue
            total += count
            rel = path.relative_to(root).as_posix()
            bucket = "/".join(rel.split("/")[:2])
            per_dir[bucket] = per_dir.get(bucket, 0) + count
            if rel.startswith("src/pipeline/"):
                pipeline += count
    return total, pipeline, per_dir


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()
    root = Path(args.root).resolve()

    total, pipeline, per_dir = scan(root)
    print(f"RepresentationKind branches: total={total} (baseline {BASELINE_TOTAL}), "
          f"src/pipeline={pipeline} (baseline {BASELINE_PIPELINE})")
    for bucket in sorted(per_dir):
        print(f"  {bucket}: {per_dir[bucket]}")

    failed = False
    if total > BASELINE_TOTAL:
        print(f"ERROR: representation branches grew by {total - BASELINE_TOTAL}; "
              "parameterise on StateLayer instead of branching on RepresentationKind")
        failed = True
    if pipeline > BASELINE_PIPELINE:
        print(f"ERROR: src/pipeline branches grew by {pipeline - BASELINE_PIPELINE}")
        failed = True
    if not failed:
        print("representation branch gate passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
