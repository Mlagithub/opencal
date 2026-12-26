"""Run the geometry benchmark and validate its checksum/schema.

Examples:
  py -3 tools/run_geometry_bench.py --build --output doc/performance/geometry_baseline.json
  py -3 tools/run_geometry_bench.py --baseline doc/performance/geometry_baseline.json
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

REQUIRED_RESULTS = {
    "topology_build",
    "owner_lookup",
    "partition_cut_links",
    "project_boundary_spec",
    "geometry_mapping",
    "sampling_index",
}


def find_executable(root: Path, build_dir: str, explicit: str | None) -> Path | None:
    if explicit:
        path = Path(explicit)
        return path if path.exists() else None
    base = root / build_dir
    candidates = [
        base / "bin" / "opencal_geometry_bench.exe",
        base / "bin" / "opencal_geometry_bench",
        base / "opencal_geometry_bench.exe",
        base / "opencal_geometry_bench",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def validate_report(report: dict, expected_options: dict | None) -> list[str]:
    errors: list[str] = []
    if report.get("schema") != 1:
        errors.append("unexpected benchmark schema")
    if not isinstance(report.get("real_t_bytes"), int):
        errors.append("missing real_t_bytes")
    results = report.get("results")
    if not isinstance(results, list):
        return errors + ["missing results list"]
    names = {item.get("name") for item in results if isinstance(item, dict)}
    missing = REQUIRED_RESULTS - names
    if missing:
        errors.append(f"missing benchmark results: {sorted(missing)}")
    if expected_options:
        options = report.get("options", {})
        for key, value in expected_options.items():
            if options.get(key) != value:
                errors.append(
                    f"option {key} mismatch: report={options.get(key)} expected={value}"
                )
    for item in results:
        if not isinstance(item, dict):
            errors.append("result entry is not an object")
            continue
        checksum = item.get("checksum")
        if not isinstance(checksum, str) or len(checksum) != 16:
            errors.append(f"{item.get('name')}: invalid checksum")
        for key in ("cold_ms", "warm_ms"):
            value = item.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                errors.append(f"{item.get('name')}: invalid {key}")
    return errors


def compare_baseline(report: dict, baseline: dict) -> list[str]:
    errors: list[str] = []
    report_options = report.get("options", {})
    baseline_options = baseline.get("options", {})
    if report_options != baseline_options:
        errors.append(
            f"baseline options differ: report={report_options} baseline={baseline_options}"
        )
    if report.get("real_t_bytes") != baseline.get("real_t_bytes"):
        errors.append("baseline real_t precision differs")
    report_checksums = {
        item["name"]: item["checksum"]
        for item in report.get("results", [])
        if isinstance(item, dict) and "name" in item
    }
    baseline_checksums = {
        item["name"]: item["checksum"]
        for item in baseline.get("results", [])
        if isinstance(item, dict) and "name" in item
    }
    for name, checksum in report_checksums.items():
        if baseline_checksums.get(name) != checksum:
            errors.append(
                f"checksum drift for {name}: report={checksum} "
                f"baseline={baseline_checksums.get(name)}"
            )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", default="build/cpu-release")
    parser.add_argument("--exe", default=None)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--output", default=None)
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--cols", type=int, default=32)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--halo", type=int, default=1)
    parser.add_argument("--mpi-processes", type=int, default=1)
    parser.add_argument("--mpiexec", default="mpiexec")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    if args.build:
        subprocess.run(
            [
                "cmake",
                "--build",
                str(root / args.build_dir),
                "--target",
                "opencal_geometry_bench",
            ],
            cwd=root,
            check=True,
        )
    executable = find_executable(root, args.build_dir, args.exe)
    if executable is None:
        print(
            f"geometry benchmark executable not found under {args.build_dir}; "
            "build the opencal_geometry_bench target first",
            file=sys.stderr,
        )
        return 1

    output_path = Path(args.output) if args.output else None
    if output_path is not None and not output_path.is_absolute():
        output_path = root / output_path
    temp_file = None
    if output_path is None:
        temp_file = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        temp_file.close()
        output_path = Path(temp_file.name)

    command = [
        str(executable),
        "--samples",
        str(args.samples),
        "--warmup",
        str(args.warmup),
        "--cols",
        str(args.cols),
        "--rows",
        str(args.rows),
        "--depth",
        str(args.depth),
        "--halo",
        str(args.halo),
        "--json-out",
        str(output_path),
    ]
    if args.mpi_processes > 1:
        command = [args.mpiexec, "-n", str(args.mpi_processes)] + command

    completed = subprocess.run(command, cwd=root, capture_output=True, text=True)
    if completed.returncode != 0:
        print(completed.stdout, file=sys.stderr)
        print(completed.stderr, file=sys.stderr)
        return completed.returncode

    try:
        report = json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        print(f"failed to read benchmark report: {error}", file=sys.stderr)
        return 1

    expected_options = {
        "samples": args.samples,
        "warmup": args.warmup,
        "cols": args.cols,
        "rows": args.rows,
        "depth": args.depth,
        "halo": args.halo,
    }
    errors = validate_report(report, expected_options)
    if args.baseline:
        baseline_path = Path(args.baseline)
        if not baseline_path.is_absolute():
            baseline_path = root / baseline_path
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        errors.extend(compare_baseline(report, baseline))
    if errors:
        for error in errors:
            print(f"[geometry-bench] {error}", file=sys.stderr)
        return 1

    for item in report["results"]:
        print(
            f"{item['name']}: cold_ms={item['cold_ms']:.6f} "
            f"warm_ms={item['warm_ms']:.6f} checksum={item['checksum']}"
        )
    print(
        f"geometry benchmark passed: mpi_size={report.get('mpi_size')} "
        f"real_t_bytes={report.get('real_t_bytes')} output={output_path}"
    )
    if temp_file is not None:
        output_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
