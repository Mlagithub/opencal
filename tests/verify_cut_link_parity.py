#!/usr/bin/env python3
"""几何密集算例的 1/2/4 Rank 逐位对拍与 cut-link 计数一致性检查。

对固体球（曲壁与阶梯反弹）和台阶算例分别以 1、2、4 个 rank 运行同一个
配置，比较最终 FieldSnapshot 内区是否逐位一致，并断言各次运行日志中的
全局 cut-link 总数相同且非零。
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import refactor_baseline  # noqa: E402
import verify  # noqa: E402

BASE_CONFIG = """\
Domain:
  Resolution: 10
  Periodic: ["y", "z"]
Physics:
  Model: "IsothermalFlow"
  Representation: "Moment"
  Lattice: "D3Q19"
  Dynamics: "BGK"
  Re: 50.0
  L0: 1.0
  LatticeVelocity: 0.05
InitialCondition:
  type: "UniformFlow"
  velocity: [0.05, 0.0, 0.0]
Execution:
  MaxSteps: 3
  Backend: "CpuSerial"
  Convergence:
    Enabled: false
  Observers:
    - type: "FieldSnapshot"
      interval: 3
Zones:
  - name: "box"
    geometry: { type: "Box", min: [0.0, 0.0, 0.0], max: [1.0, 1.0, 1.0] }
"""

CASES = {
    "sphere_curved": """\
  - name: "sphere"
    geometry:
      type: "Sphere"
      center: [0.4, 0.5, 0.5]
      radius: 0.22
    boundary: "CurvedWall"
""",
    "sphere_bounce": """\
  - name: "sphere"
    geometry:
      type: "Sphere"
      center: [0.4, 0.5, 0.5]
      radius: 0.22
    boundary: "BounceBack"
""",
    "step": """\
  - name: "step_base"
    geometry: { type: "Box", min: [0.0, 0.0, 0.0], max: [0.35, 0.55, 1.0] }
    boundary: "BounceBack"
  - name: "step_upper"
    geometry: { type: "Box", min: [0.35, 0.0, 0.0], max: [0.6, 0.3, 1.0] }
    boundary: "BounceBack"
""",
}

RUNS = [
    ("rank1", 1, ()),
    ("rank2", 2, ((0, 2),)),
    ("rank4", 4, ((0, 2), (1, 2))),
]

LINK_COUNT_PATTERN = re.compile(r"Moment engine:.*\blinks=\s*(\d+)")


def run_case(executable: Path, mpiexec: str, config_path: Path, output_dir: Path,
             ranks: int, overrides: tuple[tuple[int, int], ...]) -> str:
    command = [mpiexec, "-n", str(ranks), str(executable),
               "--config", str(config_path), "--output-dir", str(output_dir)]
    for axis, count in overrides:
        command += ["--set", f"Domain.Decomposition.Blocks[{axis}]={count}"]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=180)
    if result.returncode != 0:
        raise AssertionError(
            f"run failed ({result.returncode}): {' '.join(command)}\n"
            + "\n".join(result.stdout.splitlines()[-12:])
        )
    return result.stdout


def check_case(executable: Path, mpiexec: str, work_dir: Path, name: str,
               zones: str) -> None:
    config_path = work_dir / f"{name}.yaml"
    config_path.write_text(BASE_CONFIG + zones, encoding="utf-8")
    snapshots: dict[str, verify.FieldSnapshot] = {}
    link_counts: dict[str, int] = {}
    for run_key, ranks, overrides in RUNS:
        output_dir = work_dir / f"{name}_{run_key}"
        output = run_case(executable, mpiexec, config_path, output_dir, ranks, overrides)
        matches = LINK_COUNT_PATTERN.findall(output)
        if not matches:
            raise AssertionError(f"{name}/{run_key}: 日志中没有全局 cut-link 计数")
        link_counts[run_key] = int(matches[0])
        snapshot = verify.load_field_snapshot(output_dir, require_pi=True)
        if snapshot.step != 3:
            raise AssertionError(f"{name}/{run_key}: 快照步号 {snapshot.step} != 3")
        snapshots[run_key] = snapshot

    reference_count = link_counts["rank1"]
    if reference_count == 0:
        raise AssertionError(f"{name}: 几何算例没有生成任何 cut link")
    for run_key, count in link_counts.items():
        if count != reference_count:
            raise AssertionError(
                f"{name}/{run_key}: cut-link 计数 {count} != 单 Rank {reference_count}"
            )

    reference = snapshots["rank1"]
    for run_key in ("rank2", "rank4"):
        difference = refactor_baseline.first_difference(reference, snapshots[run_key])
        if difference is not None:
            raise AssertionError(
                f"{name}/{run_key}: 内区快照与单 Rank 不逐位一致: "
                + refactor_baseline.format_difference(difference)
            )
    print(f"{name}: rank1/2/4 逐位一致, cut-link 总数={reference_count}")


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: verify_cut_link_parity.py <opencal_examples> <mpiexec>", file=sys.stderr)
        return 2
    executable = Path(sys.argv[1]).resolve()
    mpiexec = sys.argv[2]
    if not executable.exists():
        raise SystemExit(f"找不到可执行文件 {executable}")
    work_dir = Path(tempfile.mkdtemp(prefix="opencal_cut_link_parity_"))
    try:
        for name, zones in CASES.items():
            check_case(executable, mpiexec, work_dir, name, zones)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
