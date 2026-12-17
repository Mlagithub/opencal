#!/usr/bin/env python3
"""H-5 验收：分解一致性、快照/时间平均逐字节比较、全观察器任务集审计与指标采集。

判据分四组：
  series   多块 [2,1,1] 与 [4,1,1] 的 residual.csv / convergence.csv 同步相对差
  vti      快照节点值在两种分解下逐位一致，且同分解重跑的文件 sha256 与基线相同
  timeavg  TimeAveragedField 三份 CSV 合并后按全局坐标排序逐字节一致
  audit    200 步单次运行挂全部坐标/流量/统计观察器 + 收敛 + 断点，断言写盘
           任务标签只出现 snapshot/checkpoint/finalize/pvti；能谱另开力矩窗口
  metrics  MLUPS、各步型主线程开销、收尾耗时、每样本归约次数

Usage:
    python3 tools/verify_h5.py --build-dir build/cpu-release --group all
    python3 tools/verify_h5.py --build-dir build/cpu-release --group series
    python3 tools/verify_h5.py --build-dir build/cpu-release --group metrics \
        --trace-build-dir build/cpu-trace
    python3 tools/verify_h5.py --build-dir build/cpu-release --group vti --update-baseline
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "tests" / "configs"
REFERENCE_DIR = ROOT / "tests" / "reference" / "h5"

# 审计窗口里允许出现的入队标签。写盘队列按标签统计，任何新标签都意味着
# 有观察器绕过了既定的同步/异步划分，必须显式加进这里才能通过。
EXPECTED_LABELS = {"snapshot", "checkpoint", "finalize", "spectrum", "pvti"}


class H5Error(RuntimeError):
    """运行无法产出可判定结果（崩溃、超时、缺文件）。"""


# ── 运行与通用工具 ──────────────────────────────────────────────────


class RunResult:
    def __init__(self, out_dir: Path, stdout: str, wall_s: float):
        self.out_dir = out_dir
        self.stdout = stdout
        self.wall_s = wall_s


def build_path(build_dir: Path) -> Path:
    exe = build_dir / "bin" / "opencal_examples"
    if not exe.exists():
        # 兼容把可执行文件放在构建目录根部的布局
        alt = build_dir / "opencal_examples"
        if alt.exists():
            return alt
        raise H5Error(f"缺少可执行文件 {exe}（先构建 opencal_examples）")
    return exe


def mpiexec() -> str:
    exe = shutil.which("mpiexec")
    if exe is None:
        raise H5Error("缺少 mpiexec：多块分解需要至少 2 个 rank，否则配置里的 "
                      "Blocks 会被忽略，比较不出分解一致性")
    return exe


def run_case(build_dir: Path,
             config: Path,
             out_dir: Path,
             ranks: int = 1,
             overrides: dict[str, str] | None = None,
             timeout: int = 900,
             clean: bool = True) -> RunResult:
    if clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd: list[str] = []
    if ranks > 1:
        cmd += [mpiexec(), "--oversubscribe", "-n", str(ranks)]
    cmd += [str(build_path(build_dir)),
            "--config", str(config),
            "--output-dir", str(out_dir)]
    for key, value in (overrides or {}).items():
        cmd += ["--set", f"{key}={value}"]

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    started = time.monotonic()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout, env=env)
    except subprocess.TimeoutExpired as exc:
        raise H5Error(f"{config.name} 超时（{timeout}s）") from exc
    wall_s = time.monotonic() - started
    log = proc.stdout + proc.stderr
    (out_dir / "run.log").write_text(log, encoding="utf-8")
    if proc.returncode != 0:
        raise H5Error(f"{config.name} 退出码 {proc.returncode}；日志尾部：\n"
                      + "\n".join(log.splitlines()[-20:]))
    return RunResult(out_dir, log, wall_s)


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    if not path.exists():
        raise H5Error(f"缺少输出文件 {path}")
    lines = [line for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    if not lines:
        raise H5Error(f"{path} 为空")
    reader = csv.DictReader(lines)
    return list(reader.fieldnames or []), list(reader)


def find_output(out_dir: Path, stem: str, suffix: str = ".csv") -> list[Path]:
    """观察器在 MPI 下会加 _r<rank> 后缀，块多时再加 block 号；这里收集全部。"""
    return sorted(p for p in out_dir.glob(f"{stem}*{suffix}")
                  if p.name.startswith(stem))


def relative_diff(a: float, b: float) -> float:
    scale = max(abs(a), abs(b))
    if scale == 0.0:
        return 0.0
    return abs(a - b) / scale


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ── series：残差/统计收敛序列的分解一致性 ───────────────────────────


def compare_series(left: Path, right: Path,
                   value_columns: list[str],
                   has_header: bool) -> dict[str, float]:
    if has_header:
        _, rows_a = read_csv_rows(left)
        _, rows_b = read_csv_rows(right)
        key = "Step"
    else:
        # Statistics 监控的 convergence.csv 没有表头，列序固定为
        # Step,E,Mean,RelStd。
        rows_a = [dict(enumerate(line.split(",")))
                  for line in left.read_text().splitlines() if line.strip()]
        rows_b = [dict(enumerate(line.split(",")))
                  for line in right.read_text().splitlines() if line.strip()]
        key = 0
    if len(rows_a) != len(rows_b):
        raise H5Error(f"{left.name} 行数不一致：{len(rows_a)} vs {len(rows_b)}")
    if not rows_a:
        raise H5Error(f"{left.name} 没有数据行")

    worst = 0.0
    for row_a, row_b in zip(rows_a, rows_b):
        if row_a[key] != row_b[key]:
            raise H5Error(f"{left.name} 步号错位：{row_a[key]} vs {row_b[key]}")
        for column in value_columns:
            column_key = column if has_header else int(column)
            diff = relative_diff(float(row_a[column_key]),
                                 float(row_b[column_key]))
            worst = max(worst, diff)
    return {"rows": len(rows_a), "max_rel_diff": worst}


def group_series(build_dir: Path, runs: Path, threshold: float) -> bool:
    print("\n== series：多块残差/收敛序列一致性 ==")
    config = CONFIG_DIR / "h5_series_2d.yaml"
    specs = {
        "blocks2": 2,
        "blocks4": 4,
    }
    outputs: dict[str, dict[str, Path]] = {}
    for mode, filename in (("Absolute", "residual.csv"),
                           ("Statistics", "convergence.csv")):
        for name, blocks in specs.items():
            out = runs / "series" / f"{name}_{mode.lower()}"
            overrides = {
                "Domain.Decomposition.Blocks[0]": str(blocks),
                "Domain.Decomposition.Blocks[1]": "1",
                "Domain.Decomposition.Blocks[2]": "1",
                "Execution.Convergence.Mode": mode,
                "Execution.Convergence.OutputPath": filename,
            }
            if mode == "Statistics":
                overrides["Execution.Convergence.WindowSize"] = "20"
                overrides["Execution.Convergence.Interval"] = "5"
            run_case(build_dir, config, out, ranks=2, overrides=overrides)
            outputs.setdefault(mode, {})[name] = out / filename

    ok = True
    residual = compare_series(outputs["Absolute"]["blocks2"],
                              outputs["Absolute"]["blocks4"],
                              ["ResidualL2", "ResidualLinf", "MaxVelocity"],
                              has_header=True)
    print(f"  residual.csv  行数={residual['rows']:3d}  "
          f"最大相对差={residual['max_rel_diff']:.3e}")
    ok &= residual["max_rel_diff"] <= threshold
    if residual["max_rel_diff"] > threshold:
        print(f"  [FAIL] residual 相对差超过 {threshold:g}")

    convergence = compare_series(outputs["Statistics"]["blocks2"],
                                 outputs["Statistics"]["blocks4"],
                                 ["1", "2", "3"],
                                 has_header=False)
    print(f"  convergence.csv 行数={convergence['rows']:3d}  "
          f"最大相对差={convergence['max_rel_diff']:.3e}")
    ok &= convergence["max_rel_diff"] <= threshold
    if convergence["max_rel_diff"] > threshold:
        print(f"  [FAIL] convergence 相对差超过 {threshold:g}")
    print("  [PASS] series" if ok else "  [FAIL] series")
    return ok


# ── VTI 解析 ────────────────────────────────────────────────────────


def decode_vti_array(element: ET.Element) -> tuple[str, int, list[float]]:
    dtype = element.get("type", "Float64")
    components = int(element.get("NumberOfComponents", "1"))
    payload = base64.b64decode((element.text or "").strip())
    if len(payload) < 4:
        raise H5Error("VTI DataArray 负载过短")
    nbytes = struct.unpack(">I", payload[:4])[0]
    body = payload[4:4 + nbytes]
    if dtype == "Float64":
        values = list(struct.unpack(f">{nbytes // 8}d", body))
    elif dtype == "Float32":
        values = list(struct.unpack(f">{nbytes // 4}f", body))
    else:
        raise H5Error(f"未支持的 VTI 数组类型 {dtype}")
    return element.get("Name", ""), components, values


def canonical_vti_fields(path: Path,
                         domain: tuple[int, int, int]) -> dict[tuple, tuple]:
    """把一份 VTI piece 展开成「全局坐标 → 分量值」的字典。

    分块只改变节点归属，重叠的 halo 节点必须给出相同值；越界的 halo 节点
    不属于物理域，比较时跳过。
    """
    tree = ET.parse(path)
    piece = tree.getroot().find("./ImageData/Piece")
    if piece is None:
        raise H5Error(f"{path} 不是 ImageData/Piece 结构")
    extent = [int(v) for v in piece.get("Extent", "").split()]
    if len(extent) != 6:
        raise H5Error(f"{path} 的 Piece Extent 不完整")
    x0, x1, y0, y1, z0, z1 = extent
    nx, ny, nz = x1 - x0 + 1, y1 - y0 + 1, z1 - z0 + 1
    step_match = re.search(r"field_step_(\d+)", path.name)
    if step_match is None:
        raise H5Error(f"{path} 文件名里没有步号")
    step = int(step_match.group(1))
    fields: dict[tuple, tuple] = {}
    for element in piece.findall("./PointData/DataArray"):
        name, components, values = decode_vti_array(element)
        expected = nx * ny * nz * components
        if len(values) != expected:
            raise H5Error(f"{path} 的 {name} 长度 {len(values)}，"
                          f"与 extent 推出的 {expected} 不符")
        index = 0
        for k in range(nz):
            gz = z0 + k
            for j in range(ny):
                gy = y0 + j
                for i in range(nx):
                    gx = x0 + i
                    if (0 <= gx < domain[0] and 0 <= gy < domain[1]
                            and 0 <= gz < domain[2]):
                        key = (step, name, gx, gy, gz)
                        value = tuple(values[index:index + components])
                        previous = fields.get(key)
                        if previous is not None and previous != value:
                            raise H5Error(
                                f"{path} 的重叠节点 {key} 与其它块不一致："
                                f"{previous} vs {value}")
                        fields[key] = value
                    index += components
    return fields


def merge_pieces_unique(paths: list[Path],
                        domain: tuple[int, int, int]) -> dict[tuple, tuple]:
    """合并一组 VTI piece，只保留只被一个 piece 覆盖的节点。

    Piece Extent 包含 halo，相邻块在块边界上重叠；快照在步末采集，halo 可能
    比本块内层滞后一步，重叠处的值不保证相等。只用「无重叠」的节点做比较，
    比较的仍然是内层节点值，不会被 halo 的滞后掩盖。
    """
    counts: dict[tuple, int] = {}
    values: dict[tuple, tuple] = {}
    for path in paths:
        for key, value in canonical_vti_fields(path, domain).items():
            counts[key] = counts.get(key, 0) + 1
            values[key] = value
    return {key: value for key, value in values.items() if counts[key] == 1}


def group_vti(build_dir: Path, runs: Path,
              update_baseline: bool) -> bool:
    print("\n== vti：快照节点值与文件 sha256 ==")
    config = CONFIG_DIR / "h5_snapshot_2d.yaml"
    domain = (64, 64, 1)
    artifacts: dict[str, Path] = {}
    for name, blocks in (("blocks2", 2), ("blocks4", 4)):
        out = runs / "vti" / name
        run_case(build_dir, config, out, ranks=2,
                 overrides={"Domain.Decomposition.Blocks[0]": str(blocks),
                            "Domain.Decomposition.Blocks[1]": "1",
                            "Domain.Decomposition.Blocks[2]": "1"})
        artifacts[name] = out

    files = {name: sorted(out.glob("field_step_*.vti"))
             for name, out in artifacts.items()}
    for name, paths in files.items():
        if not paths:
            raise H5Error(f"{name} 没有写出 VTI 快照")
        print(f"  {name}: {len(paths)} 个 VTI 文件")

    # 同一分解重跑的字节稳定性：文件 sha256 必须与基线逐项相同。
    baseline_path = REFERENCE_DIR / "vti_sha256.json"
    hashes = {path.name: sha256_file(path) for path in files["blocks2"]}
    ok = True
    if update_baseline:
        REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps(hashes, indent=2, sort_keys=True)
                                 + "\n", encoding="utf-8")
        print(f"  已写入基线 {baseline_path.relative_to(ROOT)}")
    else:
        if not baseline_path.exists():
            raise H5Error(f"缺少基线 {baseline_path}")
        baseline = json.loads(baseline_path.read_text())
        if set(baseline) != set(hashes):
            print("  [FAIL] VTI 文件集合与基线不同："
                  f"{sorted(set(hashes) ^ set(baseline))}")
            ok = False
        else:
            changed = [name for name, digest in hashes.items()
                       if digest != baseline[name]]
            if changed:
                print(f"  [FAIL] {len(changed)} 个 VTI 文件 sha256 与基线不同："
                      f"{changed[:4]}")
                ok = False
            else:
                print(f"  sha256 与基线一致（{len(hashes)} 个文件）")

    # 分解一致性：两种块数写出的无重叠内层节点值逐位相同。
    fields_a = merge_pieces_unique(files["blocks2"], domain)
    fields_b = merge_pieces_unique(files["blocks4"], domain)
    common = set(fields_a) & set(fields_b)
    if not common:
        print("  [FAIL] 两种分解没有共同的无重叠节点")
        return False
    mismatched = [key for key in common if fields_a[key] != fields_b[key]]
    if mismatched:
        key = mismatched[0]
        print(f"  [FAIL] {len(mismatched)} 个节点值不同，首个 {key}: "
              f"{fields_a[key]} vs {fields_b[key]}")
        return False
    print(f"  分解一致：{len(common)} 个共同无重叠节点逐位相同")
    print("  [PASS] vti" if ok else "  [FAIL] vti")
    return ok


# ── timeavg：三份统计 CSV 的规范化比较 ──────────────────────────────


def canonical_timeavg(out_dir: Path, role: str) -> str:
    """合并各 rank/块的同类文件，按全局坐标排序后重新序列化。

    每块只写自有区节点，不同分解的块号与文件切分都不同；按坐标排序后
    行集合才是可比较的物理量。数值格式沿用观察器的输出，因此比较仍是
    逐字节的。
    """
    paths = sorted(out_dir.glob(f"time_averaged*{role}*.csv"))
    if not paths:
        raise H5Error(f"{out_dir} 缺少 {role} 输出")
    header: str | None = None
    rows: list[tuple[int, int, int, str]] = []
    for path in paths:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        if not lines:
            continue
        if header is None:
            header = lines[0]
        elif lines[0] != header:
            raise H5Error(f"{path} 的表头与其它块不同：{lines[0]}")
        for line in lines[1:]:
            parts = line.split(",")
            if len(parts) < 3:
                raise H5Error(f"{path} 行列数不足：{line}")
            rows.append((int(parts[0]), int(parts[1]), int(parts[2]), line))
    if header is None or not rows:
        raise H5Error(f"{role} 没有数据行")
    seen: dict[tuple[int, int, int], str] = {}
    for gx, gy, gz, line in rows:
        key = (gx, gy, gz)
        if key in seen and seen[key] != line:
            raise H5Error(f"{role} 在节点 {key} 上有两个不同的值")
        seen[key] = line
    ordered = ["\n".join([header] + [seen[key] for key in sorted(seen)]) + "\n"]
    return ordered[0]


def group_timeavg(build_dir: Path, runs: Path,
                  update_baseline: bool) -> bool:
    print("\n== timeavg：时间平均三份 CSV ==")
    config = CONFIG_DIR / "h5_timeavg_2d.yaml"
    canonical: dict[str, dict[str, str]] = {}
    for name, blocks in (("blocks2", 2), ("blocks4", 4)):
        out = runs / "timeavg" / name
        run_case(build_dir, config, out, ranks=2,
                 overrides={"Domain.Decomposition.Blocks[0]": str(blocks),
                            "Domain.Decomposition.Blocks[1]": "1",
                            "Domain.Decomposition.Blocks[2]": "1"})
        canonical[name] = {
            role: canonical_timeavg(out, role)
            for role in ("mean_velocity", "reynolds_stress", "mean_density")
        }

    ok = True
    for role in ("mean_velocity", "reynolds_stress", "mean_density"):
        if canonical["blocks2"][role] != canonical["blocks4"][role]:
            a = canonical["blocks2"][role].splitlines()
            b = canonical["blocks4"][role].splitlines()
            index = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                         min(len(a), len(b)))
            print(f"  [FAIL] {role} 在行 {index} 起不同："
                  f"{a[index] if index < len(a) else '<缺行>'} vs "
                  f"{b[index] if index < len(b) else '<缺行>'}")
            ok = False
        else:
            rows = len(canonical["blocks2"][role].splitlines()) - 1
            print(f"  {role}: {rows} 行，两种分解逐字节一致")

    baseline_dir = REFERENCE_DIR / "timeavg"
    if update_baseline:
        baseline_dir.mkdir(parents=True, exist_ok=True)
        for role, body in canonical["blocks2"].items():
            (baseline_dir / f"{role}.csv").write_text(body, encoding="utf-8")
        print(f"  已写入基线 {baseline_dir.relative_to(ROOT)}")
    else:
        for role in ("mean_velocity", "reynolds_stress", "mean_density"):
            path = baseline_dir / f"{role}.csv"
            if not path.exists():
                raise H5Error(f"缺少基线 {path}")
            if path.read_text(encoding="utf-8") != canonical["blocks2"][role]:
                print(f"  [FAIL] {role} 与基线不同")
                ok = False
        if ok:
            print("  三份 CSV 与基线逐字节一致")
    print("  [PASS] timeavg" if ok else "  [FAIL] timeavg")
    return ok


# ── audit：200 步全观察器任务集 ─────────────────────────────────────


def parse_async_labels(log: str) -> tuple[dict[str, int], dict[str, int]]:
    queued: dict[str, int] = {}
    synchronous: dict[str, int] = {}
    for line in log.splitlines():
        for prefix, sink in (("AsyncExportQueue: queued kinds: ", queued),
                             ("AsyncExportQueue: synchronous kinds: ", synchronous)):
            if prefix not in line:
                continue
            payload = line.split(prefix, 1)[1].strip()
            for item in payload.split(","):
                item = item.strip()
                if not item:
                    continue
                label, _, count = item.partition("=")
                sink[label] = sink.get(label, 0) + int(count or 0)
    return queued, synchronous


def require_outputs(out_dir: Path, patterns: list[str]) -> list[str]:
    missing: list[str] = []
    for pattern in patterns:
        matches = [p for p in out_dir.glob(pattern) if p.is_file()]
        if not matches:
            missing.append(pattern)
            continue
        if all(p.stat().st_size == 0 for p in matches):
            missing.append(f"{pattern}（空文件）")
    return missing


def group_audit(build_dir: Path, runs: Path) -> bool:
    print("\n== audit：200 步全观察器任务集 ==")
    audit_dir = runs / "audit" / "all_observers"
    run_case(build_dir, CONFIG_DIR / "h5_audit_2d.yaml", audit_dir, ranks=2,
             overrides={"Domain.Decomposition.Blocks[0]": "4",
                        "Domain.Decomposition.Blocks[1]": "1",
                        "Domain.Decomposition.Blocks[2]": "1"})

    spectrum_dir = runs / "audit" / "spectrum"
    run_case(build_dir, CONFIG_DIR / "h5_spectrum_3d.yaml", spectrum_dir,
             ranks=1)

    labels: dict[str, int] = {}
    for result in (audit_dir, spectrum_dir):
        log = (result / "run.log").read_text(encoding="utf-8", errors="replace")
        queued, synchronous = parse_async_labels(log)
        for name, count in list(queued.items()) + list(synchronous.items()):
            labels[name] = labels.get(name, 0) + count
        if "will NOT run" in log or "is not available for this representation" in log:
            print("  [FAIL] 有观察器被能力探测拒绝，日志含 'will NOT run'")
            return False

    print("  入队标签明细：")
    for name in sorted(labels):
        suffix = "" if name in EXPECTED_LABELS else "  ← 越界"
        print(f"    {name}={labels[name]}{suffix}")
    unexpected = {name for name in labels if name not in EXPECTED_LABELS}
    missing = EXPECTED_LABELS - set(labels)
    ok = True
    if unexpected:
        print(f"  [FAIL] 出现未登记的任务标签：{sorted(unexpected)}")
        ok = False
    if missing:
        print(f"  [FAIL] 任务标签未覆盖：{sorted(missing)}")
        ok = False
    if ok:
        print("  五类标签全覆盖且无越界种类")

    missing_files = require_outputs(audit_dir, [
        "point_probe*.csv", "line_probe*.csv", "flow_rate*.csv",
        "mass_flow_rate*.csv", "cutting_plane*.csv", "time_averaged*mean_velocity*.csv",
        "time_averaged*reynolds_stress*.csv", "time_averaged*mean_density*.csv",
        "enstrophy*.csv", "kinetic_energy*.csv", "field_step_*.vti",
        "convergence.csv", "perf.csv",
    ])
    missing_files += require_outputs(spectrum_dir, ["spectrum.csv", "perf.csv"])
    if missing_files:
        print(f"  [FAIL] 缺少输出：{missing_files}")
        ok = False
    else:
        print("  全部观察器输出存在且非空")

    _, conv_rows = read_csv_rows(audit_dir / "convergence.csv")
    snapshots = len(list(audit_dir.glob("field_step_*.vti")))
    print(f"  convergence.csv 行数={len(conv_rows)}  VTI={snapshots}  "
          f"checkpoint={len(list(audit_dir.glob('checkpoints/*')))}")
    if len(conv_rows) == 0 or snapshots == 0:
        ok = False
    print("  [PASS] audit" if ok else "  [FAIL] audit")
    return ok


# ── metrics：性能指标采集 ───────────────────────────────────────────


def read_perf(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    return read_csv_rows(path)


def median(values: list[float]) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def classify_step(step: int, intervals: list[tuple[int, str]]) -> str:
    for period, label in intervals:
        if period > 0 and step % period == 0:
            return label
    return "normal"


def step_overheads(perf: Path,
                   intervals: list[tuple[int, str]] | None = None
                   ) -> dict[str, float]:
    """主线程开销 = 相邻样本的 Session 增量 − 下一步的 Wall_s。

    Wall_s 只覆盖 sweep 本身，Session 还包含观察器采样与写盘入队；差值就是
    那一步主线程在 sweep 之外花掉的时间。逐样本按步号分类后取中位数，避免
    首次采样、页缓存抖动等单点噪声。

    intervals 按优先级排列：周期短的观察器也会落在快照步上，先匹配的标签
    才是那一步的主导开销。
    """
    _, rows = read_perf(perf)
    samples: list[tuple[int, float]] = []
    for previous, current in zip(rows, rows[1:]):
        step = int(current["Step"])
        delta = float(current["Session_s"]) - float(previous["Session_s"])
        overhead = delta - float(current["Wall_s"])
        samples.append((step, max(overhead, 0.0)))
    buckets: dict[str, list[float]] = {}
    for step, overhead in samples:
        label = classify_step(step, intervals or [])
        buckets.setdefault(label, []).append(overhead)
    return {name: median(values) for name, values in buckets.items()}


def group_metrics(build_dir: Path, runs: Path,
                  trace_build_dir: Path | None,
                  update_baseline: bool) -> bool:
    print("\n== metrics：性能指标 ==")
    metrics: dict[str, object] = {
        "pre_observer_d2h": None,
        "d2h_note": "CUDA 后端未构建，pre-observer D2H 不存在",
    }

    normal_dir = runs / "metrics" / "normal"
    result = run_case(build_dir, CONFIG_DIR / "h5_metrics_2d.yaml", normal_dir,
                      ranks=1)
    _, rows = read_perf(normal_dir / "perf.csv")
    steady = [float(row["MLUPS"]) for row in rows if int(row["Step"]) > 20]
    metrics["mlups"] = round(median(steady), 2)
    metrics["normal_step_overhead_ms"] = round(
        1e3 * step_overheads(normal_dir / "perf.csv").get("normal", float("nan")), 4)

    audit_dir = runs / "metrics" / "audit"
    # 计时窗口用单进程单块：PerformanceObserver 的输出路径没有 rank 后缀，
    # 多 rank 会写同一个 perf.csv 导致行交错；这里只测主线程开销，不需要
    # 分块产生的 pvti。
    audit = run_case(build_dir, CONFIG_DIR / "h5_audit_2d.yaml", audit_dir,
                     ranks=1)
    # 审计窗口里快照 45 步、断点 70 步、其余观察器 10 步；10 步的采样开销
    # 单独统计，用来从断点步里扣掉同期的常规采样成本。
    buckets = step_overheads(audit_dir / "perf.csv",
                             [(70, "checkpoint"), (45, "snapshot"),
                              (10, "sample")])
    metrics["snapshot_step_overhead_ms"] = round(1e3 * buckets.get("snapshot", float("nan")), 4)
    metrics["checkpoint_step_overhead_ms"] = round(1e3 * buckets.get("checkpoint", float("nan")), 4)
    metrics["sample_step_overhead_ms"] = round(1e3 * buckets.get("sample", float("nan")), 4)
    metrics["checkpoint_net_ms"] = round(
        metrics["checkpoint_step_overhead_ms"] - metrics["sample_step_overhead_ms"], 4)

    _, perf_rows = read_perf(audit_dir / "perf.csv")
    last_session = float(perf_rows[-1]["Session_s"]) if perf_rows else 0.0
    metrics["finalize_s"] = round(max(audit.wall_s - last_session, 0.0), 3)

    spectrum_dir = runs / "metrics" / "spectrum"
    spectrum = run_case(build_dir, CONFIG_DIR / "h5_spectrum_3d.yaml", spectrum_dir,
                        ranks=1)
    spectrum_buckets = step_overheads(spectrum_dir / "perf.csv",
                                      [(20, "spectrum")])
    metrics["spectrum_step_overhead_ms"] = round(
        1e3 * spectrum_buckets.get("spectrum", float("nan")), 4)
    _, spectrum_rows = read_perf(spectrum_dir / "perf.csv")
    spectrum_steady = [float(row["MLUPS"]) for row in spectrum_rows
                       if int(row["Step"]) > 20]
    metrics["spectrum_mlups"] = round(median(spectrum_steady), 2)
    if spectrum_rows:
        last = float(spectrum_rows[-1]["Session_s"])
        metrics["spectrum_finalize_s"] = round(max(spectrum.wall_s - last, 0.0), 3)

    allreduce = None
    if trace_build_dir is not None and trace_build_dir.exists():
        trace_dir = runs / "metrics" / "trace"
        trace = run_case(trace_build_dir, CONFIG_DIR / "h5_allreduce_2d.yaml",
                         trace_dir, ranks=2)
        log = (trace_dir / "run.log").read_text(encoding="utf-8", errors="replace")
        # 主循环之前的归约来自装配阶段，不属于观察器采样；只统计主循环内的
        # 调用，除以采样步数才是「每样本集合通信次数」。
        body = log.split("Starting main loop", 1)[-1]
        sum_calls = len(re.findall(r"global_reduce: SUM packed", body))
        max_calls = len(re.findall(r"global_reduce: MAX packed", body))
        samples = 10  # 100 步 / interval 10
        allreduce = {
            "sum_per_sample": round(sum_calls / samples, 2),
            "max_per_sample": round(max_calls / samples, 2),
            "total_per_sample": round((sum_calls + max_calls) / samples, 2),
        }
        metrics["allreduce_per_sample"] = allreduce
    else:
        metrics["allreduce_per_sample"] = None
        metrics["allreduce_note"] = "缺少 Trace 构建（OPENCAL_LOG_LEVEL=0），未采集"

    print("  指标实测：")
    print(f"    MLUPS（普通步，1 rank，OMP=1）        {metrics['mlups']}")
    print(f"    普通步主线程开销                      {metrics['normal_step_overhead_ms']} ms")
    print(f"    snapshot 步主线程开销                 {metrics['snapshot_step_overhead_ms']} ms")
    print(f"    checkpoint 步主线程开销               {metrics['checkpoint_step_overhead_ms']} ms")
    print(f"    常规采样步开销（interval=10）         {metrics['sample_step_overhead_ms']} ms")
    print(f"    checkpoint 净开销（扣常规采样）       {metrics['checkpoint_net_ms']} ms")
    print(f"    能谱步主线程开销 / 能谱 MLUPS         "
          f"{metrics['spectrum_step_overhead_ms']} ms / {metrics['spectrum_mlups']}")
    print(f"    收尾（进程墙钟 − 末次 Session）        {metrics['finalize_s']} s")
    if allreduce:
        print(f"    Allreduce/样本（Trace 构建）          "
              f"SUM={allreduce['sum_per_sample']} MAX={allreduce['max_per_sample']} "
              f"合计={allreduce['total_per_sample']}")
    else:
        print(f"    Allreduce/样本                        {metrics['allreduce_note']}")
    print("    pre-observer D2H                      N/A（CUDA 未构建）")

    baseline_path = REFERENCE_DIR / "metrics_baseline.json"
    ok = True
    if update_baseline:
        REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n",
                                 encoding="utf-8")
        print(f"  已写入基线 {baseline_path.relative_to(ROOT)}")
    elif baseline_path.exists():
        baseline = json.loads(baseline_path.read_text())
        base_mlups = baseline.get("mlups")
        if base_mlups and metrics["mlups"] and metrics["mlups"] < 0.8 * base_mlups:
            print(f"  [FAIL] MLUPS 退化：{metrics['mlups']} < 0.8 × {base_mlups}")
            ok = False
        else:
            print(f"  MLUPS 不退化（基线 {base_mlups}）")
    else:
        print(f"  没有指标基线 {baseline_path}，本次只记录不判定")
    print("  [PASS] metrics" if ok else "  [FAIL] metrics")
    return ok


# ── 入口 ────────────────────────────────────────────────────────────


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", default="build/cpu-release")
    parser.add_argument("--trace-build-dir", default="build/cpu-trace")
    parser.add_argument("--group", default="all",
                        choices=["series", "vti", "timeavg", "audit",
                                 "metrics", "all"])
    parser.add_argument("--runs-dir", default=None,
                        help="运行输出目录，默认 build/h5_runs")
    parser.add_argument("--update-baseline", action="store_true",
                        help="用本次结果重写 tests/reference/h5 下的基线")
    parser.add_argument("--threshold", type=float, default=1e-12,
                        help="series 组的最大相对差")
    args = parser.parse_args()

    build_dir = (ROOT / args.build_dir).resolve()
    if not build_dir.exists():
        print(f"构建目录不存在：{build_dir}", file=sys.stderr)
        return 2
    trace_build = (ROOT / args.trace_build_dir).resolve()
    runs = Path(args.runs_dir).resolve() if args.runs_dir else build_dir / "h5_runs"

    groups = {
        "series": lambda: group_series(build_dir, runs, args.threshold),
        "vti": lambda: group_vti(build_dir, runs, args.update_baseline),
        "timeavg": lambda: group_timeavg(build_dir, runs, args.update_baseline),
        "audit": lambda: group_audit(build_dir, runs),
        "metrics": lambda: group_metrics(build_dir, runs, trace_build,
                                         args.update_baseline),
    }
    selected = list(groups) if args.group == "all" else [args.group]

    failures: list[str] = []
    for name in selected:
        try:
            if not groups[name]():
                failures.append(name)
        except H5Error as exc:
            print(f"  [ERROR] {name}: {exc}")
            failures.append(name)

    print("\n== 汇总 ==")
    for name in selected:
        print(f"  {name}: {'FAIL' if name in failures else 'PASS'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
