#!/usr/bin/env python3
"""验证门禁：运行算例、抽取物理量、与解析解或基准参考值比对。

解析解由本文件的公式给出；参考数据放在 tests/reference/*.csv，首行用
`# source:` 记录出处。清单入口是 tools/verification/cases.yaml，各算例族
分文件放在 tools/verification/cases/。

Usage:
    python tools/verify.py                 # 跑全部门禁
    python tools/verify.py --list          # 只打印清单与判据
    python tools/verify.py --tier A        # 按清单的 tier 字段过滤
    python tools/verify.py --case tgv_decay --keep-runs
    python tools/verify.py --report verify_report.md
    python tools/verify.py --build-dir build/cpu-release --cuda-build-dir build/cuda-release

需要 CUDA 的运行标 requires: cuda，默认构建不支持 CUDA 时使用 --cuda-build-dir；
构建未启用 CUDA/MPI 或缺少 GPU/mpiexec 的用例以 GateSkip 记录，不计失败。
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from array import array as double_array
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "tools" / "verification" / "cases.yaml"
REFERENCE_DIR = ROOT / "tests" / "reference"
TWO_PI = 2.0 * math.pi


class GateError(RuntimeError):
    """算例无法产出可判定的结果（崩溃、超时、缺列）。"""


class GateSkip(RuntimeError):
    """当前环境缺少运行该门禁所需的组件（例如 MPI 启动器）。"""


# ── CSV / 序列工具 ──────────────────────────────────────────────────


def read_rows(path: Path) -> list[dict[str, str]]:
    """读取 CSV，忽略 `#` 注释行，保留表头。"""
    if not path.exists():
        raise GateError(f"缺少输出文件 {path}")
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [
        line
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    rows = list(csv.DictReader(lines))
    if not rows:
        raise GateError(f"{path} 只有表头，没有数据行（观测器间隔大于总步数？）")
    return rows


# 逐 rank 分片的名字是 `<stem>_r<rank>[_b<block>]<suffix>`：`_b<block>` 只在
# 一个 rank 持有多块时出现（例如时间平均字段）。只认 `_r<rank>` 而不认块号
# 会把带块号的分片当成非 rank 文件，静默丢掉这些行。
RANK_SHARD_RE = re.compile(r"^(?P<stem>.+)_r(?P<rank>\d+)(?:_b(?P<block>\d+))?$")


def shard_rank_and_block(path: Path) -> tuple[int, int] | None:
    """返回分片的 (rank, block)；没有块号时 block 记为 -1，不是分片则返回 None。"""
    match = RANK_SHARD_RE.match(path.stem)
    if match is None:
        return None
    block = match.group("block")
    return int(match.group("rank")), int(block) if block is not None else -1


def read_rank_rows(out_dir: Path, filename: str) -> list[dict[str, str]]:
    """读取探针输出；MPI 运行时每个 rank 各写一个分片，按 rank 号拼接。"""
    direct = out_dir / filename
    if direct.exists():
        return read_rows(direct)

    stem, suffix = os.path.splitext(filename)
    parts: list[tuple[int, int, Path]] = []
    for path in out_dir.glob(f"{stem}_r*{suffix}"):
        parsed = shard_rank_and_block(path)
        if parsed is not None:
            parts.append((parsed[0], parsed[1], path))
    if not parts:
        raise GateError(f"缺少输出文件 {filename}（或它的逐 rank 分片）")

    rows: list[dict[str, str]] = []
    # 同一 rank 的多个块按块号排序，拼接结果与分解布局一致。
    for _, _, path in sorted(parts):
        rows.extend(read_rows(path))
    return rows


def column(rows: list[dict[str, str]], name: str) -> list[float]:
    try:
        return [float(row[name]) for row in rows]
    except KeyError:
        raise GateError(f"缺少列 {name}，实际列为 {list(rows[0])}") from None


def tail(rows: list[dict[str, str]], fraction: float = 0.25) -> list[dict[str, str]]:
    """取序列尾部用于稳态统计，避开启动瞬态。"""
    n = max(1, int(round(len(rows) * fraction)))
    return rows[-n:]


def last_step_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """取最后一个输出步的全部行（LineProbe 一次写多行）。"""
    step = rows[-1]["Step"]
    return [row for row in rows if row["Step"] == step]


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def l2(values: list[float]) -> float:
    return math.sqrt(sum(v * v for v in values))


def linear_fit(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """最小二乘直线，返回 (斜率, 截距)。"""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0.0:
        raise GateError("拟合区间内自变量全相同")
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return slope, my - slope * mx


def linear_slope(xs: list[float], ys: list[float]) -> float:
    """最小二乘斜率，用于 ln(E) 的指数衰减拟合。"""
    return linear_fit(xs, ys)[0]


def interpolate(points: list[tuple[float, float]], x: float) -> float:
    """线性插值；超出端点时钳制到端点值。"""
    if x <= points[0][0]:
        return points[0][1]
    if x >= points[-1][0]:
        return points[-1][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            if x1 == x0:
                return y0
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[-1][1]


def load_reference(name: str) -> dict[str, list[tuple[float, float]]]:
    """读取 tests/reference/<name>.csv，返回 列名 → [(横坐标, 纵坐标)]。"""
    rows = read_rows(REFERENCE_DIR / f"{name}.csv")
    keys = list(rows[0])
    return {key: [(float(row[keys[0]]), float(row[key])) for row in rows]
            for key in keys[1:]}


def load_curve(name: str) -> list[tuple[float, float]]:
    """参考表只有一列数据时，直接取这一列折线。"""
    values = load_reference(name)
    return next(iter(values.values()))


# ── 配置与格点单位 ──────────────────────────────────────────────────


def deep_merge(base: dict, dotted: dict) -> dict:
    """把 "Execution.MaxSteps" 形式的覆盖表合并成嵌套字典。"""
    merged = {key: value for key, value in base.items()}
    for key, value in dotted.items():
        node = merged
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return merged


def format_override(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


@dataclass
class Lattice:
    """物理参数到格子单位的换算，与 core/unit_system.hpp 保持一致。"""

    resolution: int
    nx: int
    ny: int
    nz: int
    nu: float
    l0: float

    @property
    def kx(self) -> float:
        return TWO_PI / self.nx

    @property
    def ky(self) -> float:
        return TWO_PI / self.ny

    @property
    def kz(self) -> float:
        return TWO_PI / self.nz

    @property
    def wave_number_sq(self) -> float:
        """TGV 的 k²：第三方向没有厚度时只累加面内的两个方向。"""
        return self.kx**2 + self.ky**2 + (self.kz**2 if self.nz > 1 else 0.0)


def lattice_of(cfg: dict) -> Lattice:
    domain = cfg.get("Domain", {})
    physics = cfg.get("Physics", {})
    resolution = int(domain["Resolution"])
    size = domain.get("Size")
    if size:
        dx = float(physics["L0"]) / resolution
        nx_lat = int(round(float(size[0]) / dx))
        ny_lat = int(round(float(size[1]) / dx))
        nz_lat = int(round(float(size[2]) / dx)) if len(size) > 2 and float(size[2]) > 0.0 else 1
    else:
        nx_lat = resolution
        ny_lat = resolution
        nz_lat = 1
    l0 = float(physics["L0"])
    nu = float(physics.get("LatticeVelocity", 0.05)) * resolution / float(physics["Re"])
    return Lattice(resolution=resolution, nx=nx_lat, ny=ny_lat, nz=nz_lat, nu=nu, l0=l0)


# ── 运行 ────────────────────────────────────────────────────────────


@dataclass
class RunResult:
    name: str
    out_dir: Path
    seconds: float
    cfg: dict
    returncode: int = 0
    output: str = ""


def find_executable(build_dir: Path) -> Path:
    exe_name = "opencal_examples.exe" if os.name == "nt" else "opencal_examples"
    candidates = [build_dir / "bin" / exe_name, build_dir / exe_name]
    for path in candidates:
        if path.exists():
            return path
    found = list(build_dir.rglob(exe_name))
    if not found:
        raise GateError(f"在 {build_dir} 下找不到 {exe_name}")
    return found[0]


def find_executable_optional(build_dir: Path) -> Path | None:
    """构建目录不存在或还没产出示例程序时返回 None，由调用方决定跳过还是报错。"""
    if not build_dir.exists():
        return None
    try:
        return find_executable(build_dir)
    except GateError:
        return None


def build_capabilities(build_dir: Path) -> dict[str, bool | None]:
    """从 CMakeCache.txt 读构建是否启用 CUDA/MPI；没有缓存时返回未知。

    依赖 GPU 或 MPI 的门禁必须先确认当前构建具备对应后端：构建被
    CUDA/MPI OFF 配置时，运行期失败（找不到设备、rank 数退化为 1）属于
    环境限制，应显式跳过而不是让整份门禁变红。
    """
    caps: dict[str, bool | None] = {"cuda": None, "mpi": None}
    cache = build_dir / "CMakeCache.txt"
    if not cache.exists():
        return caps
    text = cache.read_text(encoding="utf-8", errors="replace")
    for key, name in (("cuda", "OPENCAL_ENABLE_CUDA"), ("mpi", "OPENCAL_ENABLE_MPI")):
        match = re.search(rf"^{name}:BOOL=(ON|OFF)\s*$", text, re.M)
        if match is not None:
            caps[key] = match.group(1) == "ON"
    return caps


def gpu_device_available() -> bool | None:
    """探测 NVIDIA GPU 是否存在；缺少 nvidia-smi 时返回 None。"""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return None
    try:
        proc = subprocess.run(
            [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return False
    return bool(proc.stdout.strip())


class BuildEnvironment:
    """为每条运行解析应使用的可执行文件与后端能力。

    默认构建由 --build-dir 指定；声明 requires: cuda 的运行优先使用默认
    构建（若它启用了 CUDA），否则使用 --cuda-build-dir。构建不支持 CUDA、
    没有 GPU 设备或构建未启用 MPI 时抛 GateSkip，把原因写进跳过列表。
    """

    def __init__(self, default_build_dir: Path, default_exe: Path,
                 cuda_build_dir: Path):
        self.default_build_dir = default_build_dir
        self.default_exe = default_exe
        self.cuda_build_dir = cuda_build_dir
        self._caps: dict[str, dict[str, bool | None]] = {}
        self._gpu_probed = False
        self._gpu: bool | None = None

    def caps_of(self, build_dir: Path) -> dict[str, bool | None]:
        key = str(build_dir.resolve())
        if key not in self._caps:
            self._caps[key] = build_capabilities(build_dir)
        return self._caps[key]

    def gpu_available(self) -> bool | None:
        if not self._gpu_probed:
            self._gpu = gpu_device_available()
            self._gpu_probed = True
        return self._gpu

    def resolve(self, spec: dict) -> tuple[Path, dict[str, bool | None]]:
        label = spec["name"]
        requires = spec.get("requires")
        if requires not in (None, "cuda"):
            raise GateError(f"{label} 声明了未知的构建需求 requires={requires!r}")
        explicit = spec.get("build")
        if explicit is not None:
            build_dir = ROOT / str(explicit)
            exe = find_executable_optional(build_dir)
            if exe is None:
                raise GateSkip(
                    f"{label} 指定的构建 {explicit} 下没有 opencal_examples 可执行文件")
            caps = self.caps_of(build_dir)
        elif requires == "cuda":
            default_caps = self.caps_of(self.default_build_dir)
            if default_caps.get("cuda") is True:
                build_dir = self.default_build_dir
                exe = self.default_exe
                caps = default_caps
            else:
                build_dir = self.cuda_build_dir
                exe = find_executable_optional(build_dir)
                caps = (self.caps_of(build_dir) if build_dir.exists()
                        else {"cuda": None, "mpi": None})
                if exe is None:
                    raise GateSkip(
                        f"{label} 需要 CUDA 构建，但默认构建不支持 CUDA，且 "
                        f"{self.cuda_build_dir} 下没有 opencal_examples 可执行文件")
                if caps.get("cuda") is not True:
                    raise GateSkip(
                        f"{label} 需要 CUDA 构建，但 {self.cuda_build_dir} 未启用 "
                        "CUDA 或缺少 CMakeCache.txt 无法确认")
        else:
            build_dir = self.default_build_dir
            exe = self.default_exe
            caps = self.caps_of(build_dir)

        if requires == "cuda":
            if caps.get("cuda") is not True:
                raise GateSkip(
                    f"{label} 需要 CUDA 后端，但 {build_dir} 未启用 CUDA 或无法确认")
            device = self.gpu_available()
            if device is not True:
                reason = ("无法探测 GPU 设备（缺少 nvidia-smi）"
                          if device is None else "没有可用的 NVIDIA GPU")
                raise GateSkip(f"{label} 需要 CUDA 后端，但{reason}")

        ranks = int(spec.get("ranks", 1))
        if ranks > 1:
            if caps.get("mpi") is False:
                raise GateSkip(
                    f"{label} 需要 {ranks} 个 rank，但 {build_dir} 未启用 MPI"
                    "（OPENCAL_ENABLE_MPI=OFF）")
            mpi_prefix(ranks)
        return exe, caps


def mpi_prefix(ranks: int) -> list[str]:
    """返回 MPI 启动前缀；ranks <= 1 时直接运行算例，不经过启动器。"""
    if ranks <= 1:
        return []
    launcher = shutil.which("mpiexec") or shutil.which("mpirun")
    if launcher is None:
        raise GateSkip(
            f"该门禁需要 {ranks} 个 rank，但找不到 mpiexec/mpirun；"
            "跳过，未计 PASS/FAIL")
    return [launcher, "-n", str(ranks)]


def run_simulation(
    exe: Path, cfg_path: Path, out_dir: Path, overrides: dict, timeout: float,
    fresh: bool = True, ranks: int = 1, omp_threads: int | None = None,
    allow_failure: bool = False,
) -> RunResult:
    """`fresh=False` keeps the directory, which is how a resumed phase finds
    the snapshot written by the phase before it."""
    if fresh and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    command = mpi_prefix(ranks) + [
        str(exe), "--config", str(cfg_path), "--output-dir", str(out_dir)
    ]
    for key, value in overrides.items():
        command += ["--set", f"{key}={format_override(value)}"]

    env = os.environ.copy()
    if omp_threads is not None:
        env["OMP_NUM_THREADS"] = str(omp_threads)
    elif ranks > 1:
        # 多 rank 各自按核数展开 OpenMP 会占满机器，自旋等待让 halo 交换无法
        # 推进；分解一致性判据与线程数无关，这里每个 rank 只保留一个线程。
        env.setdefault("OMP_NUM_THREADS", "1")

    started = time.time()
    try:
        proc = subprocess.run(
            command,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        raise GateError(f"{cfg_path.name} 超过 {timeout:.0f}s 未结束") from None
    elapsed = time.time() - started

    output = proc.stdout + proc.stderr
    if proc.returncode != 0 and not allow_failure:
        tail_log = "\n".join(output.splitlines()[-12:])
        raise GateError(f"{cfg_path.name} 退出码 {proc.returncode}\n{tail_log}")

    return RunResult(name=out_dir.name, out_dir=out_dir, seconds=elapsed,
                     cfg=deep_merge(yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {},
                                    overrides),
                     returncode=proc.returncode, output=output)


# ── 指标 ────────────────────────────────────────────────────────────
#
# 每个指标接收 Ctx，返回 {字段: 数值}；cases.yaml 的 checks 只引用字段，
# 因此物理公式只存在这一处。


@dataclass
class Ctx:
    case: dict
    runs: list[RunResult]

    def cfg(self, index: int = 0) -> dict:
        return self.runs[index].cfg

    def out(self, index: int = 0) -> Path:
        return self.runs[index].out_dir


def tgv_decay(ctx: Ctx) -> dict[str, float]:
    """E(t) = E0·exp(-2ν(kx²+ky²)t)：用 ln(E) 的斜率反查有效衰减率。"""
    lattice = lattice_of(ctx.cfg())
    rows = read_rows(ctx.out() / "kinetic_energy.csv")
    steps = column(rows, "Step")
    energy = column(rows, "KineticEnergy")

    # 跳过前 10% 的声学调整期，只拟合指数段
    begin = max(1, int(len(rows) * 0.1))
    log_e = [math.log(value) for value in energy[begin:]]
    if any(v <= 0.0 for v in energy):
        raise GateError("动能在拟合区间内出现非正值")
    fitted = -linear_slope(steps[begin:], log_e)

    analytic = 2.0 * lattice.nu * lattice.wave_number_sq
    return {
        "decay_rate": fitted,
        "analytic_rate": analytic,
        "rate_rel_err": abs(fitted - analytic) / analytic,
        "energy_final_ratio": energy[-1] / energy[0],
    }


def tgv_stability(ctx: Ctx) -> dict[str, float]:
    """长时运行后仍有限、不减反增的最大相对跳变、残余动能。"""
    rows = read_rows(ctx.out() / "kinetic_energy.csv")
    energy = column(rows, "KineticEnergy")
    if not all(math.isfinite(v) for v in energy):
        raise GateError("动能出现 NaN/Inf")

    begin = int(len(energy) * 0.1)
    worst_increase = 0.0
    for previous, current in zip(energy[begin:], energy[begin + 1:]):
        if previous > 0.0:
            worst_increase = max(worst_increase, (current - previous) / previous)
    return {
        "energy_min": min(energy),
        "energy_final_ratio": energy[-1] / energy[0],
        "max_relative_increase": worst_increase,
    }


def poiseuille_profile(ctx: Ctx) -> dict[str, float]:
    """体积力驱动的槽道：u(y) = F/(2ν)·(y-1/2)·(H-(y-1/2))。"""
    cfg = ctx.cfg()
    lattice = lattice_of(cfg)
    force = float(cfg["Physics"]["BodyForce"][0])

    rows = last_step_rows(read_rows(ctx.out() / "profile_u.csv"))
    ys = [float(row["Y"]) for row in rows]
    ux = column(rows, "ux")

    # 上下壁面在半格处，流体节点 1..ny-2
    height = lattice.ny - 1.0
    analytic = [force / (2.0 * lattice.nu) * (y - 0.5) * (height - (y - 0.5)) for y in ys]

    residual = [a - b for a, b in zip(ux, analytic)]
    peak = max(analytic)
    return {
        "profile_l2_rel_err": l2(residual) / l2(analytic),
        "peak_rel_err": abs(max(ux) - peak) / peak,
        "peak_u": max(ux),
        "analytic_peak_u": peak,
    }


def couette_profile(ctx: Ctx) -> dict[str, float]:
    """上壁拖动的稳态剖面：必须是直线，斜率由壁面速度差与间距给出。

    半格反弹把壁面放在首末流体节点之外半格处，所以壁面间距等于首末节点的
    索引差加一；Re 不影响稳态解，这条判据与粘度无关。
    """
    u_wall = lid_velocity(ctx.cfg())
    rows = last_step_rows(read_rows(ctx.out() / "profile_u.csv"))
    ys = [float(row["Y"]) for row in rows]
    ux = column(rows, "ux")

    slope, intercept = linear_fit(ys, ux)
    height = ys[-1] - ys[0] + 1.0
    residual = max(abs(u - (slope * y + intercept)) for y, u in zip(ys, ux))
    return {
        "linearity_rel_err": residual / u_wall,
        "slope_rel_err": abs(slope * height - u_wall) / u_wall,
        "u_bottom": ux[0],
        "u_top": ux[-1],
    }


def step_profiles(
    out_dir: Path, filename: str,
) -> dict[int, dict[int, dict[str, float]]]:
    """按步分组读取 x 方向探针；MPI 分片先按 rank 拼接再分组。"""
    grouped: dict[int, dict[int, dict[str, float]]] = {}
    for row in read_rank_rows(out_dir, filename):
        step = int(float(row["Step"]))
        grouped.setdefault(step, {})[int(float(row["X"]))] = {
            "rho": float(row["rho"]),
            "ux": float(row["ux"]),
            "uy": float(row["uy"]),
        }
    if not grouped:
        raise GateError(f"{filename} 没有采样")
    for step, profile in grouped.items():
        if len(profile) < 2:
            raise GateError(f"{filename} 在步 {step} 的周期方向采样点不足")
    return grouped


def step_series(out_dir: Path, filename: str, name: str) -> dict[int, float]:
    """读取逐时间步的标量列，按步号成表。"""
    series = {
        int(float(row["Step"])): float(row[name])
        for row in read_rank_rows(out_dir, filename)
    }
    if not series:
        raise GateError(f"{filename} 没有采样")
    return series


def max_x_deviation(profile: dict[int, dict[str, float]], field: str) -> float:
    values = [sample[field] for sample in profile.values()]
    average = mean(values)
    return max(abs(value - average) for value in values)


def relative_difference(a: float, b: float) -> float:
    """以 1 为尺度下界，零真值处退化成绝对差。

    周期稳态的 uy 真值为 0，除以 |a| 或 |b| 只会把舍入噪声放大成任意大的
    比值；取与 1 的较大者后，这类字段实际比较的是绝对差。
    """
    scale = max(abs(a), abs(b), 1.0)
    return abs(a - b) / scale


def strict_relative_difference(a: float, b: float) -> float:
    """以两者较大幅值为尺度，两边都为 0 时返回 0。

    残差和统计量本身就是小数，用 1 作下界会把相对差压成绝对差；只有两边
    都是 0 时相对尺度才不存在，此时两边确实相等，差值为 0。
    """
    scale = max(abs(a), abs(b))
    if scale == 0.0:
        return abs(a - b)
    return abs(a - b) / scale


@dataclass
class NumericTable:
    """按步号组织的数值表；columns 在文件首行是非数值表头时记录列名。"""

    columns: list[str] | None
    table: dict[int, list[float]]


def read_numeric_table(path: Path) -> NumericTable:
    """读取数值 CSV，按首列步号成表；首行非数值时当作表头。

    统计收敛的 convergence.csv 直接写数值行没有表头，而残差文件有表头，
    两种格式都由同一套数值比较消费。重复步号直接报错而不是覆盖：同一份
    表里同一步出现两行说明写入端有重复写或分片合并错误，静默覆盖会掩盖
    步数缺失与数值冲突。
    """
    if not path.exists():
        raise GateError(f"缺少输出文件 {path}")
    columns: list[str] | None = None
    table: dict[int, list[float]] = {}
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        cells = [cell.strip() for cell in next(csv.reader([line]))]
        if not cells:
            continue
        try:
            values = [float(cell) for cell in cells]
        except ValueError:
            if table or columns is not None:
                raise GateError(f"{path} 含非数值数据行：{line}") from None
            columns = cells
            continue
        if len(values) < 2:
            raise GateError(f"{path} 的数据行列数不足：{line}")
        if not all(math.isfinite(value) for value in values):
            raise GateError(f"{path} 的数据行含 NaN/Inf：{line}")
        step = int(values[0])
        if step in table:
            raise GateError(f"{path} 在步 {step} 出现重复数据行")
        table[step] = values[1:]
    if not table:
        raise GateError(f"{path} 没有数据行")
    return NumericTable(columns=columns, table=table)


def rank_shards(out_dir: Path, filename: str) -> set[int]:
    """返回逐 rank 分片的 rank 号集合；没有分片时为空集。"""
    stem, suffix = os.path.splitext(filename)
    ranks: set[int] = set()
    for path in out_dir.glob(f"{stem}_r*{suffix}"):
        parsed = shard_rank_and_block(path)
        if parsed is not None:
            ranks.add(parsed[0])
    return ranks


def assert_wall_shards(out_dir: Path, filename: str, ranks: int,
                       label: str) -> None:
    """确认多 rank 运行确实按 rank 写了分片。

    MPI=OFF 时进程报告 1 个 rank，两个进程会写同一个无后缀文件；只检查
    “文件存在”会把这种假分解当成通过，因此这里要求 rank 集合完整。
    """
    expected = set(range(ranks))
    actual = rank_shards(out_dir, filename)
    if actual != expected:
        raise GateError(
            f"{label} 运行没有完整的 rank 分片 {filename}："
            f"期望 {sorted(expected)}，实际 {sorted(actual)}；"
            "可执行文件可能未启用 MPI（Blocks 在 MPI=OFF 时被忽略）")


# 日志行格式即契约：块数断言只认这一行的字段顺序与措辞，输出格式变更时
# 这里直接失败，而不是悄悄退回“没有布局行”的假通过。
MPI_LAYOUT_RE = re.compile(
    r"MPI:\s*rank\s+(\d+)\s*/\s*(\d+)\s+owns\s+(\d+)\s+block\(s\)"
    r"\s*\(global:\s*(\d+)\s*[×x]\s*(\d+)\s*[×x]\s*(\d+)\s*\)")


def parse_mpi_layout(
    text: str,
) -> tuple[int, dict[int, int], tuple[int, int, int] | None]:
    """从日志文本抽取 `MPI: rank r/s owns N block(s) (global: ...)` 行。"""
    ranks = 0
    owns: dict[int, int] = {}
    dims: tuple[int, int, int] | None = None
    for match in MPI_LAYOUT_RE.finditer(text):
        rank, size, count = (int(match.group(i)) for i in (1, 2, 3))
        ranks = max(ranks, size)
        owns[rank] = count
        if dims is None:
            dims = tuple(int(match.group(i)) for i in (4, 5, 6))
    return ranks, owns, dims


def read_mpi_layout(
    out_dir: Path,
) -> tuple[int, dict[int, int], tuple[int, int, int]]:
    """从运行日志读回全局网格与每个 rank 的块数。

    日志文件只保留 rank 0 的 INFO_ALL 行（logger 对文件端固定 rank 0），
    因此这里读到的是 rank 0 视角的块布局；各 rank 都有分片由
    assert_wall_shards 另行确认。
    """
    owns: dict[int, int] = {}
    dims: tuple[int, int, int] | None = None
    ranks = 0
    for log in sorted(out_dir.glob("*.log")):
        text = log.read_text(encoding="utf-8", errors="replace")
        ranks, owns, dims = parse_mpi_layout(text)
        if owns and dims is not None:
            break
    if not owns or dims is None:
        raise GateError(f"{out_dir} 的运行日志里没有 MPI 块布局行")
    return ranks, owns, dims


def assert_run_layout(result: RunResult, ranks: int, total_blocks: int,
                      label: str) -> tuple[int, int, int]:
    """从运行输出核对每个 rank 的块数确实等于配置声明的分解。

    多 rank 进程各自把布局行写到 stdout，所以运行输出里能看到全部 rank；
    日志文件只保留 rank 0 的行。这里要求 rank 集合覆盖 0..ranks-1 且每个
    rank 的块数等于全局块数/rank 数：`Blocks[i]` 覆盖没生效时，rank 0 的
    块数偶尔仍能凑巧对上，只有逐 rank 核对才能排除另一种分解布局。
    """
    if total_blocks > 1 and ranks < 2:
        raise GateError(
            f"{label} 配置了 {total_blocks} 块但只有 {ranks} 个 rank；"
            "分解只在 MPI 多 rank 下生效")
    reported, owns, dims = parse_mpi_layout(result.output)
    if not owns or dims is None:
        raise GateError(f"{label} 的运行输出里没有 MPI 块布局行")
    if reported != ranks:
        raise GateError(
            f"{label} 运行报告 {reported} 个 rank，期望 {ranks}；"
            "Blocks 覆盖只在 MPI 启用时生效")
    expected_ranks = set(range(ranks))
    if set(owns) != expected_ranks:
        raise GateError(
            f"{label} 的布局行只覆盖 rank {sorted(owns)}，"
            f"期望 {sorted(expected_ranks)}")
    if total_blocks % ranks != 0:
        raise GateError(
            f"{label} 的全局块数 {total_blocks} 不能被 {ranks} 个 rank 均分")
    expected = total_blocks // ranks
    wrong = {rank: count for rank, count in owns.items() if count != expected}
    if wrong:
        raise GateError(
            f"{label} 运行的每 rank 块数与配置不符：期望 {expected}，"
            f"实际 {wrong}；Domain.Decomposition.Blocks 覆盖可能未生效")
    return dims


def assert_block_layout(out_dir: Path, ranks: int, blocks_per_rank: int,
                        label: str) -> tuple[int, int, int]:
    """断言日志里的块数确实等于 --set 指定的分解。

    “两个 rank 都有分片”区分不了 split 与 split4：若 `Blocks[i]` 覆盖没
    生效，两条运行都会退回默认布局、给出完全相同的场，逐点一致性判据恒
    为 0 却什么也没验证。这里直接读日志的 `MPI: rank r/s owns N block(s)`，
    要求启动的 rank 数与每个 rank 的块数同时对上，块数一致性才有意义。
    """
    reported, owns, dims = read_mpi_layout(out_dir)
    if reported != ranks:
        raise GateError(
            f"{label} 运行报告 {reported} 个 rank，期望 {ranks}；"
            "Blocks 覆盖只在 MPI 启用时生效")
    if 0 not in owns:
        raise GateError(f"{label} 运行的日志缺少 rank 0 的块布局")
    wrong = {rank: count for rank, count in owns.items()
             if count != blocks_per_rank}
    if wrong:
        raise GateError(
            f"{label} 运行的每 rank 块数与配置不符：期望 {blocks_per_rank}，"
            f"日志为 {wrong}；Domain.Decomposition.Blocks 覆盖可能未生效")
    return dims


def couette_decomposition(ctx: Ctx) -> dict[str, float]:
    """单块、2 块与 4 块分解在 200~2000 步采样上的一致性。

    周期方向的稳态解与 x 无关：三种分解都必须在每个采样步、两条探针线上
    给出沿 x 不变的场；逐节点、逐时间步的流量与动能还要相对一致。分解只
    改变节点归属，所以三条路径应当给出逐位相同的离散结果。
    """
    labels = ("single", "split", "split4")
    expected_blocks = {"single": 1, "split": 2, "split4": 4}
    if len(ctx.runs) != len(labels):
        raise GateError("couette_decomposition 需要单块、2 块与 4 块三条运行")
    specs = {spec["name"]: int(spec.get("ranks", 1))
             for spec in ctx.case.get("runs", [])}

    first, last = 200, 2000
    values: dict[str, float] = {}
    layouts: dict[str, tuple[int, int, int]] = {}
    probes: list[tuple[dict[int, dict[int, dict[str, float]]],
                       dict[int, dict[int, dict[str, float]]],
                       list[int]]] = []
    for index, label in enumerate(labels):
        ranks = specs.get(label, 1)
        blocks = expected_blocks[label]
        if ranks < 1 or blocks % ranks:
            raise GateError(
                f"{label} 的块数 {blocks} 无法均分到 {ranks} 个 rank")
        if ranks > 1:
            layouts[label] = assert_block_layout(ctx.out(index), ranks,
                                                 blocks // ranks, label)
            assert_wall_shards(ctx.out(index), "x_profile_upper.csv", ranks, label)
            assert_wall_shards(ctx.out(index), "x_profile_lower.csv", ranks, label)
        upper = step_profiles(ctx.out(index), "x_profile_upper.csv")
        lower = step_profiles(ctx.out(index), "x_profile_lower.csv")
        sampled = [step for step in sorted(set(upper) & set(lower))
                   if first <= step <= last]
        if len(sampled) < 2:
            raise GateError(f"{label} 在 {first}~{last} 步的采样点不足")
        probes.append((upper, lower, sampled))
        for field in ("rho", "ux", "uy"):
            values[f"{label}_{field}_dev"] = max(
                max_x_deviation(profiles[step], field)
                for profiles in (upper, lower) for step in sampled
            )

    grids = {dims[0] for dims in layouts.values()}
    if len(layouts) < 2 or len(grids) != 1:
        raise GateError(f"分解运行的全局网格不一致：{sorted(grids)}")
    nx = grids.pop()
    # 周期方向的判据只有在探针铺满整行时才成立：缺采样点时，沿 x 不变
    # 可能只是“没采到变化的那一段”。
    expected_x = set(range(nx))
    for label, (upper, lower, _) in zip(labels, probes):
        for probe, profiles in (("upper", upper), ("lower", lower)):
            for step, profile in profiles.items():
                if set(profile) != expected_x:
                    missing = sorted(expected_x - set(profile))[:3]
                    extra = sorted(set(profile) - expected_x)[:3]
                    raise GateError(
                        f"{label} 的 {probe} 探针在步 {step} 未覆盖整个周期"
                        f"方向：期望 0..{nx - 1}，缺 {missing}，多 {extra}")

    for a, b, ia, ib in (
        ("single", "split", 0, 1),
        ("single", "split4", 0, 2),
        ("split", "split4", 1, 2),
    ):
        upper_a, lower_a, steps_a = probes[ia]
        upper_b, lower_b, steps_b = probes[ib]
        steps = sorted(set(steps_a) & set(steps_b))
        if len(steps) < 2:
            raise GateError(f"{a} 与 {b} 的采样步没有重叠")
        for field in ("rho", "ux", "uy"):
            diffs: list[float] = []
            rels: list[float] = []
            for step in steps:
                for profiles_a, profiles_b in (
                    (upper_a[step], upper_b[step]),
                    (lower_a[step], lower_b[step]),
                ):
                    common = sorted(set(profiles_a) & set(profiles_b))
                    if len(common) < 2:
                        raise GateError(f"{a} 与 {b} 的探针采样点没有重叠")
                    diffs.append(max(
                        abs(profiles_a[x][field] - profiles_b[x][field])
                        for x in common))
                    rels.append(max(
                        relative_difference(profiles_a[x][field],
                                            profiles_b[x][field])
                        for x in common))
            values[f"{a}_{b}_{field}_diff"] = max(diffs)
            values[f"{a}_{b}_{field}_rel"] = max(rels)

    series: dict[str, tuple[dict[int, float], dict[int, float]]] = {}
    for index, label in enumerate(labels):
        mass = step_series(ctx.out(index), "mass_flow.csv", "mass_flow")
        energy = step_series(ctx.out(index), "ke.csv", "KineticEnergy")
        series[label] = (
            {s: v for s, v in mass.items() if first <= s <= last},
            {s: v for s, v in energy.items() if first <= s <= last},
        )
    for a, b, *_ in (
        ("single", "split"),
        ("single", "split4"),
        ("split", "split4"),
    ):
        mass_a, energy_a = series[a]
        mass_b, energy_b = series[b]
        for name, sa, sb in (("mass_flow", mass_a, mass_b),
                             ("ke", energy_a, energy_b)):
            common = sorted(set(sa) & set(sb))
            if len(common) < 2:
                raise GateError(f"{a} 与 {b} 的 {name} 采样步没有重叠")
            values[f"{a}_{b}_{name}_rel"] = max(
                relative_difference(sa[step], sb[step]) for step in common)
    return values


def couette_decomposition_convergence(ctx: Ctx) -> dict[str, float]:
    """单块、2 块与 4 块分解在残差与统计收敛序列上的一致性。

    收敛量是全局归约后的标量，分解只改变节点归属，三条路径在同一步必须给
    出相同的数值；残差与统计模式分别落盘 residual.csv 与 convergence.csv，
    两个文件都按步号对齐比较全部数值列。
    """
    labels = ("single", "split", "split4")
    expected_blocks = {"single": 1, "split": 2, "split4": 4}
    specs = {spec["name"]: spec for spec in ctx.case.get("runs", [])}
    order = {spec["name"]: index
             for index, spec in enumerate(ctx.case.get("runs", []))}

    values: dict[str, float] = {}
    for suffix, filename in (("residual", "residual.csv"),
                             ("convergence", "convergence.csv")):
        tables: dict[str, dict[int, list[float]]] = {}
        for label in labels:
            run_name = f"{label}_{suffix}"
            spec = specs.get(run_name)
            if spec is None:
                raise GateError(
                    f"couette_decomposition_convergence 缺少运行 {run_name}")
            ranks = int(spec.get("ranks", 1))
            blocks = expected_blocks[label]
            if ranks < 1 or blocks % ranks:
                raise GateError(
                    f"{run_name} 的块数 {blocks} 无法均分到 {ranks} 个 rank")
            index = order[run_name]
            if ranks > 1:
                assert_block_layout(ctx.out(index), ranks, blocks // ranks,
                                    run_name)
            tables[label] = read_numeric_table(ctx.out(index) / filename).table

        for a, b in (("single", "split"), ("single", "split4"),
                     ("split", "split4")):
            table_a, table_b = tables[a], tables[b]
            common = sorted(set(table_a) & set(table_b))
            if len(common) < 2:
                raise GateError(
                    f"{a} 与 {b} 的 {filename} 重叠步不足两行")
            max_abs = 0.0
            max_rel = 0.0
            for step in common:
                row_a, row_b = table_a[step], table_b[step]
                if len(row_a) != len(row_b):
                    raise GateError(
                        f"{filename} 在步 {step} 的列数不一致："
                        f"{len(row_a)} 与 {len(row_b)}")
                for value_a, value_b in zip(row_a, row_b):
                    max_abs = max(max_abs, abs(value_a - value_b))
                    max_rel = max(
                        max_rel, strict_relative_difference(value_a, value_b))
            values[f"{a}_{b}_{suffix}_rel"] = max_rel
            values[f"{a}_{b}_{suffix}_abs"] = max_abs
            values[f"{a}_{b}_{suffix}_samples"] = float(len(common))
    return values


def flux_balance(ctx: Ctx) -> dict[str, float]:
    """周期槽道不同 x 截面的流量应一致（不压缩约束）。"""
    first = mean(column(tail(read_rows(ctx.out() / "flux_a.csv")), "mass_flow"))
    second = mean(column(tail(read_rows(ctx.out() / "flux_b.csv")), "mass_flow"))
    scale = max(abs(first), abs(second))
    if scale == 0.0:
        raise GateError("两侧通量都为 0，算例没有发展起来")
    return {"flux_rel_diff": abs(first - second) / scale,
            "flux_a": first, "flux_b": second}


def mass_balance(ctx: Ctx) -> dict[str, float]:
    """进出口质量通量守恒（含出入口边界的闭合误差）。"""
    inlet = mean(column(tail(read_rows(ctx.out() / "mass_inlet.csv")), "MassFlowRate"))
    outlet = mean(column(tail(read_rows(ctx.out() / "mass_outlet.csv")), "MassFlowRate"))
    scale = max(abs(inlet), abs(outlet))
    if scale == 0.0:
        raise GateError("进出口通量都为 0，算例没有发展起来")
    return {"mass_rel_diff": abs(inlet - outlet) / scale,
            "mass_inlet": inlet, "mass_outlet": outlet}


def lid_velocity(cfg: dict) -> float:
    for zone in cfg.get("Zones", []):
        if zone.get("boundary") == "MovingWall":
            return float(zone["velocity"][0])
    raise GateError("配置里找不到 MovingWall 顶盖")


def ghia_deviation(cfg: dict, out_dir: Path) -> dict[str, float]:
    """一套网格的中线剖面与 Re=100 方腔基准表的偏差。"""
    resolution = int(cfg["Domain"]["Resolution"])
    lid = lid_velocity(cfg)

    reference_u = load_curve("ghia_1982_cavity_re100_u")
    reference_v = load_curve("ghia_1982_cavity_re100_v")

    rows_u = last_step_rows(read_rows(out_dir / "centerline_u.csv"))
    computed_u = [(float(row["Y"]) / resolution, float(row["ux"]) / lid)
                  for row in rows_u]

    rows_v = last_step_rows(read_rows(out_dir / "centerline_v.csv"))
    computed_v = [(float(row["X"]) / resolution, float(row["uy"]) / lid)
                  for row in rows_v]

    error_u = [abs(value - interpolate(reference_u, y)) for y, value in computed_u]
    error_v = [abs(value - interpolate(reference_v, x)) for x, value in computed_v]

    return {
        "u_max_abs_err": max(error_u),
        "u_rms_abs_err": l2(error_u) / math.sqrt(len(error_u)),
        "v_max_abs_err": max(error_v),
        "v_rms_abs_err": l2(error_v) / math.sqrt(len(error_v)),
    }


def cavity_refinement(ctx: Ctx) -> dict[str, float]:
    """最粗与最细两套网格的基准偏差，以及加密带来的下降阶。

    方腔顶盖角点使解带奇性，收敛阶低于 2；这里只要求误差确实随加密下降。
    """
    deviations = [ghia_deviation(ctx.cfg(i), ctx.out(i)) for i in range(len(ctx.runs))]
    coarse, fine = deviations[0], deviations[-1]
    return {
        **fine,
        "coarse_u_max_abs_err": coarse["u_max_abs_err"],
        "coarse_v_max_abs_err": coarse["v_max_abs_err"],
        "order_u": math.log2(coarse["u_max_abs_err"] / fine["u_max_abs_err"]),
        "order_v": math.log2(coarse["v_max_abs_err"] / fine["v_max_abs_err"]),
    }


def force_statistics(ctx: Ctx, filename: str) -> dict[str, float]:
    """取尾部样本的 Cd 均值与 Cl 振幅。"""
    rows = tail(read_rows(ctx.out() / filename), 0.25)
    cd = column(rows, "Cd")
    cl = column(rows, "Cl")
    return {"cd_mean": mean(cd), "cl_amplitude": max(cl) - min(cl),
            "cl_mean": mean(cl)}


def sphere_force(ctx: Ctx) -> dict[str, float]:
    stats = force_statistics(ctx, "forces.csv")
    reference = float(load_reference("sphere_drag")["Cd"][0][1])
    stats["cd_rel_err"] = abs(stats["cd_mean"] - reference) / reference
    stats["cd_reference"] = reference
    return stats


def st_cylinder(ctx: Ctx) -> dict[str, float]:
    """2D 绕圆柱槽道流（Re=20）：Cd / Cl / Δp 对基准值的偏差。

    Δp 由两个 PointProbe 的格子密度换算回 SI：p = (ρ - 1)·cs²·dx²/dt²，
    dt 沿用 core/unit_system 的约定 dt = dx·u_lb/U0。
    """
    cfg = ctx.cfg()
    lattice = lattice_of(cfg)
    stats = force_statistics(ctx, "force_coeffs.csv")

    table = load_reference("st_cylinder_2d")
    reynolds = float(cfg["Physics"]["Re"])
    cd_reference = interpolate(table["Cd"], reynolds)
    cl_reference = interpolate(table["Cl"], reynolds)
    dp_reference = interpolate(table["dp"], reynolds)

    front = mean(column(tail(read_rows(ctx.out() / "pressure_front.csv")), "Density"))
    rear = mean(column(tail(read_rows(ctx.out() / "pressure_rear.csv")), "Density"))
    dx = lattice.l0 / lattice.resolution
    u_lb = float(cfg["Physics"].get("LatticeVelocity", 0.05))
    u0 = float(cfg["Physics"]["ReferenceVelocity"])
    dt = dx * u_lb / u0
    dp = (front - rear) * (1.0 / 3.0) * dx * dx / (dt * dt)

    return {
        **stats,
        "dp": dp,
        "cd_rel_err": abs(stats["cd_mean"] - cd_reference) / cd_reference,
        "cl_abs_err": abs(stats["cl_mean"] - cl_reference),
        "dp_rel_err": abs(dp - dp_reference) / dp_reference,
        "cd_reference": cd_reference,
        "cl_reference": cl_reference,
        "dp_reference": dp_reference,
    }


def refinement_order(ctx: Ctx, reference: str, filename: str) -> dict[str, float]:
    """两套网格上 Cd 误差的收敛阶。

    e ∝ h^p，分辨率翻倍等于 h 减半，所以 p = ln(e_粗/e_细)/ln2。
    同时给出两套网格的绝对误差：两个都很差的误差也可能「有阶」，所以
    门禁判绝对误差，order 只作为参考输出。
    """
    table = load_reference(reference)
    reynolds = float(ctx.cfg(0)["Physics"]["Re"])
    cd_reference = interpolate(table["Cd"], reynolds)

    errors = []
    for index in range(len(ctx.runs)):
        rows = tail(read_rows(ctx.out(index) / filename))
        errors.append(abs(mean(column(rows, "Cd")) - cd_reference) / cd_reference)

    if len(errors) < 2:
        raise GateError("收敛阶需要两套网格")
    coarse, fine = errors[0], errors[-1]
    if coarse <= 0.0 or fine <= 0.0:
        raise GateError("误差为 0，无法估计收敛阶")
    return {
        "cd_coarse_rel_err": coarse,
        "cd_fine_rel_err": fine,
        "order": math.log(coarse / fine) / math.log(2.0),
        "cd_reference": cd_reference,
    }


def st_refinement(ctx: Ctx) -> dict[str, float]:
    return refinement_order(ctx, "st_cylinder_2d", "force_coeffs.csv")


def sphere_refinement(ctx: Ctx) -> dict[str, float]:
    return refinement_order(ctx, "sphere_drag", "forces.csv")


def st_shedding(ctx: Ctx) -> dict[str, float]:
    """2D 绕圆柱槽道流（Re=100）：由升力序列估计 St。"""
    st = mean(column(tail(read_rows(ctx.out() / "strouhal.csv")), "StrouhalNumber"))
    reference = 0.30  # Re=100 脱落算例的基准 St
    stats = force_statistics(ctx, "force_coeffs.csv")
    return {**stats, "st": st, "st_reference": reference,
            "st_rel_err": abs(st - reference) / reference}


def restart_consistency(ctx: Ctx) -> dict[str, float]:
    """续算门禁：从快照恢复后的序列必须与不中断运行的同一段逐步一致。

    不比较第 0 步之前的输出（续算进程从快照步重新开始写自己的 CSV），
    只比较重叠步的标量序列，并检查续算确实从快照步起步、最终步数与原运行
    一致。动能只反映宏观量；Enstrophy 依赖速度梯度，用来确认分布函数本身
    也被完整恢复。
    """
    series = {
        "energy": ("kinetic_energy.csv", "KineticEnergy"),
        "enstrophy": ("enstrophy.csv", "Enstrophy"),
    }

    energy_reference = {
        int(float(row["Step"])): float(row["KineticEnergy"])
        for row in read_rows(ctx.out(0) / "kinetic_energy.csv")
    }
    energy_resumed = {
        int(float(row["Step"])): float(row["KineticEnergy"])
        for row in read_rows(ctx.out(1) / "kinetic_energy.csv")
    }
    if not energy_resumed:
        raise GateError("续算没有产出动能序列")
    first = min(energy_resumed)
    if first == 0:
        raise GateError("续算从第 0 步开始，说明没有读到快照")

    values: dict[str, float] = {}
    for name, (filename, column_name) in series.items():
        reference_path = ctx.out(0) / filename
        resumed_path = ctx.out(1) / filename
        if not reference_path.exists() or not resumed_path.exists():
            continue
        reference = {int(float(row["Step"])): float(row[column_name])
                     for row in read_rows(reference_path)}
        resumed = {int(float(row["Step"])): float(row[column_name])
                   for row in read_rows(resumed_path)}
        common = sorted(set(reference) & set(resumed))
        if len(common) < 2:
            raise GateError(f"参考运行与续算在 {filename} 上的重叠步不足两行")
        scale = max(abs(reference[step]) for step in common)
        if scale == 0.0:
            raise GateError(f"{filename} 在重叠区间内全为 0")
        values[f"{name}_rel_diff"] = max(
            abs(resumed[step] - reference[step]) for step in common) / scale

    return {
        "restart_step": float(first),
        "overlap_samples": float(len(set(energy_reference) & set(energy_resumed))),
        "max_series_rel_diff": max(values.values()),
        "final_step_gap": float(abs(max(energy_resumed) - max(energy_reference))),
        **values,
    }


FIELD_SNAPSHOT_RE = re.compile(r"^field_step_(\d+)$")
FIELD_SHARD_RE = re.compile(r"^field_step_(\d+)(?:_r\d+(?:_b\d+)?)?$")
SNAPSHOT_EXTENTS = (".vti", ".pvti")


def effective_blocks(cfg: dict) -> tuple[int, int, int]:
    """从合并后的配置还原该运行实际生效的全局块数。

    `Blocks` 可以来自基础配置的列表，也可以被 `Domain.Decomposition.Blocks[i]`
    形式的覆盖项逐轴改写；`deep_merge` 不会把带下标的覆盖键并入列表，所以
    两条路径都要读，逐轴覆盖优先。
    """
    blocks = [1, 1, 1]
    node = ((cfg.get("Domain") or {}).get("Decomposition") or {})
    raw = node.get("Blocks")
    if isinstance(raw, (list, tuple)):
        for axis in range(min(3, len(raw))):
            blocks[axis] = int(raw[axis])
    elif isinstance(raw, int):
        blocks[0] = int(raw)
    for axis in range(3):
        key = f"Blocks[{axis}]"
        if key in node:
            blocks[axis] = int(node[key])
    return blocks[0], blocks[1], blocks[2]


def total_blocks_of(blocks: tuple[int, int, int]) -> int:
    return blocks[0] * blocks[1] * blocks[2]


def read_rank_rows_lenient(out_dir: Path, filename: str) -> list[dict[str, str]]:
    """读取探针输出；某些 rank 的分片只有表头（全局单点探针只落在持有该
    点的 rank 上），跳过空分片而不把整次运行判定为缺列。"""
    direct = out_dir / filename
    if direct.exists():
        return read_rows(direct)

    stem, suffix = os.path.splitext(filename)
    parts: list[tuple[int, int, Path]] = []
    for path in out_dir.glob(f"{stem}_r*{suffix}"):
        parsed = shard_rank_and_block(path)
        if parsed is not None:
            parts.append((parsed[0], parsed[1], path))
    rows: list[dict[str, str]] = []
    for _, _, path in sorted(parts):
        lines = [
            line for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if len(lines) < 2:
            continue
        rows.extend(read_rows(path))
    if not rows:
        raise GateError(f"缺少输出文件 {filename}（或它的逐 rank 分片都没有数据行）")
    return rows


def read_step_series_lenient(
    out_dir: Path, filename: str, column_name: str,
) -> dict[int, float]:
    rows = read_rank_rows_lenient(out_dir, filename)
    series: dict[int, float] = {}
    for row in rows:
        step = int(float(row["Step"]))
        value = float(row[column_name])
        if not math.isfinite(value):
            raise GateError(f"{out_dir.name}/{filename} 在步 {step} 出现 NaN/Inf")
        if step in series and series[step] != value:
            raise GateError(
                f"{out_dir.name}/{filename} 在步 {step} 有多个不同的值："
                f"{series[step]} 与 {value}")
        series[step] = value
    if not series:
        raise GateError(f"{out_dir.name}/{filename} 没有数据行")
    return series


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _xml_attr(tag: str, name: str) -> str | None:
    match = re.search(rf'\b{name}="([^"]*)"', tag)
    return match.group(1) if match is not None else None


def _parse_extent(text: str, context: str) -> tuple[int, int, int, int, int, int]:
    values = [int(v) for v in text.split()]
    if len(values) != 6:
        raise GateError(f"{context} 的 Extent 不是 6 个整数：{text!r}")
    return tuple(values)


def _read_vti_piece(path: Path) -> tuple[
    tuple[int, int, int, int, int, int], dict[str, tuple[int, tuple[float, ...]]]
]:
    """读取一个 VTI piece 的 PointData 二进制数组，保留数组名与分量数。"""
    text = path.read_text(encoding="utf-8", errors="replace")
    piece_match = re.search(r"<Piece\b([^>]*)>", text, re.S)
    if piece_match is None:
        raise GateError(f"{path.name} 里没有 <Piece> 元素")
    own_extent = _parse_extent(
        _xml_attr(piece_match.group(1), "Extent") or "", path.name)
    point_start = text.find("<PointData")
    point_end = text.find("</PointData>")
    if point_start < 0 or point_end < 0:
        raise GateError(f"{path.name} 的 VTI 缺少 PointData")
    body = text[point_start:point_end]
    arrays: dict[str, tuple[int, tuple[float, ...]]] = {}
    for match in re.finditer(r"<DataArray\b([^>]*)>(.*?)</DataArray>", body, re.S):
        attrs = match.group(1)
        name = _xml_attr(attrs, "Name")
        type_name = _xml_attr(attrs, "type")
        if name is None or type_name != "Float64":
            continue
        if _xml_attr(attrs, "format") != "binary":
            raise GateError(f"{path.name} 的数组 {name} 不是 binary 格式")
        comps = int(_xml_attr(attrs, "NumberOfComponents") or "1")
        encoded = re.sub(r"\s+", "", match.group(2))
        try:
            raw = base64.b64decode(encoded, validate=True)
        except Exception as error:
            raise GateError(f"{path.name} 的数组 {name} 不是合法 base64：{error}") from None
        if len(raw) < 4:
            raise GateError(f"{path.name} 的数组 {name} 缺少长度前缀")
        nbytes = struct.unpack(">I", raw[:4])[0]
        payload = raw[4:]
        if nbytes != len(payload) or nbytes % 8 != 0:
            raise GateError(
                f"{path.name} 的数组 {name} 长度异常：前缀 {nbytes}，"
                f"实际 {len(payload)} 字节")
        arrays[name] = (comps, struct.unpack(f">{nbytes // 8}d", payload))
    if not arrays:
        raise GateError(f"{path.name} 没有 Float64 PointData 数组")
    return own_extent, arrays


@dataclass
class FieldSnapshot:
    step: int
    piece_count: int
    dims: tuple[int, int, int]
    halo: tuple[int, int, int]
    fields: dict[str, double_array]
    piece_ranks: set[int]
    piece_blocks_by_rank: dict[int, int]


def _field_key(name: str, component: int, components: int) -> str:
    if components == 1:
        return name
    return f"{name}_{component}"


def find_snapshot_step(out_dir: Path) -> int:
    steps: list[int] = []
    for path in out_dir.iterdir():
        if path.suffix.lower() not in SNAPSHOT_EXTENTS:
            continue
        match = FIELD_SNAPSHOT_RE.match(path.stem)
        if match is not None:
            steps.append(int(match.group(1)))
    if not steps:
        raise GateError(f"{out_dir} 里没有 field_step_*.vti / .pvti 快照")
    return max(steps)


def load_field_snapshot(out_dir: Path, require_pi: bool = True) -> FieldSnapshot:
    """加载最终步的 FieldSnapshot，并把各 piece 的内区拼成全局数组。

    分解快照的每一块都带一层重叠 halo；按相邻块共享的全局坐标去重只能
    判断覆盖，无法区分哪一份是 halo。内区边界由 WholeExtent 的最小负坐标
    推出一侧 halo 厚度，piece 各轴两端各裁掉该厚度后即为该块唯一拥有的
    内区，裁完必须恰好覆盖全局网格一次。pi 分量只在力矩表示下写出，
    PDF 与标量模型没有该字段，因此是否要求 pi 由调用方按模型表示决定。
    """
    step = find_snapshot_step(out_dir)
    manifest = out_dir / f"field_step_{step}.pvti"
    single = out_dir / f"field_step_{step}.vti"
    pieces: list[tuple[tuple[int, int, int, int, int, int], Path]] = []
    if manifest.exists():
        text = manifest.read_text(encoding="utf-8", errors="replace")
        header = re.search(r"<PImageData\b([^>]*)>", text)
        if header is None:
            raise GateError(f"{manifest.name} 缺少 PImageData 头")
        whole = _parse_extent(
            _xml_attr(header.group(1), "WholeExtent") or "", manifest.name)
        for match in re.finditer(r"<Piece\b([^>]*)/?>", text):
            attrs = match.group(1)
            source = _xml_attr(attrs, "Source")
            if source is None:
                continue
            extent = _parse_extent(_xml_attr(attrs, "Extent") or "", manifest.name)
            pieces.append((extent, out_dir / source))
    elif single.exists():
        text = single.read_text(encoding="utf-8", errors="replace")
        header = re.search(r"<ImageData\b([^>]*)>", text)
        if header is None:
            raise GateError(f"{single.name} 缺少 ImageData 头")
        whole = _parse_extent(
            _xml_attr(header.group(1), "WholeExtent") or "", single.name)
        pieces.append((whole, single))
    else:
        raise GateError(
            f"{out_dir} 有 field_step_{step} 的步号但找不到 .vti/.pvti 文件")

    if len(pieces) == 0:
        raise GateError(f"{out_dir} 的快照没有任何 piece")
    mins = (whole[0], whole[2], whole[4])
    maxs = (whole[1], whole[3], whole[5])
    halo = tuple(max(0, -mins[axis]) for axis in range(3))
    dims = tuple(maxs[axis] - mins[axis] + 1 - 2 * halo[axis]
                 for axis in range(3))
    if any(size <= 0 for size in dims):
        raise GateError(f"{out_dir} 的快照全局维度非法：{dims}")
    nx, ny, nz = dims
    if any((whole[2 * axis + 1] - whole[2 * axis]) < 0 for axis in range(3)):
        raise GateError(f"{out_dir} 的 WholeExtent 非法：{whole}")
    total_nodes = nx * ny * nz
    covered = bytearray(total_nodes)
    fields: dict[str, double_array] = {}
    filled = 0
    for index, (extent, path) in enumerate(pieces):
        if not path.exists():
            raise GateError(f"{out_dir} 的 PVTI 引用了不存在的 piece {path.name}")
        own_extent, raw_arrays = _read_vti_piece(path)
        if own_extent != extent:
            raise GateError(
                f"{path.name} 的 Piece Extent {own_extent} 与 PVTI 清单 "
                f"{extent} 不一致")
        x0, x1, y0, y1, z0, z1 = extent
        if any(whole[2 * axis] > extent[2 * axis] or
               extent[2 * axis + 1] > whole[2 * axis + 1] for axis in range(3)):
            raise GateError(
                f"{path.name} 的 Piece Extent {extent} 超出 WholeExtent {whole}")
        lx, ly, lz = x1 - x0 + 1, y1 - y0 + 1, z1 - z0 + 1
        if lx <= 0 or ly <= 0 or lz <= 0:
            raise GateError(f"{path.name} 的 Piece Extent 为空：{extent}")
        inner = (
            x0 + halo[0], x1 - halo[0],
            y0 + halo[1], y1 - halo[1],
            z0 + halo[2], z1 - halo[2],
        )
        if inner[0] > inner[1] or inner[2] > inner[3] or inner[4] > inner[5]:
            raise GateError(f"{path.name} 在去掉 halo 后没有内区节点")
        if not (0 <= inner[0] <= inner[1] < nx and
                0 <= inner[2] <= inner[3] < ny and
                0 <= inner[4] <= inner[5] < nz):
            raise GateError(
                f"{path.name} 裁剪 halo 后的内区 {inner} 超出全局范围 "
                f"0..{nx - 1} × 0..{ny - 1} × 0..{nz - 1}")
        if index == 0:
            for name, (comps, _) in raw_arrays.items():
                for component in range(comps):
                    key = _field_key(name, component, comps)
                    fields[key] = double_array("d", [0.0]) * total_nodes
            missing_core = []
            if "rho" not in fields:
                missing_core.append("rho")
            if not any(key.startswith("Velocity") for key in fields):
                missing_core.append("Velocity")
            if require_pi and not any(key.startswith("pi_") for key in fields):
                missing_core.append("pi")
            if missing_core:
                raise GateError(
                    f"{path.name} 缺少快照核心字段 {missing_core}，"
                    f"实际字段为 {sorted(fields)}")
        expected_keys = {
            _field_key(name, component, comps)
            for name, (comps, _) in raw_arrays.items()
            for component in range(comps)
        }
        if expected_keys != set(fields):
            raise GateError(f"{path.name} 的字段集合与第一个 piece 不一致")

        expanded: dict[str, tuple[tuple[float, ...], int, int]] = {}
        for name, (comps, values) in raw_arrays.items():
            local_nodes = lx * ly * lz
            if len(values) != local_nodes * comps:
                raise GateError(
                    f"{path.name} 的数组 {name} 有 {len(values)} 个值，"
                    f"期望 {local_nodes * comps}")
            for component in range(comps):
                key = _field_key(name, component, comps)
                expanded[key] = (values, component, comps)

        ix0, ix1, iy0, iy1, iz0, iz1 = inner
        for gz in range(iz0, iz1 + 1):
            lz_index = gz - z0
            for gy in range(iy0, iy1 + 1):
                ly_index = gy - y0
                local_base = ((lz_index * ly + ly_index) * lx) + (ix0 - x0)
                global_base = ((gz * ny + gy) * nx) + ix0
                for gx in range(ix0, ix1 + 1):
                    global_index = global_base + (gx - ix0)
                    if covered[global_index]:
                        raise GateError(
                            f"{out_dir} 的内区在全局点 ({gx},{gy},{gz}) 重复")
                    covered[global_index] = 1
                    filled += 1
                    local_index = local_base + (gx - ix0)
                    for key, (values, component, comps) in expanded.items():
                        fields[key][global_index] = \
                            values[local_index * comps + component]
    if filled != total_nodes:
        missing = total_nodes - filled
        raise GateError(
            f"{out_dir} 的内区没有覆盖完整全局网格：缺 {missing} 个点")
    piece_ranks: set[int] = set()
    piece_blocks_by_rank: dict[int, int] = {}
    for _, path in pieces:
        match = re.search(r"_r(\d+)(?:_b\d+)?$", path.stem)
        if match is not None:
            rank = int(match.group(1))
            piece_ranks.add(rank)
            piece_blocks_by_rank[rank] = piece_blocks_by_rank.get(rank, 0) + 1
    return FieldSnapshot(step=step, piece_count=len(pieces), dims=dims,
                         halo=halo, fields=fields, piece_ranks=piece_ranks,
                         piece_blocks_by_rank=piece_blocks_by_rank)


def assert_snapshot_pieces(snapshot: FieldSnapshot, ranks: int,
                           total_blocks: int, label: str) -> None:
    """核对快照的 piece 数与 rank 归属和配置块数一致。

    piece 文件名 `_r<rank>[_b<block>]` 给出每个 piece 的宿主 rank，按 rank
    计数可以检查每 rank 块数；缺少 rank 后缀时直接失败，而不是跳过归属检查。
    """
    if snapshot.piece_count != total_blocks:
        raise GateError(
            f"{label} 的 PVTI piece 数为 {snapshot.piece_count}，"
            f"期望各轴块数乘积 {total_blocks}")
    if ranks > 1 or total_blocks > 1:
        expected_ranks = set(range(ranks))
        if snapshot.piece_ranks != expected_ranks:
            raise GateError(
                f"{label} 的 PVTI piece 文件来自 rank "
                f"{sorted(snapshot.piece_ranks)}，期望 {sorted(expected_ranks)}")
        if total_blocks % ranks != 0:
            raise GateError(
                f"{label} 的全局块数 {total_blocks} 不能被 {ranks} 个 rank 均分")
        expected = total_blocks // ranks
        wrong = {rank: count for rank, count in
                 snapshot.piece_blocks_by_rank.items() if count != expected}
        if wrong:
            raise GateError(
                f"{label} 的 PVTI 每 rank piece 数与配置不符：期望 {expected}，"
                f"实际 {snapshot.piece_blocks_by_rank}")


def field_snapshot_parity(ctx: Ctx) -> dict[str, float]:
    """比较各运行的最终 FieldSnapshot 内区，并核对 PVTI piece 布局。

    单块写 VTI、多 rank 写 PVTI；无论哪种，加载器都只保留每块内区。比较
    覆盖 rho、Velocity 分量与 Pi 分量，返回最大绝对差、按字段分组的最大差、
    相对 L2 与逐值不同数。多 rank/多块运行还要求运行输出里每个 rank 报告
    的块数等于配置块数、PVTI piece 总数与每 rank piece 数都与配置一致。
    """
    specs = ctx.case.get("runs", [])
    if not specs or len(specs) != len(ctx.runs):
        raise GateError("field_snapshot_parity 需要与 runs 一一对应的运行结果")
    snapshot_by_name: dict[str, FieldSnapshot] = {}
    values: dict[str, float] = {}
    for spec, result in zip(specs, ctx.runs):
        label = spec["name"]
        ranks = int(spec.get("ranks", 1))
        blocks = effective_blocks(result.cfg)
        total_blocks = total_blocks_of(blocks)
        if ranks > 1 or total_blocks > 1:
            assert_run_layout(result, ranks, total_blocks, label)
        snapshot = load_field_snapshot(result.out_dir)
        assert_snapshot_pieces(snapshot, ranks, total_blocks, label)
        snapshot_by_name[label] = snapshot
        values[f"{label}_pieces"] = float(snapshot.piece_count)

    ref_label = specs[0]["name"]
    reference = snapshot_by_name[ref_label]
    values["reference_points"] = float(
        reference.dims[0] * reference.dims[1] * reference.dims[2])
    for spec in specs[1:]:
        label = spec["name"]
        current = snapshot_by_name[label]
        if current.dims != reference.dims:
            raise GateError(
                f"{label} 的全局网格 {current.dims} 与 {ref_label} 的 "
                f"{reference.dims} 不一致")
        if set(current.fields) != set(reference.fields):
            raise GateError(f"{label} 的字段集合与 {ref_label} 不一致")
        max_abs = 0.0
        rel_num = 0.0
        rel_den = 0.0
        bit_diff = 0
        group_max = {"rho": 0.0, "velocity": 0.0, "pi": 0.0, "other": 0.0}
        for key in sorted(reference.fields):
            ref_values = reference.fields[key]
            cur_values = current.fields[key]
            if key == "rho":
                group = "rho"
            elif key.startswith("Velocity"):
                group = "velocity"
            elif key.startswith("pi_"):
                group = "pi"
            else:
                group = "other"
            for a, b in zip(ref_values, cur_values):
                if not math.isfinite(a) or not math.isfinite(b):
                    raise GateError(f"{label} 的字段 {key} 含 NaN/Inf")
                diff = abs(a - b)
                if diff > 0.0:
                    if diff > max_abs:
                        max_abs = diff
                    rel_num += diff * diff
                if diff > group_max[group]:
                    group_max[group] = diff
                rel_den += a * a
                if a != b:
                    bit_diff += 1
                elif a == 0.0 and math.copysign(1.0, a) != math.copysign(1.0, b):
                    bit_diff += 1
        values[f"{label}_max_abs"] = max_abs
        values[f"{label}_rho_max_abs"] = group_max["rho"]
        values[f"{label}_velocity_max_abs"] = group_max["velocity"]
        values[f"{label}_pi_max_abs"] = group_max["pi"]
        values[f"{label}_rel_l2"] = (
            math.sqrt(rel_num / rel_den) if rel_den > 0.0 else math.sqrt(rel_num))
        values[f"{label}_bit_diff"] = float(bit_diff)

    if (ctx.case.get("metric_options", {}) or {}).get("compare_forces"):
        _compare_forces(ctx, specs, values)
    return values


def _compare_forces(ctx: Ctx, specs: list[dict], values: dict[str, float]) -> None:
    tables: dict[str, tuple[list[str], dict[int, list[float]]]] = {}
    for index, spec in enumerate(specs):
        rows = read_rank_rows_lenient(ctx.out(index), "forces.csv")
        columns = list(rows[0].keys())
        numeric_columns = [name for name in columns if name != "Step"]
        table: dict[int, list[float]] = {}
        for row in rows:
            step = int(float(row["Step"]))
            vector = []
            for name in numeric_columns:
                value = float(row[name])
                if not math.isfinite(value):
                    raise GateError(f"{spec['name']} 的 forces.csv 含 NaN/Inf")
                vector.append(value)
            if step in table and table[step] != vector:
                raise GateError(
                    f"{spec['name']} 的 forces.csv 在步 {step} 有多个不同的值")
            table[step] = vector
        tables[spec["name"]] = (numeric_columns, table)

    ref_label = specs[0]["name"]
    ref_columns, ref_table = tables[ref_label]
    for spec in specs[1:]:
        label = spec["name"]
        columns, table = tables[label]
        if columns != ref_columns:
            raise GateError(
                f"{label} 的 forces.csv 列与 {ref_label} 不一致："
                f"{columns} vs {ref_columns}")
        common = sorted(set(ref_table) & set(table))
        if not common:
            raise GateError(f"{label} 的 forces.csv 与 {ref_label} 没有重叠步")
        max_abs = 0.0
        max_rel = 0.0
        for step in common:
            for a, b in zip(ref_table[step], table[step]):
                diff = abs(a - b)
                max_abs = max(max_abs, diff)
                max_rel = max(max_rel, strict_relative_difference(a, b))
        values[f"{label}_force_max_abs"] = max_abs
        values[f"{label}_force_max_rel"] = max_rel
        values[f"{label}_force_steps"] = float(len(common))


def _zones_with_overrides(config_path: Path, overrides: dict) -> list[dict]:
    """把 `Zones[i].field` 形式的覆盖项落到基础配置的 zone 列表上。"""
    base = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    zones = [dict(zone) for zone in (base.get("Zones") or [])]
    for key, value in overrides.items():
        match = re.fullmatch(r"Zones\[(\d+)\]\.([A-Za-z0-9_]+)", key)
        if match is None:
            continue
        index = int(match.group(1))
        if not 0 <= index < len(zones):
            raise GateError(f"覆盖项 {key} 指向不存在的 zone")
        zones[index][match.group(2)] = value
    return zones


def _check_outlet_role(label: str, role: str, zones: list[dict],
                       outlet_index: int, outlet_name, target: float) -> None:
    """确认 role 声明的出口边界确实落在基础配置的 outlet zone 上。

    `Zones[3].boundary` 这类按索引定位的覆盖在 zone 顺序变化后会悄悄改到
    别的 zone 上；这里同时检查目标索引的名称、边界类型、没有其他出口 zone
    被误改，以及 zone 的 density 与 rho_target 一致。
    """
    expected_boundary = ("PressureOutlet" if role == "pressure"
                         else "ZeroGradientOutlet")
    outlet_zone = zones[outlet_index]
    if outlet_zone.get("name") != outlet_name:
        raise GateError(
            f"{label} 的 outlet zone 名称变成了 {outlet_zone.get('name')!r}，"
            f"期望 {outlet_name!r}")
    if outlet_zone.get("boundary") != expected_boundary:
        raise GateError(
            f"{label}（role={role}）的 outlet zone 边界为 "
            f"{outlet_zone.get('boundary')!r}，期望 {expected_boundary}")
    stray = [
        zone.get("name") for index, zone in enumerate(zones)
        if index != outlet_index and
        zone.get("boundary") in ("PressureOutlet", "ZeroGradientOutlet")
    ]
    if stray:
        raise GateError(
            f"{label} 的出口覆盖误作用到其他 zone：{stray}")
    density = outlet_zone.get("density")
    if density is None:
        raise GateError(f"{label} 的 outlet zone 缺少 density")
    if float(density) != target:
        raise GateError(
            f"{label} 的 rho_target={target} 与 outlet zone density={density} 不一致")


def pressure_outlet_channel(ctx: Ctx) -> dict[str, float]:
    """定压出口长时通道：出口探针密度稳定性、进出口通量差收敛与对照。

    运行角色由 run 的 `role` 显式声明（pressure / gradient），不依赖名字
    子串。尾部窗口取后 25% 步数且至少两个样本：压力运行要求密度围绕
    rho_target 稳定、通量差收敛，并与单块定压运行逐值比较探针/流量序列；
    若同组还有零梯度出口对照，给出两者目标密度偏差之比，避免“两种出口都
    差不多”把判据变成空检查。启动期通量差为 0 时无法评估收敛比，直接报错。
    """
    specs = ctx.case.get("runs", [])
    if not specs or len(specs) != len(ctx.runs):
        raise GateError("pressure_outlet_channel 需要与 runs 一一对应的运行结果")
    options = ctx.case.get("metric_options", {}) or {}
    if "rho_target" not in options:
        raise GateError("pressure_outlet_channel 需要显式 metric_options.rho_target")
    target_default = float(options["rho_target"])
    config_path = ROOT / ctx.case["config"]
    base_zones = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    base_zone_list = base_zones.get("Zones") or []
    outlet_indices = [
        index for index, zone in enumerate(base_zone_list)
        if zone.get("boundary") == "PressureOutlet"
    ]
    if len(outlet_indices) != 1:
        raise GateError(
            "pressure_outlet_channel 需要基础配置里恰好一个 PressureOutlet zone")
    outlet_index = outlet_indices[0]
    outlet_name = base_zone_list[outlet_index].get("name")

    labels: list[str] = []
    per_run: dict[str, dict[str, float]] = {}
    series_by_run: dict[str, dict[str, dict[int, float]]] = {}
    values: dict[str, float] = {}
    for index, spec in enumerate(specs):
        label = spec["name"]
        labels.append(label)
        role = spec.get("role")
        if role not in ("pressure", "gradient"):
            raise GateError(f"{label} 缺少 role（pressure 或 gradient）")
        ranks = int(spec.get("ranks", 1))
        blocks = effective_blocks(ctx.runs[index].cfg)
        total_blocks = total_blocks_of(blocks)
        if ranks > 1 or total_blocks > 1:
            assert_run_layout(ctx.runs[index], ranks, total_blocks, label)
        target = float(spec.get("rho_target", target_default))
        override_map = dict(ctx.case.get("overrides", {}) or {})
        override_map.update(spec.get("overrides", {}) or {})
        zones = _zones_with_overrides(config_path, override_map)
        _check_outlet_role(label, role, zones, outlet_index, outlet_name, target)

        out_dir = ctx.out(index)
        probe = read_step_series_lenient(out_dir, "density_probe.csv", "Density")
        inlet = read_step_series_lenient(out_dir, "mass_inlet.csv", "MassFlowRate")
        outlet = read_step_series_lenient(out_dir, "mass_outlet.csv", "MassFlowRate")
        common = sorted(set(inlet) & set(outlet))
        if len(common) < 4:
            raise GateError(f"{label} 的进出口通量序列重叠步不足 4 行")
        first, last = common[0], common[-1]
        span = max(1, last - first)
        tail_steps = [step for step in common if step >= first + 0.75 * span]
        if len(tail_steps) < 2:
            raise GateError(f"{label} 的通量尾窗样本不足 2 个")
        probe_steps = sorted(probe)
        if len(probe_steps) < 4:
            raise GateError(f"{label} 的密度探针样本不足 4 个")
        probe_span = max(1, probe_steps[-1] - probe_steps[0])
        probe_tail_steps = [
            step for step in probe_steps
            if step >= probe_steps[0] + 0.75 * probe_span
        ]
        if len(probe_tail_steps) < 2:
            raise GateError(f"{label} 的密度探针尾窗样本不足 2 个")
        density_tail = [probe[step] for step in probe_tail_steps]
        rel_by_step = {
            step: abs(inlet[step] - outlet[step])
            / max(abs(inlet[step]), abs(outlet[step]), 1e-300)
            for step in common
        }
        tail_rel = max(rel_by_step[step] for step in tail_steps)
        transient = [
            rel_by_step[step]
            for step in common[1:max(2, len(common) // 4)]
            if step != 0
        ]
        early_rel = max(transient) if transient else max(rel_by_step.values())
        if early_rel <= 1e-300:
            raise GateError(
                f"{label} 的启动期进出口通量相对差为 0，无法评估收敛比")
        ratio = tail_rel / early_rel
        summary = {
            "density_tail_mean": mean(density_tail),
            "density_target_dev": abs(mean(density_tail) - target),
            "density_tail_drift": max(density_tail) - min(density_tail),
            "flux_tail_rel": tail_rel,
            "flux_early_rel": early_rel,
            "flux_convergence_ratio": ratio,
        }
        per_run[label] = summary
        series_by_run[label] = {
            "density_probe": probe,
            "mass_inlet": inlet,
            "mass_outlet": outlet,
        }
        for key, value in summary.items():
            values[f"{label}_{key}"] = value

    pressure_labels = [
        label for label, spec in zip(labels, specs) if spec.get("role") == "pressure"
    ]
    gradient_labels = [
        label for label, spec in zip(labels, specs) if spec.get("role") == "gradient"
    ]
    if not pressure_labels:
        raise GateError("pressure_outlet_channel 需要至少一条 role=pressure 运行")
    ref_label = pressure_labels[0]
    for label in pressure_labels[1:]:
        for series_name in ("density_probe", "mass_inlet", "mass_outlet"):
            ref_series = series_by_run[ref_label][series_name]
            series = series_by_run[label][series_name]
            if set(series) != set(ref_series):
                raise GateError(
                    f"{label} 的 {series_name} 采样步与 {ref_label} 不一致")
            if len(ref_series) < 2:
                raise GateError(
                    f"{ref_label} 的 {series_name} 采样行不足 2 行")
            max_abs = max(
                abs(series[step] - ref_series[step]) for step in ref_series)
            max_rel = max(
                strict_relative_difference(series[step], ref_series[step])
                for step in ref_series)
            values[f"{label}_vs_{ref_label}_{series_name}_max_abs"] = max_abs
            values[f"{label}_vs_{ref_label}_{series_name}_max_rel"] = max_rel
            values[f"{label}_vs_{ref_label}_{series_name}_steps"] = \
                float(len(ref_series))
    if gradient_labels:
        gradient = per_run[gradient_labels[0]]
        gradient_dev = gradient["density_target_dev"]
        if gradient_dev <= 0.0:
            raise GateError(
                f"{gradient_labels[0]} 的密度偏差为 {gradient_dev}，无法作为对照")
        for label in pressure_labels:
            values[f"{label}_vs_gradient_density_dev_ratio"] = (
                per_run[label]["density_target_dev"] / gradient_dev)
    return values


def numeric_table_parity(ctx: Ctx) -> dict[str, float]:
    """比较残差等按步落盘的数值表；分解只改变节点归属，全局归约量必须一致。

    多 rank/多块运行先核对每个 rank 的块数，避免 Blocks 覆盖失效时两条
    单块运行自比通过。对拍要求表头列名一致、步号集合完全相同且至少有
    min_rows 个采样步。
    """
    specs = ctx.case.get("runs", [])
    options = ctx.case.get("metric_options", {}) or {}
    filename = str(options.get("file", "residual.csv"))
    min_rows = int(options.get("min_rows", 2))
    if len(specs) < 2 or len(specs) != len(ctx.runs):
        raise GateError("numeric_table_parity 需要至少两条与 runs 对应的运行")
    tables: list[NumericTable] = []
    for index, spec in enumerate(specs):
        label = spec["name"]
        ranks = int(spec.get("ranks", 1))
        blocks = effective_blocks(ctx.runs[index].cfg)
        total_blocks = total_blocks_of(blocks)
        if ranks > 1 or total_blocks > 1:
            assert_run_layout(ctx.runs[index], ranks, total_blocks, label)
        table = read_numeric_table(ctx.out(index) / filename)
        if len(table.table) < min_rows:
            raise GateError(
                f"{label} 的 {filename} 只有 {len(table.table)} 个采样步，"
                f"少于 {min_rows}")
        tables.append(table)
    ref_label = specs[0]["name"]
    reference = tables[0]
    values: dict[str, float] = {}
    for spec, table in zip(specs[1:], tables[1:]):
        label = spec["name"]
        if table.columns != reference.columns:
            raise GateError(
                f"{label} 的 {filename} 列名与 {ref_label} 不一致："
                f"{table.columns} vs {reference.columns}")
        if set(table.table) != set(reference.table):
            raise GateError(
                f"{label} 与 {ref_label} 的 {filename} 步号集合不一致："
                f"{sorted(table.table)} vs {sorted(reference.table)}")
        max_abs = 0.0
        max_rel = 0.0
        for step in sorted(reference.table):
            row_a, row_b = reference.table[step], table.table[step]
            if len(row_a) != len(row_b):
                raise GateError(
                    f"{filename} 在步 {step} 的列数不一致：{len(row_a)} vs {len(row_b)}")
            for a, b in zip(row_a, row_b):
                max_abs = max(max_abs, abs(a - b))
                max_rel = max(max_rel, strict_relative_difference(a, b))
        values[f"{label}_max_abs"] = max_abs
        values[f"{label}_max_rel"] = max_rel
        values[f"{label}_samples"] = float(len(reference.table))
    return values


def spectrum_consistency(ctx: Ctx) -> dict[str, float]:
    """能谱输出一致性：同配置多 rank 重复运行必须逐字节稳定，且数值与单块一致。

    每个运行先核对多 rank/多块布局确实生效；能谱必须覆盖至少两个时间采样、
    每个采样步的壳层集合一致，防止只写一步的退化输出通过键集合比较。
    """
    specs = ctx.case.get("runs", [])
    if len(specs) < 3 or len(specs) != len(ctx.runs):
        raise GateError("spectrum_consistency 需要单块与至少两次重复运行")
    series: dict[str, dict[tuple[int, int], float]] = {}
    digests: dict[str, str] = {}
    steps_by_label: dict[str, list[int]] = {}
    for index, spec in enumerate(specs):
        label = spec["name"]
        ranks = int(spec.get("ranks", 1))
        blocks = effective_blocks(ctx.runs[index].cfg)
        total_blocks = total_blocks_of(blocks)
        if ranks > 1 or total_blocks > 1:
            assert_run_layout(ctx.runs[index], ranks, total_blocks, label)
        path = ctx.out(index) / "energy_spectrum.csv"
        if not path.exists():
            raise GateError(f"{label} 缺少 energy_spectrum.csv")
        digests[label] = sha256_file(path)
        rows = read_rows(path)
        table: dict[tuple[int, int], float] = {}
        shells_by_step: dict[int, set[int]] = {}
        for row in rows:
            try:
                step = int(float(row["Step"]))
                shell = int(float(row["Shell"]))
                energy = float(row["Energy"])
            except (KeyError, ValueError) as error:
                raise GateError(f"{label} 的能谱行格式异常：{error}") from None
            if not math.isfinite(energy):
                raise GateError(f"{label} 的能谱含 NaN/Inf")
            key = (step, shell)
            if key in table:
                raise GateError(f"{label} 的能谱在 {key} 有重复行")
            table[key] = energy
            shells_by_step.setdefault(step, set()).add(shell)
        if not table:
            raise GateError(f"{label} 的能谱为空")
        steps = sorted(shells_by_step)
        if len(steps) < 2:
            raise GateError(
                f"{label} 的能谱只有 {len(steps)} 个时间采样步，至少需要 2 个")
        first_shells = shells_by_step[steps[0]]
        for step in steps[1:]:
            if shells_by_step[step] != first_shells:
                raise GateError(
                    f"{label} 的能谱在步 {step} 的壳层集合与步 {steps[0]} 不一致")
        series[label] = table
        steps_by_label[label] = steps

    ref_label = specs[0]["name"]
    reference = series[ref_label]
    values: dict[str, float] = {
        "spectrum_rows": float(len(reference)),
        "spectrum_steps": float(len(steps_by_label[ref_label])),
        "spectrum_shells": float(len({shell for _, shell in reference})),
    }
    repeat_digests = {digests[spec["name"]] for spec in specs[1:]}
    values["repeats_sha_equal"] = 1.0 if len(repeat_digests) == 1 else 0.0
    for spec in specs[1:]:
        label = spec["name"]
        current = series[label]
        if set(current) != set(reference):
            raise GateError(
                f"{label} 的能谱键（步号, 壳层）集合与 {ref_label} 不一致")
        if len(steps_by_label[label]) < 2:
            raise GateError(
                f"{label} 的能谱时间采样步少于 2 个")
        max_abs = 0.0
        max_rel = 0.0
        bit_diff = 0
        for key, a in reference.items():
            b = current[key]
            if a != b:
                diff = abs(a - b)
                max_abs = max(max_abs, diff)
                max_rel = max(max_rel, strict_relative_difference(a, b))
                bit_diff += 1
            elif a == 0.0 and math.copysign(1.0, a) != math.copysign(1.0, b):
                bit_diff += 1
        values[f"{label}_max_abs"] = max_abs
        values[f"{label}_max_rel"] = max_rel
        values[f"{label}_bit_diff"] = float(bit_diff)
        values[f"{label}_sha_equal"] = (
            1.0 if digests[label] == digests[ref_label] else 0.0)
    return values


def snapshot_files_at_step(out_dir: Path, step: int) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in out_dir.iterdir():
        if path.suffix.lower() not in SNAPSHOT_EXTENTS:
            continue
        match = FIELD_SHARD_RE.match(path.stem)
        if match is not None and int(match.group(1)) == step:
            files[path.name] = path
    return files


def bytewise_restart_consistency(ctx: Ctx) -> dict[str, float]:
    """多块断点续算：最终 FieldSnapshot 的所有 piece 文件必须与不中断运行逐字节一致。

    除了哈希比对，还核对两条运行的多 rank/多块布局、最终步与配置 MaxSteps
    一致、PVTI 清单与 piece 文件数量覆盖全部块/rank，以及日志里实际恢复的
    检查点步号等于第一阶段按 Interval 保存的最后一步。
    """
    if len(ctx.runs) != 2:
        raise GateError("bytewise_restart_consistency 需要参考与续算两条运行")
    specs = ctx.case.get("runs", [])
    if len(specs) < 2:
        raise GateError("bytewise_restart_consistency 缺少运行规格")
    ref_label = specs[0]["name"]
    resumed_label = specs[1]["name"]
    ref_dir, resumed_dir = ctx.out(0), ctx.out(1)
    ref_ranks = int(specs[0].get("ranks", 1))
    resumed_ranks = int(specs[1].get("ranks", 1))
    ref_blocks = effective_blocks(ctx.runs[0].cfg)
    resumed_blocks = effective_blocks(ctx.runs[1].cfg)
    ref_total = total_blocks_of(ref_blocks)
    resumed_total = total_blocks_of(resumed_blocks)
    if (ref_ranks, ref_total) != (resumed_ranks, resumed_total):
        raise GateError(
            f"参考与续算的分解不一致：{ref_ranks} rank/{ref_blocks} 块 vs "
            f"{resumed_ranks} rank/{resumed_blocks} 块")
    if ref_ranks > 1 or ref_total > 1:
        assert_run_layout(ctx.runs[0], ref_ranks, ref_total, ref_label)
        assert_run_layout(ctx.runs[1], resumed_ranks, resumed_total, resumed_label)

    ref_step = find_snapshot_step(ref_dir)
    resumed_step = find_snapshot_step(resumed_dir)
    if ref_step != resumed_step:
        raise GateError(
            f"{ref_label} 最终快照步 {ref_step} 与 {resumed_label} 的 "
            f"{resumed_step} 不一致")
    expected_final = None
    for label, result, step in ((ref_label, ctx.runs[0], ref_step),
                                (resumed_label, ctx.runs[1], resumed_step)):
        execution = result.cfg.get("Execution") or {}
        configured = execution.get("MaxSteps")
        if configured is None or int(configured) != step:
            raise GateError(
                f"{label} 最终快照步 {step} 与配置 MaxSteps={configured} 不一致")
        expected_final = int(configured)

    ref_snapshot = load_field_snapshot(ref_dir)
    resumed_snapshot = load_field_snapshot(resumed_dir)
    for label, snapshot in ((ref_label, ref_snapshot),
                            (resumed_label, resumed_snapshot)):
        assert_snapshot_pieces(snapshot, ref_ranks, ref_total, label)
    manifest = ref_dir / f"field_step_{ref_step}.pvti"
    if ref_total > 1 and not manifest.exists():
        raise GateError(f"{ref_label} 缺少多块 PVTI 清单 {manifest.name}")
    expected_files = ref_total + 1 if ref_total > 1 else 1

    ref_files = snapshot_files_at_step(ref_dir, ref_step)
    resumed_files = snapshot_files_at_step(resumed_dir, resumed_step)
    if len(ref_files) != expected_files or len(resumed_files) != expected_files:
        raise GateError(
            f"最终快照文件数不符：期望 {expected_files}（清单 + {ref_total} 个 "
            f"piece），参考 {len(ref_files)}，续算 {len(resumed_files)}")
    missing = sorted(set(ref_files) - set(resumed_files))
    extra = sorted(set(resumed_files) - set(ref_files))
    mismatches = 0
    compared = 0
    for name in sorted(set(ref_files) & set(resumed_files)):
        compared += 1
        if sha256_file(ref_files[name]) != sha256_file(resumed_files[name]):
            mismatches += 1

    restart_pattern = re.compile(r"Restarted from checkpoint at step\s+(\d+)")
    restored_pattern = re.compile(
        r"Checkpoint restored:.*?(?P<step>\d{12})_r\d+\.ckpt")
    restart_steps: list[int] = []
    restored_steps: list[int] = []
    for log in resumed_dir.glob("*.log"):
        text = log.read_text(encoding="utf-8", errors="replace")
        restart_steps.extend(
            int(match.group(1)) for match in restart_pattern.finditer(text))
        restored_steps.extend(
            int(match.group("step")) for match in restored_pattern.finditer(text))
    restart_step = max(restart_steps) if restart_steps else -1
    restored_step = max(restored_steps) if restored_steps else -1

    phase1 = deep_merge(
        yaml.safe_load((ROOT / ctx.case["config"]).read_text(encoding="utf-8")) or {},
        dict(ctx.case.get("overrides", {}) or {}))
    phase1 = deep_merge(phase1, dict(specs[1].get("overrides", {}) or {}))
    phase1_execution = phase1.get("Execution") or {}
    phase1_max = int(phase1_execution["MaxSteps"])
    checkpoint_cfg = phase1_execution.get("Checkpoint") or {}
    interval = int(checkpoint_cfg.get("Interval", 0))
    expected_restart = (
        (phase1_max // interval) * interval if interval > 0 else phase1_max)
    restart_step_offset = (
        max(abs(step - expected_restart) for step in restart_steps)
        if restart_steps else float(expected_restart + 1))
    restored_step_offset = (
        max(abs(step - expected_restart) for step in restored_steps)
        if restored_steps else float(expected_restart + 1))
    values: dict[str, float] = {
        "final_step": float(ref_step),
        "expected_final_step": float(expected_final),
        "restart_step": float(restart_step),
        "expected_restart_step": float(expected_restart),
        "restart_step_offset": float(restart_step_offset),
        "restored_checkpoint_step": float(restored_step),
        "restored_step_offset": float(restored_step_offset),
        "restart_before_final": (
            1.0 if 0 < restart_step < ref_step else 0.0),
        "piece_count": float(ref_snapshot.piece_count),
        "snapshot_expected_files": float(expected_files),
        "snapshot_files_compared": float(compared),
        "snapshot_missing_files": float(len(missing) + len(extra)),
        "snapshot_hash_mismatches": float(mismatches),
        "restart_log_found": 1.0 if restart_steps else 0.0,
    }
    return values


def _last_error_line(output: str) -> str | None:
    """只从错误行里找关键字：启动日志里出现的普通 Info 行不算错误证据。"""
    error_lines = [
        line.strip() for line in output.splitlines()
        if line.strip() and re.search(r"\[Error\]|\[ERROR\]|^\s*error\b",
                                      line, re.IGNORECASE)
    ]
    return error_lines[-1] if error_lines else None


def config_rejections(ctx: Ctx) -> dict[str, float]:
    """校验配置拒绝用例确实以正常拒绝退出码失败，且最后错误行命中关键字。

    拒绝必须是配置/能力校验的正常退出（退出码 1）并给出错误行，排除崩溃、
    信号退出或仅在启动日志里提到相关字样的假命中。
    """
    specs = ctx.case.get("runs", [])
    if len(specs) != len(ctx.runs):
        raise GateError("config_rejections 需要与 runs 一一对应的运行结果")
    values: dict[str, float] = {}
    failures = 0
    for spec, result in zip(specs, ctx.runs):
        label = spec["name"]
        expected = list(spec.get("expect_error", []) or [])
        if not expected:
            raise GateError(f"{label} 没有声明 expect_error")
        if not spec.get("expect_failure"):
            raise GateError(f"{label} 声明了 expect_error 但没有 expect_failure")
        error_line = _last_error_line(result.output)
        missing = [needle for needle in expected
                   if error_line is None or needle not in error_line]
        rejected = (result.returncode == 1 and error_line is not None
                    and not missing)
        values[f"{label}_exit_code"] = float(result.returncode)
        values[f"{label}_rejected"] = 1.0 if rejected else 0.0
        if not rejected:
            failures += 1
    values["rejection_failures"] = float(failures)
    values["rejections_checked"] = float(len(specs))
    return values


def scalar_series_parity(ctx: Ctx) -> dict[str, float]:
    """标量观测输出（探针、流量、动能）在单块与分解运行间逐值比较。

    这些量是全局归约后的标量或单点探针，分解只改变节点归属；除了逐值比较，
    还核对每条多 rank/多块运行确实按声明的布局启动，并要求至少存在一条
    多 rank/多块运行，避免两条单块运行自比通过。
    """
    specs = ctx.case.get("runs", [])
    options = ctx.case.get("metric_options", {}) or {}
    files = options.get("files") or []
    if len(specs) < 2 or len(specs) != len(ctx.runs) or not files:
        raise GateError(
            "scalar_series_parity 需要至少两条运行与 metric_options.files")
    multi = False
    series: dict[str, dict[str, dict[int, float]]] = {}
    for index, spec in enumerate(specs):
        label = spec["name"]
        ranks = int(spec.get("ranks", 1))
        blocks = effective_blocks(ctx.runs[index].cfg)
        total_blocks = total_blocks_of(blocks)
        if ranks > 1 or total_blocks > 1:
            assert_run_layout(ctx.runs[index], ranks, total_blocks, label)
            multi = True
        per_run: dict[str, dict[int, float]] = {}
        for entry in files:
            name = str(entry["name"])
            filename = str(entry["file"])
            column_name = str(entry["column"])
            table = read_step_series_lenient(
                ctx.out(index), filename, column_name)
            if len(table) < 2:
                raise GateError(
                    f"{label} 的 {filename} 只有 {len(table)} 个采样步")
            per_run[name] = table
        series[label] = per_run
    if not multi:
        raise GateError("scalar_series_parity 需要至少一条多 rank/多块运行")
    ref_label = specs[0]["name"]
    values: dict[str, float] = {}
    for spec in specs[1:]:
        label = spec["name"]
        for entry in files:
            name = str(entry["name"])
            ref_table = series[ref_label][name]
            table = series[label][name]
            if set(table) != set(ref_table):
                raise GateError(
                    f"{label} 与 {ref_label} 的 {name} 采样步集合不一致")
            max_abs = 0.0
            max_rel = 0.0
            for step in sorted(ref_table):
                a, b = ref_table[step], table[step]
                max_abs = max(max_abs, abs(a - b))
                max_rel = max(max_rel, strict_relative_difference(a, b))
            values[f"{label}_{name}_max_abs"] = max_abs
            values[f"{label}_{name}_max_rel"] = max_rel
            values[f"{label}_{name}_steps"] = float(len(ref_table))
    return values


def solver_throughput(ctx: Ctx) -> dict[str, float]:
    """求解吞吐：取每次运行日志里的 MLUPS，并用最后一次相对第一次的比值衡量线程扩展性。

    MLUPS 来自运行器自己打印的 `=== Simulation finished: Xs, MLUPS: Y, steps: Z ===`，
    只覆盖时间步循环，不含编译与写盘。同一算例的两次运行共享全部配置，差别只在
    线程数，所以比值反映的是并行扩展性，不随机器绝对速度漂移；绝对吞吐下限则用
    4 线程那次的值。逻辑核少于 4 的机器无法区分串行与并行，跳过本门禁。
    """
    if (os.cpu_count() or 1) < 4:
        raise GateSkip("CPU 吞吐门禁需要至少 4 个逻辑核")
    pattern = re.compile(
        r"Simulation finished:\s*([0-9.]+)s, MLUPS:\s*([0-9.]+), steps:\s*([0-9]+)")
    mlups: list[float] = []
    for run in ctx.runs:
        found = pattern.findall(run.output)
        if not found:
            raise GateError(f"{run.name}: 输出里没有 Simulation finished 行，无法计算吞吐")
        mlups.append(float(found[-1][1]))
    single, multi = mlups[0], mlups[-1]
    return {
        "mlups_single": single,
        "mlups_multi": multi,
        "speedup": multi / single if single > 0 else 0.0,
    }


METRICS = {
    "tgv_decay": tgv_decay,
    "tgv_stability": tgv_stability,
    "poiseuille_profile": poiseuille_profile,
    "couette_profile": couette_profile,
    "couette_decomposition": couette_decomposition,
    "couette_decomposition_convergence": couette_decomposition_convergence,
    "flux_balance": flux_balance,
    "mass_balance": mass_balance,
    "cavity_refinement": cavity_refinement,
    "sphere_force": sphere_force,
    "sphere_refinement": sphere_refinement,
    "st_cylinder": st_cylinder,
    "st_shedding": st_shedding,
    "st_refinement": st_refinement,
    "restart_consistency": restart_consistency,
    "field_snapshot_parity": field_snapshot_parity,
    "pressure_outlet_channel": pressure_outlet_channel,
    "numeric_table_parity": numeric_table_parity,
    "spectrum_consistency": spectrum_consistency,
    "bytewise_restart_consistency": bytewise_restart_consistency,
    "config_rejections": config_rejections,
    "scalar_series_parity": scalar_series_parity,
    "solver_throughput": solver_throughput,
}

OPS = {
    "abs<=": lambda value, limit: abs(value) <= limit,
    "<=": lambda value, limit: value <= limit,
    ">=": lambda value, limit: value >= limit,
}


# ── 门禁执行 ────────────────────────────────────────────────────────


def load_cases() -> list[dict]:
    """按入口清单的 include 顺序拼出全部算例。"""
    entry = yaml.safe_load(MANIFEST.read_text(encoding="utf-8")) or {}
    cases: list[dict] = []
    for relative in entry.get("include", []):
        path = MANIFEST.parent / relative
        if not path.exists():
            raise GateError(f"清单入口引用的文件不存在：{relative}")
        cases.extend((yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("cases", []))
    if not cases:
        raise GateError(f"{MANIFEST.name} 没有加载到任何算例")
    return cases


def print_list(cases: list[dict]) -> None:
    """打印全部判据，便于横向比较各族容差。"""
    width = max((len(check["field"]) for case in cases for check in case["checks"]), default=10)
    for case in cases:
        print(f"{case['name']}  (tier {case.get('tier', '-')})  {case['config']}")
        for check in case["checks"]:
            limit = f"{check.get('op', 'abs<=')} {format_value(float(check['limit']))}"
            print(f"    {check['field']:<{width}}  {limit:<16}  {check.get('what', '')}")


@dataclass
class CheckResult:
    case: str
    what: str
    field: str
    value: float
    op: str
    limit: float
    passed: bool
    seconds: float


def run_case(case: dict, environment: BuildEnvironment, keep: bool,
             run_root: Path) -> list[CheckResult]:
    config = ROOT / case["config"]
    common = case.get("overrides", {}) or {}
    run_specs = case.get("runs")
    if not run_specs:
        run_specs = [{"name": "main", "overrides": {}}]

    targets = []
    for spec in run_specs:
        if spec.get("expect_error") and not spec.get("expect_failure"):
            raise GateError(
                f"{spec['name']} 声明了 expect_error 但没有 expect_failure")
        run_exe, _ = environment.resolve(spec)
        targets.append((spec, run_exe))

    results = []
    started = time.time()
    for spec, run_exe in targets:
        overrides = dict(common)
        overrides.update(spec.get("overrides", {}) or {})
        out_dir = run_root / case["name"] / spec["name"]
        allow_failure = bool(spec.get("expect_failure", False))
        result = run_simulation(
            run_exe, config, out_dir, overrides, float(case.get("timeout", 600)),
            ranks=int(spec.get("ranks", 1)),
            omp_threads=case.get("omp_threads"),
            allow_failure=allow_failure,
        )
        # A "resume" block runs the same case a second time in the same
        # directory, so the second process finds the snapshots of the first.
        resume = spec.get("resume")
        if resume:
            resumed = dict(overrides)
            resumed.update(resume)
            result = run_simulation(
                run_exe, config, out_dir, resumed,
                float(case.get("timeout", 600)), fresh=False,
                ranks=int(spec.get("ranks", 1)),
                omp_threads=case.get("omp_threads"),
            )
        results.append(result)
    elapsed = time.time() - started

    metric = METRICS[case["metric"]]
    values = metric(Ctx(case=case, runs=results))

    checks = []
    for check in case["checks"]:
        field = check["field"]
        if field not in values:
            raise GateError(f"指标 {case['metric']} 没有产出字段 {field}")
        op = check.get("op", "abs<=")
        limit = float(check["limit"])
        value = float(values[field])
        checks.append(CheckResult(
            case=case["name"], what=check.get("what", field), field=field,
            value=value, op=op, limit=limit, passed=OPS[op](value, limit),
            seconds=elapsed,
        ))

    if not keep:
        for result in results:
            shutil.rmtree(result.out_dir, ignore_errors=True)
    return checks


def format_value(value: float) -> str:
    if value == 0.0:
        return "0"
    magnitude = abs(value)
    if magnitude < 1e-3 or magnitude >= 1e4:
        return f"{value:.3e}"
    return f"{value:.4f}"


def print_report(checks: list[CheckResult], total_seconds: float) -> None:
    if not checks:
        print(f"\n没有执行任何判据，耗时 {total_seconds:.1f}s。")
        return
    width = max((len(check.what) for check in checks), default=10)
    print()
    print(f"{'结果':<6}{'门禁':<{width}}  {'实测':>12}  {'判据':>18}")
    print("-" * (6 + width + 40))
    for check in checks:
        status = "PASS" if check.passed else "FAIL"
        limit = f"{check.op} {format_value(check.limit)}"
        print(f"{status:<6}{check.what:<{width}}  {format_value(check.value):>12}  {limit:>18}")
    print("-" * (6 + width + 40))
    failed = [check for check in checks if not check.passed]
    print(f"{len(checks) - len(failed)}/{len(checks)} 通过，耗时 {total_seconds:.1f}s")
    if failed:
        print("\n未通过：")
        for check in failed:
            print(f"  - {check.case}: {check.what} = {format_value(check.value)}"
                  f"（要求 {check.op} {format_value(check.limit)}）")


def write_markdown(checks: list[CheckResult], path: Path, total_seconds: float,
                   skipped: list[tuple[str, str]] | None = None) -> None:
    lines = ["# OpenCAL 验证报告", "",
             f"共 {len(checks)} 项判据，耗时 {total_seconds:.1f}s。", "",
             "| 结果 | 门禁 | 指标 | 实测 | 判据 |", "|---|---|---|---|---|"]
    for check in checks:
        lines.append(
            f"| {'PASS' if check.passed else 'FAIL'} | {check.what} | "
            f"`{check.field}` | {format_value(check.value)} | "
            f"{check.op} {format_value(check.limit)} |"
        )
    if skipped:
        lines += ["", "## 跳过（未计 PASS/FAIL）", "",
                  "| 门禁 | 原因 |", "|---|---|"]
        for name, reason in skipped:
            cell = reason.replace("|", "\\|")
            lines.append(f"| {name} | {cell} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", default="build", help="构建目录（默认 build）")
    parser.add_argument(
        "--cuda-build-dir", default="build/cuda-release",
        help="requires: cuda 的运行使用的 CUDA 构建目录（默认 build/cuda-release）")
    parser.add_argument("--tier", default="all", help="只跑某一级：A / B / all")
    parser.add_argument("--case", action="append", help="只跑指定门禁（可重复）")
    parser.add_argument("--list", action="store_true", help="只打印清单与判据，不运行")
    parser.add_argument("--report", help="把结果写成 markdown 文件")
    parser.add_argument("--keep-runs", action="store_true", help="保留算例输出目录")
    args = parser.parse_args()

    cases = load_cases()
    if args.tier != "all":
        cases = [case for case in cases if case.get("tier") == args.tier]
    if args.case:
        wanted = set(args.case)
        cases = [case for case in cases if case["name"] in wanted]
    if not cases:
        print("没有匹配的门禁", file=sys.stderr)
        return 2
    if args.list:
        print_list(cases)
        return 0

    exe = find_executable(ROOT / args.build_dir)
    environment = BuildEnvironment(
        ROOT / args.build_dir, exe, ROOT / args.cuda_build_dir)
    run_root = ROOT / args.build_dir / "verify_runs"

    all_checks: list[CheckResult] = []
    skipped: list[tuple[str, str]] = []
    failures = 0
    started = time.time()
    for case in cases:
        print(f"运行 {case['name']} ...", flush=True)
        try:
            all_checks.extend(
                run_case(case, environment, args.keep_runs, run_root))
        except GateSkip as skip:
            skipped.append((case["name"], str(skip)))
            print(f"  SKIP {skip}")
            shutil.rmtree(run_root / case["name"], ignore_errors=True)
        except GateError as error:
            failures += 1
            print(f"  ERROR {error}", file=sys.stderr)

    total = time.time() - started
    print_report(all_checks, total)
    if skipped:
        names = ", ".join(name for name, _ in skipped)
        print(f"\n跳过 {len(skipped)} 个门禁（未计 PASS/FAIL）：{names}")
    if args.report:
        write_markdown(all_checks, Path(args.report), total, skipped)
        print(f"报告写入 {args.report}")

    failed = sum(1 for check in all_checks if not check.passed)
    return 1 if (failures or failed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
