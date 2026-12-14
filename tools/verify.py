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
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "tools" / "verification" / "cases.yaml"
REFERENCE_DIR = ROOT / "tests" / "reference"
TWO_PI = 2.0 * math.pi


class GateError(RuntimeError):
    """算例无法产出可判定的结果（崩溃、超时、缺列）。"""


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


def run_simulation(
    exe: Path, cfg_path: Path, out_dir: Path, overrides: dict, timeout: float,
    fresh: bool = True,
) -> RunResult:
    """`fresh=False` keeps the directory, which is how a resumed phase finds
    the snapshot written by the phase before it."""
    if fresh and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    command = [str(exe), "--config", str(cfg_path), "--output-dir", str(out_dir)]
    for key, value in overrides.items():
        command += ["--set", f"{key}={format_override(value)}"]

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
        )
    except subprocess.TimeoutExpired:
        raise GateError(f"{cfg_path.name} 超过 {timeout:.0f}s 未结束") from None
    elapsed = time.time() - started

    if proc.returncode != 0:
        tail_log = "\n".join((proc.stdout + proc.stderr).splitlines()[-12:])
        raise GateError(f"{cfg_path.name} 退出码 {proc.returncode}\n{tail_log}")

    return RunResult(name=out_dir.name, out_dir=out_dir, seconds=elapsed,
                     cfg=deep_merge(yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {},
                                    overrides))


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


METRICS = {
    "tgv_decay": tgv_decay,
    "tgv_stability": tgv_stability,
    "poiseuille_profile": poiseuille_profile,
    "couette_profile": couette_profile,
    "flux_balance": flux_balance,
    "mass_balance": mass_balance,
    "cavity_refinement": cavity_refinement,
    "sphere_force": sphere_force,
    "sphere_refinement": sphere_refinement,
    "st_cylinder": st_cylinder,
    "st_shedding": st_shedding,
    "st_refinement": st_refinement,
    "restart_consistency": restart_consistency,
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


def run_case(case: dict, exe: Path, keep: bool, run_root: Path) -> list[CheckResult]:
    config = ROOT / case["config"]
    common = case.get("overrides", {}) or {}
    run_specs = case.get("runs")
    if not run_specs:
        run_specs = [{"name": "main", "overrides": {}}]

    results = []
    started = time.time()
    for spec in run_specs:
        overrides = dict(common)
        overrides.update(spec.get("overrides", {}) or {})
        out_dir = run_root / case["name"] / spec["name"]
        result = run_simulation(
            exe, config, out_dir, overrides, float(case.get("timeout", 600)),
        )
        # A "resume" block runs the same case a second time in the same
        # directory, so the second process finds the snapshots of the first.
        resume = spec.get("resume")
        if resume:
            resumed = dict(overrides)
            resumed.update(resume)
            result = run_simulation(
                exe, config, out_dir, resumed,
                float(case.get("timeout", 600)), fresh=False,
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


def write_markdown(checks: list[CheckResult], path: Path, total_seconds: float) -> None:
    lines = ["# OpenCAL 验证报告", "",
             f"共 {len(checks)} 项判据，耗时 {total_seconds:.1f}s。", "",
             "| 结果 | 门禁 | 指标 | 实测 | 判据 |", "|---|---|---|---|---|"]
    for check in checks:
        lines.append(
            f"| {'PASS' if check.passed else 'FAIL'} | {check.what} | "
            f"`{check.field}` | {format_value(check.value)} | "
            f"{check.op} {format_value(check.limit)} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", default="build", help="构建目录（默认 build）")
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
    run_root = ROOT / args.build_dir / "verify_runs"

    all_checks: list[CheckResult] = []
    failures = 0
    started = time.time()
    for case in cases:
        print(f"运行 {case['name']} ...", flush=True)
        try:
            all_checks.extend(run_case(case, exe, args.keep_runs, run_root))
        except GateError as error:
            failures += 1
            print(f"  ERROR {error}", file=sys.stderr)

    total = time.time() - started
    print_report(all_checks, total)
    if args.report:
        write_markdown(all_checks, Path(args.report), total)
        print(f"报告写入 {args.report}")

    failed = sum(1 for check in all_checks if not check.passed)
    return 1 if (failures or failed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
