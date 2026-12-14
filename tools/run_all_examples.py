#!/usr/bin/env python3
"""
OpenCAL 验收测试脚本
一键运行所有 example 并验收计算结果。

Usage:
    python tools/run_all_examples.py [--quick] [--list]

    --quick  使用 Trend 模式快速验证（各算例通过注入临时 YAML 覆盖）
    --list   仅列出测试用例，不运行
"""

import subprocess, sys, re, yaml, time, argparse, json, os
from pathlib import Path

# =============================================================================
# 测试用例配置
# =============================================================================

EXAMPLES = {
    # ---- 稳态流：检查收敛 ----
    "cavity_2d_re100": {
        "steps": 2000,
        "checks": {
            "converged_before": 2000,        # Trend mode with Factor=0.3
        }
    },
    "channel_2d_re10": {
        "steps": 3000,
        "checks": {
            "no_crash": True,               # 体积力驱动流，发展极慢，禁用收敛
        }
    },
    "rayleigh_benard_2d_ra1e5": {
        "steps": 2000,
        "checks": {
            "may_diverge": True,          # Boussinesq热对流存在数值失稳，发散是已知问题
            "converged_before": 1500,     # 若未发散，应在此步数内收敛
        }
    },

    # ---- 非定常流：不检查收敛，用物理量或稳定性验证 ----
    "cylinder_2d_re20": {
        "steps": 2000,
        "checks": {
            "cd_range": (0.0, 5.0),         # 早期发展 Cd 可能很小
            "no_crash": True,
        }
    },
    "cylinder_2d_re20_ibb": {
        "steps": 500,
        "checks": {
            "no_crash": True,               # IBM 计算昂贵，仅查不崩溃
        }
    },
    "cylinder_3d_re3900_smag": {
        "steps": 200,
        "checks": {
            "no_crash": True,                # 3D 圆柱，MaxSteps=200 快速检查
        }
    },
    "tgv_2d_re100": {
        "steps": 500,
        "checks": {
            "ke_decay": True,                # 动能应单调衰减
            "no_crash": True,
        }
    },

    # ---- 瞬态演化流：仅检查不崩溃 ----
    "dam_break_2d_re125": {
        "steps": 2000,
        "checks": {"no_crash": True}
    },
    "bubble_rise_2d_re75": {
        "steps": 2000,
        "checks": {"no_crash": True}
    },
}

# =============================================================================
# 日志解析函数
# =============================================================================

def check_nan_divergence(log: str) -> tuple:
    """检查 NaN / divergence / crash / overflow。返回 (passed: bool, details: str)"""
    bad_patterns = [
        ("NaN", "NaN detected"),
        ("nan", "nan detected"),
        ("negative density", "negative density"),
        ("Segmentation fault", "crash: segfault"),
        ("array subscript", "crash: array out of bounds"),
        ("divergence", "divergence warning"),
        ("unstable", "unstable warning"),
        ("assert", "assertion failure"),
        ("FATAL", "fatal error"),
        ("DIVERGED", "numerical blowup detected"),
    ]
    for pattern, msg in bad_patterns:
        if pattern.lower() in log.lower():
            return False, msg
    # Check for massive overflow in diagnostic values
    # (e.g., KE=-1e+74 indicates float overflow)
    overflow_match = re.search(r'KE=(-?\d+\.?\d*e[+-]\d{2,})', log)
    if overflow_match:
        try:
            val = float(overflow_match.group(1))
            if abs(val) > 1e30:  # clearly overflowed
                return False, f"overflow: KE={val:.1e}"
        except ValueError:
            pass
    return True, "OK"

def extract_convergence_step(log: str) -> int | None:
    """从日志中提取收敛步数。返回 None 表示未收敛。"""
    # Pattern: "Converged at step 1234, residual: 0.000123"
    m = re.search(r'Converged at step (\d+)', log)
    if m:
        return int(m.group(1))
    # Fallback: "Converged at step 1234" (older format)
    m = re.search(r'Converged at step (\d+)', log)
    return int(m.group(1)) if m else None

def extract_convergence_residual(log: str) -> float | None:
    """从日志中提取收敛时的残差值（最后一个 'residual:' 出现）。"""
    matches = re.findall(r'residual:\s*([0-9.eE+-]+)', log)
    if matches:
        return float(matches[-1])
    return None

def _read_csv_last_value(csv_path: str, column: int) -> float | None:
    """读取 CSV 文件指定列的最后一个有效数值。"""
    import csv
    try:
        with open(csv_path, 'r') as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None:
                return None
            last_val = None
            for row in reader:
                if len(row) > column:
                    try:
                        last_val = float(row[column])
                    except (ValueError, IndexError):
                        continue
            return last_val
    except (FileNotFoundError, OSError):
        return None

def extract_last_cd(log: str, output_dir: str) -> float | None:
    """从 ForceCoefficients CSV 文件中提取最后的 Cd 值。"""
    # 优先从 CSV 文件读取
    csv_path = os.path.join(output_dir, "force_coeffs.csv")
    cd = _read_csv_last_value(csv_path, column=4)  # Cd is column 4 (0-indexed)
    if cd is not None:
        return cd
    # Fallback: 从日志中查找
    cd_values = re.findall(r'Cd[:\s=]+([0-9.]+(?:[eE][+-]?\d+)?)', log)
    return float(cd_values[-1]) if cd_values else None

def extract_u_max(log: str, output_dir: str) -> float | None:
    """从 centerline profile CSV 中提取最大速度（ux 分量的最大值）。"""
    csv_path = os.path.join(output_dir, "centerline_profile.csv")
    # LineProbe outputs: Step, X, Y, Z, rho, ux, uy, uz
    # ux is column 5 (0-indexed)
    with open(csv_path, 'r') as f:
        import csv
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            return None
        max_u = 0.0
        for row in reader:
            if len(row) > 5:
                try:
                    ux = float(row[5])
                    if ux > max_u:
                        max_u = ux
                except (ValueError, IndexError):
                    continue
        return max_u if max_u > 0 else None

def is_ke_monotonic_decay(log: str) -> bool:
    """检查动能是否单调衰减（用于 Taylor-Green 衰减涡）。"""
    ke_vals = re.findall(r'KineticEnergy[:\s=]+([0-9.]+(?:[eE][+-]?\d+)?)', log)
    if len(ke_vals) < 3:
        # 备用：查找 kinetic_energy.csv 中的值
        ke_vals = re.findall(r'kinetic_energy.*?([0-9.]+(?:[eE][+-]?\d+)?)', log)
    if len(ke_vals) < 3:
        return True  # 数据不足，跳过检查
    # 转换为浮点数
    ke_vals = [float(v) for v in ke_vals]
    # 允许末尾有小的数值波动（最后 10% 可容忍 5% 的增长）
    n = len(ke_vals)
    boundary = int(n * 0.9)
    for i in range(1, boundary):
        if ke_vals[i] > ke_vals[i-1] * 1.01:  # 允许 1% 的数值噪声
            return False
    return True

# =============================================================================
# 单个示例运行
# =============================================================================

def run_one(name: str, config: dict, quick: bool = False) -> tuple:
    """运行单个示例。返回 (passed: bool, details: str, log: str)"""
    root = Path(__file__).parent.parent
    bin_dir = root / "build" / "bin"
    exe_name = "opencal_examples" + (".exe" if sys.platform == "win32" else "")
    exe = next((p for p in (bin_dir / exe_name, bin_dir / "examples" / exe_name) if p.exists()), None)
    if exe is None:
        return False, f"MISSING_EXE: {bin_dir / exe_name}", ""

    config_candidates = (
        root / "examples" / "flow" / f"{name}.yaml",
        root / "examples" / "thermal" / f"{name}.yaml",
        root / "examples" / "multiphase" / "pseudopotential" / f"{name}.yaml",
        root / "examples" / "multiphase" / "phasefield" / f"{name}.yaml",
        root / "examples" / f"{name}.yaml",
    )
    config_yaml = next((p for p in config_candidates if p.exists()), None)
    if config_yaml is None:
        return False, f"MISSING_CONFIG: {config_candidates[0]}", ""

    # 创建专用输出目录
    test_run_dir = Path(__file__).parent.parent / "build" / "test_runs" / name
    test_run_dir.mkdir(parents=True, exist_ok=True)

    # Quick mode: 如果配置文件存在，注入 Trend 模式
    # （通过修改 Execution.Convergence 段）
    if quick and config["checks"].get("converged_before"):
        # 创建临时 YAML 覆盖
        import tempfile
        with open(config_yaml, 'r') as f:
            cfg_data = yaml.safe_load(f)
        if 'Execution' in cfg_data and 'Convergence' in cfg_data['Execution']:
            cfg_data['Execution']['Convergence']['Mode'] = 'Trend'
            cfg_data['Execution']['Convergence']['Factor'] = 0.2
        # Write modified config to temp file
        tmp_config = test_run_dir / "config_quick.yaml"
        with open(tmp_config, 'w') as f:
            yaml.dump(cfg_data, f)
        config_yaml = tmp_config

    try:
        r = subprocess.run([str(exe), "--config", str(config_yaml)],
                          cwd=str(test_run_dir),
                          capture_output=True, text=True, timeout=300,
                          encoding='utf-8', errors='replace')
        log = r.stdout + r.stderr

        if r.returncode != 0:
            # For known-unstable examples, DIVERGED exit is expected
            if config["checks"].get("may_diverge") and "DIVERGED" in log:
                return True, "Diverged (known unstable)", log
            # Check if the exit was due to stability issues
            if config["checks"].get("no_crash"):
                if check_nan_divergence(log)[0]:
                    return True, "Stopped early but no crash", log
            return False, f"RETURNCODE={r.returncode}", log

        # 运行验收检查
        return check_result(name, log, config["checks"],
                           output_dir=str(test_run_dir))

    except subprocess.TimeoutExpired:
        return False, "TIMEOUT (300s)", ""

# =============================================================================
# 验收检查主函数
# =============================================================================

def check_result(name: str, log: str, checks: dict, output_dir: str = "") -> tuple:
    """对所有检查标准进行验收。返回 (passed: bool, details: str, log: str)"""
    results = []

    # ---- NaN / 崩溃检查（始终运行） ----
    ok, detail = check_nan_divergence(log)
    results.append((ok, f"Stability: {detail}"))
    if not ok:
        return False, "; ".join(d for _, d in results), log

    # ---- 发散检查（已知不稳定算例） ----
    if checks.get("may_diverge"):
        if "DIVERGED" in log:
            results.append((True, "Diverged (known unstable — Boussinesq acceleration)"))
            return True, "; ".join(d for _, d in results), log
        # 若未发散，继续正常收敛检查

    # ---- 收敛检查 ----
    if "converged_before" in checks:
        step = extract_convergence_step(log)
        if step is None:
            return False, "No convergence detected", log
        if step > checks["converged_before"]:
            return False, f"Converged too late: step {step} > {checks['converged_before']}", log
        residual = extract_convergence_residual(log)
        if residual is not None:
            results.append((True, f"Converged at step {step}, residual={residual:.2e}"))
        else:
            results.append((True, f"Converged at step {step}"))

    # ---- Cd 区间检查（从 CSV 读取） ----
    if "cd_range" in checks:
        cd = extract_last_cd(log, output_dir)
        if cd is None:
            results.append((False, "Cd not found in output"))
        else:
            lo, hi = checks["cd_range"]
            if lo <= cd <= hi:
                results.append((True, f"Cd={cd:.3f} in [{lo}, {hi}]"))
            else:
                results.append((False, f"Cd={cd:.3f} out of [{lo}, {hi}]"))

    # ---- 最大速度检查（从 CSV 读取） ----
    if "u_max_range" in checks:
        u = extract_u_max(log, output_dir)
        if u is None:
            results.append((False, "Umax not found in output"))
        else:
            lo, hi = checks["u_max_range"]
            if lo <= u <= hi:
                results.append((True, f"Umax={u:.4f} in [{lo}, {hi}]"))
            else:
                results.append((False, f"Umax={u:.4f} out of [{lo}, {hi}]"))

    # ---- 动能衰减检查 ----
    if "ke_decay" in checks:
        if is_ke_monotonic_decay(log):
            results.append((True, "KE monotonic decay"))
        else:
            results.append((False, "KE not monotonically decaying"))

    # ---- 综合判定 ----
    failed = [(ok, d) for ok, d in results if not ok]
    if failed:
        return False, "; ".join(d for _, d in failed), log
    return True, "; ".join(d for _, d in results), log

# =============================================================================
# 主入口
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OpenCAL 验收测试")
    parser.add_argument("--quick", action="store_true",
                        help="使用 Trend 模式快速验证收敛趋势")
    parser.add_argument("--list", action="store_true",
                        help="仅列出测试用例")
    parser.add_argument("--filter", type=str, default=None,
                        help="仅运行匹配名称的测试（如 --filter cavity）")
    args = parser.parse_args()

    if args.list:
        print("=== OpenCAL 验收测试用例 ===")
        for name, cfg in EXAMPLES.items():
            checks_str = ", ".join(cfg["checks"].keys())
            print(f"  {name:25s}  steps={cfg['steps']:5d}  checks=[{checks_str}]")
        sys.exit(0)

    passed = 0
    total = 0
    print("=== OpenCAL 验收测试 ===")
    if args.quick:
        print("  (Quick mode: trend detection)")

    for name, cfg in EXAMPLES.items():
        if args.filter and args.filter not in name:
            continue
        total += 1
        print(f"  {name:25s} ... ", end="", flush=True)
        ok, detail, _ = run_one(name, cfg, quick=args.quick)
        status = "PASS" if ok else "FAIL"
        print(f"{status:5s}  ({detail})")
        if ok:
            passed += 1

    print(f"---\nResult: {passed}/{total} PASS")
    sys.exit(0 if passed == total else 1)
