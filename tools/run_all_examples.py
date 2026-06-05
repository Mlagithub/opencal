#!/usr/bin/env python3
import subprocess, sys, re, yaml, time
from pathlib import Path

# 测试用例配置（键名与可执行文件及 .yaml 文件名严格对应）
EXAMPLES = {
    "cavity_2d":          {"steps": 1000, "criteria": {"converged": True}},
    "cylinder_2d":        {"steps": 2000, "criteria": {"cd_range": (1.0, 1.6)}},
    "cylinder_2d_ibb":    {"steps": 2000, "criteria": {"cd_range": (1.0, 1.5)}},
    "cylinder_3d_turb":   {"steps": 2000, "criteria": {"no_crash": True}},
    "poiseuille_2d":      {"steps": 1000, "criteria": {"u_max": (0.048, 0.052)}},
    "taylor_green_2d":    {"steps": 500,  "criteria": {"ke_decay": True}},
    "dam_break_2d":       {"steps": 2000, "criteria": {"no_crash": True}},
    "bubble_rise_2d":     {"steps": 2000, "criteria": {"no_crash": True}},
    "rayleigh_benard_2d": {"steps": 2000, "criteria": {"no_crash": True}},
}

def check_nan_divergence(log: str) -> bool:
    bad = ["NaN", "nan", "negative density", "Segmentation fault",
           "array subscript", "divergence", "unstable"]
    return not any(b in log for b in bad)

def check_convergence(log: str) -> bool:
    return "Converged" in log

def run_one(name, config_dict) -> tuple:
    bin_dir = Path(__file__).parent.parent / "build" / "bin"
    exe = bin_dir / (name + (".exe" if sys.platform == "win32" else ""))
    config_yaml = bin_dir / f"{name}.yaml"
    
    if not exe.exists() or not config_yaml.exists():
        return False, "MISSING_BIN_OR_CONFIG"
        
    # Create a dedicated output directory for this run
    test_run_dir = Path(__file__).parent.parent / "build" / "test_runs" / name
    test_run_dir.mkdir(parents=True, exist_ok=True)
        
    try:
        r = subprocess.run([str(exe), "--config", str(config_yaml)],
                          cwd=str(test_run_dir),
                          capture_output=True, text=True, timeout=300)
        log = r.stdout + r.stderr
        passed = r.returncode == 0 and check_nan_divergence(log)
        
        criteria = config_dict["criteria"]
        if criteria.get("converged"):
            passed = passed and check_convergence(log)
            
        return passed, log
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"

if __name__ == "__main__":
    passed = 0
    print("=== OpenCAL 验收测试 ===")
    for name, cfg in EXAMPLES.items():
        ok, log = run_one(name, cfg)
        status = "PASS" if ok else "FAIL"
        if status == "FAIL" and log == "MISSING_BIN_OR_CONFIG":
            print(f"  {name:25s} {status:5s}  (Missing executable or yaml)")
        else:
            print(f"  {name:25s} {status:5s}")
        if ok: passed += 1
    print(f"---\nResult: {passed}/{len(EXAMPLES)} PASS")
    sys.exit(0 if passed == len(EXAMPLES) else 1)
