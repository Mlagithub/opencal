#!/usr/bin/env python3
"""
Post-processing and validation for 3D cylinder LES at Re=3900.

Reads force_coefficients.csv, kinetic_energy.csv, enstrophy.csv,
strouhal.csv, and time-averaged field CSVs produced by the simulation.
Compares against literature benchmarks and generates a validation report.

Usage:
    python validate_cylinder.py <output_dir> [--report validation_report.md]

Literature references:
    Norberg (2003)  — Cd vs Re compilation (JFS 19, 2003)
    Parnaudeau et al. (2008) — LES + experiment at Re=3900 (PoF 20)
    Ong & Wallace (1996) — Hot-wire measurements of Re=3900 cylinder wake (Exp Fluids 20)
"""

import argparse
import csv
import statistics
import sys
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple

# ═══════════════════════════════════════════════════════════════════════════
# Literature benchmarks
# ═══════════════════════════════════════════════════════════════════════════

# Norberg (2003) — experimental compilation
LITERATURE = {
    "Cd_mean":  (0.98, 0.05),     # (target, tolerance)
    "St":       (0.208, 0.005),
    "Cl_rms":   (0.15, 0.10),     # wide range in literature
    "Lr_over_D": (1.5, 0.2),
}

# Parnaudeau et al. (2008) — wake velocity profiles at x/D stations
# (x/D, y/D): U/U_inf  — approximate values read from plots
PARNAUDEAU_PROFILES = {
    # x/D = 1.06
    "x1.06": [
        (-1.5, 0.95), (-1.0, 0.52), (-0.5, -0.10), (0.0, -0.20),
        (0.5, -0.10), (1.0, 0.52),  (1.5, 0.95),
    ],
    # x/D = 1.54
    "x1.54": [
        (-1.5, 0.97), (-1.0, 0.62), (-0.5, 0.20), (0.0, -0.05),
        (0.5, 0.20),  (1.0, 0.62),  (1.5, 0.97),
    ],
    # x/D = 2.02
    "x2.02": [
        (-1.5, 0.98), (-1.0, 0.70), (-0.5, 0.35), (0.0, 0.10),
        (0.5, 0.35),  (1.0, 0.70),  (1.5, 0.98),
    ],
}


# ═══════════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════════

def load_csv(path: str) -> List[Dict]:
    """Load a CSV file as list of dicts."""
    if not Path(path).exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def load_time_avg_field(prefix: str, field: str) -> Optional[dict]:
    """
    Load a time-averaged field CSV (mean_velocity, reynolds_stress, mean_density).
    Returns a dict with x,y,z and field values.
    """
    mapping = {
        "mean_velocity":   f"{prefix}mean_velocity.csv",
        "reynolds_stress": f"{prefix}reynolds_stress.csv",
        "mean_density":    f"{prefix}mean_density.csv",
    }
    path = mapping.get(field)
    if not path or not Path(path).exists():
        return None
    return load_csv(path)


# ═══════════════════════════════════════════════════════════════════════════
# Statistics extraction
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class ForceStats:
    cd_mean: float = 0.0
    cd_rms: float = 0.0
    cd_std: float = 0.0
    cl_rms: float = 0.0
    cl_std: float = 0.0
    cs_mean: float = 0.0
    cd_series: List[float] = None
    cl_series: List[float] = None
    step_series: List[int] = None
    n_samples: int = 0
    transient_cut: int = 0

    def __post_init__(self):
        self.cd_series = self.cd_series or []
        self.cl_series = self.cl_series or []
        self.step_series = self.step_series or []


def compute_force_stats(force_data: List[Dict],
                        skip_transient_ratio: float = 0.25) -> ForceStats:
    """
    Compute force statistics from ForceCoefficients CSV.
    Skips the first `skip_transient_ratio` fraction of samples as transient.
    """
    if not force_data:
        return ForceStats()

    steps = [int(r["Step"]) for r in force_data]
    cd    = [float(r["Cd"]) for r in force_data]
    cl    = [float(r["Cl"]) for r in force_data]
    cs    = [float(r.get("Cs", 0)) for r in force_data]

    # Determine transient cutoff
    n_total = len(steps)
    cut_idx = int(n_total * skip_transient_ratio)
    if cut_idx >= n_total:
        cut_idx = n_total // 2

    cd_stat = cd[cut_idx:]
    cl_stat = cl[cut_idx:]
    cs_stat = cs[cut_idx:]

    if not cd_stat:
        return ForceStats(transient_cut=steps[cut_idx] if cut_idx < n_total else 0)

    return ForceStats(
        cd_mean = statistics.mean(cd_stat),
        cd_rms  = (sum(x**2 for x in cd_stat) / len(cd_stat)) ** 0.5,
        cd_std  = statistics.stdev(cd_stat) if len(cd_stat) > 1 else 0.0,
        cl_rms  = (sum(x**2 for x in cl_stat) / len(cl_stat)) ** 0.5,
        cl_std  = statistics.stdev(cl_stat) if len(cl_stat) > 1 else 0.0,
        cs_mean = statistics.mean(cs_stat) if cs_stat else 0.0,
        cd_series = cd_stat,
        cl_series = cl_stat,
        step_series = steps[cut_idx:],
        n_samples = len(cd_stat),
        transient_cut = steps[cut_idx] if cut_idx < n_total else 0,
    )


def compute_strouhal(st_data: List[Dict]) -> float:
    """Extract Strouhal number from StrouhalNumber CSV."""
    if not st_data:
        return 0.0
    vals = [float(r.get("Strouhal", 0)) for r in st_data]
    # Use the last 25% of samples (converged)
    cut = len(vals) // 4 * 3
    if cut >= len(vals):
        cut = len(vals) // 2
    return statistics.mean(vals[cut:]) if vals[cut:] else 0.0


def compute_energy_convergence(energy_data: List[Dict]) -> Optional[float]:
    """Compute sigma(E)/mean(E) from kinetic energy time series."""
    if len(energy_data) < 10:
        return None
    E = [float(r.get("KineticEnergy", 0)) for r in energy_data]
    mean_E = statistics.mean(E)
    if mean_E == 0:
        return None
    std_E = statistics.stdev(E)
    return std_E / mean_E


# ═══════════════════════════════════════════════════════════════════════════
# Validation checks
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class ValidationResult:
    metric: str
    computed: float
    target: float
    tolerance: float
    passed: bool


def check_metric(name: str, computed: float,
                 target: float, tolerance: float) -> ValidationResult:
    passed = abs(computed - target) <= tolerance
    return ValidationResult(name, computed, target, tolerance, passed)


def validate_all(fs: ForceStats, st: float,
                 Lr_over_D: Optional[float] = None) -> List[ValidationResult]:
    """Run all validation checks against literature."""
    results = []
    results.append(check_metric("Cd_mean", fs.cd_mean,
                                *LITERATURE["Cd_mean"]))
    results.append(check_metric("St", st,
                                *LITERATURE["St"]))
    results.append(check_metric("Cl_rms", fs.cl_rms,
                                *LITERATURE["Cl_rms"]))
    if Lr_over_D is not None:
        results.append(check_metric("Lr/D", Lr_over_D,
                                    *LITERATURE["Lr_over_D"]))
    return results


# ═══════════════════════════════════════════════════════════════════════════
# Report generation
# ═══════════════════════════════════════════════════════════════════════════

def generate_report(fs: ForceStats, st: float, E_conv: Optional[float],
                    results: List[ValidationResult],
                    output_dir: str) -> str:
    """Generate a markdown validation report."""
    lines = []
    lines.append(f"# Re=3900 Cylinder LES Validation Report")
    lines.append(f"")
    lines.append(f"**Data source:** `{output_dir}`  ")
    lines.append(f"**Statistical samples:** {fs.n_samples} (after step {fs.transient_cut})  ")
    lines.append(f"")

    lines.append(f"## 1. Global Quantities")
    lines.append(f"")
    lines.append(f"| Quantity | Computed | Target | Tolerance | Status |")
    lines.append(f"|----------|----------|--------|-----------|--------|")
    for r in results:
        status = "✅ PASS" if r.passed else "❌ FAIL"
        lines.append(f"| {r.metric} | {r.computed:.4f} | {r.target:.3f} ± {r.tolerance:.3f} | {r.tolerance:.3f} | {status} |")
    lines.append(f"")

    lines.append(f"## 2. Force Statistics")
    lines.append(f"")
    lines.append(f"| Statistic | Value |")
    lines.append(f"|-----------|-------|")
    lines.append(f"| Cd (mean) | {fs.cd_mean:.4f} |")
    lines.append(f"| Cd (rms)  | {fs.cd_rms:.4f} |")
    lines.append(f"| Cd (std)  | {fs.cd_std:.4f} |")
    lines.append(f"| Cl (rms)  | {fs.cl_rms:.4f} |")
    lines.append(f"| Cs (mean) | {fs.cs_mean:.4f} |")
    lines.append(f"| Strouhal  | {st:.4f} |")
    lines.append(f"| Samples   | {fs.n_samples} |")
    lines.append(f"")

    if E_conv is not None:
        lines.append(f"## 3. Convergence")
        lines.append(f"")
        lines.append(f"σ(E)/⟨E⟩ = {E_conv:.6f}")
        lines.append(f"")

    lines.append(f"## 4. Temporal Evolution")
    lines.append(f"")
    lines.append(f"_(Plot Cd and Cl vs step — requires matplotlib)_")
    lines.append(f"")

    n_pass = sum(1 for r in results if r.passed)
    n_total = len(results)
    lines.append(f"## 5. Summary")
    lines.append(f"")
    lines.append(f"**{n_pass}/{n_total} checks passed.**")
    lines.append(f"")

    if n_pass < n_total:
        lines.append(f"### Recommendations")
        lines.append(f"")
        for r in results:
            if not r.passed:
                delta = r.computed - r.target
                direction = "high" if delta > 0 else "low"
                lines.append(f"- **{r.metric}** is {direction} "
                           f"(computed {r.computed:.4f}, target {r.target:.3f}±{r.tolerance:.3f}).")
                if r.metric == "Cd_mean":
                    lines.append(f"  - Try adjusting WALE Cw (currently 0.35). "
                               f"Higher Cw → less dissipation → lower Cd.")
                    lines.append(f"  - Check grid resolution (higher res → better Cd).")
                elif r.metric == "St":
                    lines.append(f"  - Check separation point. Later separation → lower St.")
                elif r.metric == "Cl_rms":
                    lines.append(f"  - Check spanwise decorrelation (Lz/D ≥ π).")
        lines.append(f"")

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Validate 3D cylinder LES results against literature")
    parser.add_argument("output_dir",
                        help="Simulation output directory "
                             "(contains force_coefficients.csv etc.)")
    parser.add_argument("--report", default=None,
                        help="Write markdown report to this file")
    parser.add_argument("--skip-transient", type=float, default=0.25,
                        help="Fraction of samples to skip as transient (default: 0.25)")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip matplotlib plots")
    args = parser.parse_args()

    output_dir = args.output_dir
    if not Path(output_dir).is_dir():
        print(f"ERROR: '{output_dir}' is not a directory.", file=sys.stderr)
        sys.exit(1)

    # Locate CSV files
    force_csv = os.path.join(output_dir, "force_coefficients.csv")
    st_csv    = os.path.join(output_dir, "strouhal.csv")
    energy_csv = os.path.join(output_dir, "kinetic_energy.csv")
    time_avg_prefix = os.path.join(output_dir, "time_avg", "stats_")

    # ── Load data ──
    print(f"Loading data from {output_dir}...")
    force_data  = load_csv(force_csv)
    st_data     = load_csv(st_csv)
    energy_data = load_csv(energy_csv)

    if not force_data:
        print(f"WARNING: No force_coefficients.csv found in {output_dir}.")
        print(f"         Cd/Cl validation will be skipped.")

    # ── Compute statistics ──
    fs = compute_force_stats(force_data, args.skip_transient)
    st = compute_strouhal(st_data)
    E_conv = compute_energy_convergence(energy_data)

    print(f"\n{'='*60}")
    print(f"Re=3900 Cylinder LES — Validation Summary")
    print(f"{'='*60}")
    print(f"  Samples (post-transient): {fs.n_samples}")
    print(f"  Cd_mean = {fs.cd_mean:.4f}  (target: {LITERATURE['Cd_mean'][0]:.3f} ± {LITERATURE['Cd_mean'][1]:.3f})")
    print(f"  Cd_rms  = {fs.cd_rms:.4f}")
    print(f"  Cl_rms  = {fs.cl_rms:.4f}  (target: {LITERATURE['Cl_rms'][0]:.3f} ± {LITERATURE['Cl_rms'][1]:.3f})")
    print(f"  St      = {st:.4f}  (target: {LITERATURE['St'][0]:.3f} ± {LITERATURE['St'][1]:.3f})")
    if E_conv is not None:
        print(f"  σ(E)/⟨E⟩ = {E_conv:.6f}")
    print(f"{'='*60}")

    # ── Validate ──
    results = validate_all(fs, st)
    print(f"\nValidation checks:")
    for r in results:
        status = "✅ PASS" if r.passed else "❌ FAIL"
        print(f"  {status}  {r.metric}: {r.computed:.4f} "
              f"(target {r.target:.3f} ± {r.tolerance:.3f})")

    # ── Load time-averaged field ──
    vel_data = load_time_avg_field(time_avg_prefix, "mean_velocity")
    if vel_data:
        print(f"\nTime-averaged field: {len(vel_data)} nodes loaded.")
    else:
        print(f"\nNo time-averaged field found (run more steps with "
              f"TimeAveragedField observer).")

    # ── Generate report ──
    report_md = generate_report(fs, st, E_conv, results, output_dir)
    report_path = args.report or os.path.join(output_dir, "validation_report.md")
    with open(report_path, "w") as f:
        f.write(report_md)
    print(f"\nValidation report written to: {report_path}")

    # ── Optional plots ──
    if not args.no_plot and fs.cd_series:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

            ax1 = axes[0]
            ax1.plot(fs.step_series, fs.cd_series, 'b-', alpha=0.7, linewidth=0.5)
            ax1.axhline(y=fs.cd_mean, color='r', linestyle='--',
                        label=f'Cd_mean = {fs.cd_mean:.3f}')
            ax1.set_ylabel('Cd')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            ax2 = axes[1]
            ax2.plot(fs.step_series, fs.cl_series, 'r-', alpha=0.7, linewidth=0.5)
            ax2.set_xlabel('Step')
            ax2.set_ylabel('Cl')
            ax2.grid(True, alpha=0.3)

            fig.suptitle(f'Re=3900 Cylinder LES — Force Coefficients')
            plot_path = os.path.join(output_dir, "force_history.png")
            fig.savefig(plot_path, dpi=150, bbox_inches='tight')
            print(f"Plot saved to: {plot_path}")
            plt.close(fig)
        except ImportError:
            print("(matplotlib not available — skipping plots)")
        except Exception as e:
            print(f"(Plot error: {e})")

    # ── Exit code ──
    n_pass = sum(1 for r in results if r.passed)
    if n_pass < len(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
