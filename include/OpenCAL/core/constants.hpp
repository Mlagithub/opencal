#pragma once

namespace opencal::core
{

    /// LBM incompressible flow reference density (ρ₀)
    inline constexpr double RHO_0 = 1.0;

    /// Numerical stability lower bound for relaxation time (τ > 0.5 guarantees positive viscosity)
    inline constexpr double TAU_MIN = 0.5;

    /// Recommended characteristic lattice velocity (Ma < 0.1 for incompressible approximation)
    inline constexpr double DEFAULT_U_LBM = 0.05;

    /// Speed of sound upper bound (= 1/√3); Mach number must not exceed this ceiling
    inline constexpr double MAX_U_LBM = 0.5773502691896258;

} // namespace opencal::core
