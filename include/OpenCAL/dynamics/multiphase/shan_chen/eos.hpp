#pragma once

#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/core/types.hpp>

#include <cmath>

#define OPENCAL_EOS_HD OPENCAL_HOST_DEVICE
#include <algorithm>

namespace opencal::dynamics::multiphase
{

    /**
     * @brief Equations of state (EOS) for Shan-Chen multiphase LBM.
     *
     * Each EOS provides:
     *   - pressure(ρ) → p(ρ)      : thermodynamic pressure
     *   - psi(ρ)     → ψ(ρ)       : pseudopotential / effective density
     *   - dp_drho(ρ) → dp/dρ      : derivative for speed of sound
     *
     * The pseudopotential ψ is related to the EOS by:
     *   ψ(ρ) = sqrt(2 (p - ρ·cs²) / (G · cs²))
     *
     * where G is the Shan-Chen interaction strength.
     *
     * All EOS use lattice units (cs² = 1/3).
     */

    // =============================================================================
    // Shan-Chen (Original)
    // =============================================================================

    /**
     * @brief Original Shan-Chen pseudopotential (Shan & Chen 1993).
     *
     *   ψ(ρ) = ρ₀ · (1 − exp(−ρ/ρ₀))
     *
     * This is the simplest multiphase model. Phase separation occurs
     * when G < G_crit (negative G for attraction).
     *
     * Reference: Shan & Chen (1993), Phys. Rev. E 47, 1815.
     */
    struct ShanChenEOS
    {
        static constexpr core::real_t cs_sq = 1.0 / 3.0;

        core::real_t rho0; ///< reference density (typically 1.0)

        explicit ShanChenEOS(core::real_t r0 = 1.0) : rho0(r0)
        {
        }

        OPENCAL_EOS_HD core::real_t psi(core::real_t rho) const
        {
            return rho0 * (1.0 - std::exp(-rho / rho0));
        }

        OPENCAL_EOS_HD core::real_t pressure(core::real_t rho) const
        {
            core::real_t p_ideal = rho * cs_sq;
            // Effective EOS from the pseudopotential
            return p_ideal;
        }

        OPENCAL_EOS_HD core::real_t dp_drho(core::real_t /*rho*/) const
        {
            return cs_sq;
        }
    };

    // =============================================================================
    // Carnahan-Starling
    // =============================================================================

    /**
     * @brief Carnahan-Starling equation of state.
     *
     *   p = ρ·R·T · (1 + η + η² − η³) / (1 − η)³  −  a·ρ²
     *
     * where η = b·ρ/4 is the reduced density, a controls attraction,
     * b controls the excluded volume.
     *
     * In lattice units (R·T = 1/3, a = 1/4, b = 4):
     * The critical point is at ρ_c ≈ 0.13 in lattice units.
     *
     * Reference: Yuan & Schaefer (2006), Phys. Fluids 18, 042101.
     */
    struct CarnahanStarlingEOS
    {
        core::real_t a;  ///< attraction parameter
        core::real_t b;  ///< excluded volume parameter
        core::real_t RT; ///< R·T product (lattice: 1/3)

        explicit CarnahanStarlingEOS(core::real_t a_ = 1.0, core::real_t b_ = 4.0,
                                     core::real_t RT_ = 1.0 / 3.0)
            : a(a_), b(b_), RT(RT_)
        {
        }

        OPENCAL_EOS_HD core::real_t pressure(core::real_t rho) const
        {
            core::real_t eta = b * rho / 4.0;
            if (eta >= 1.0)
                eta = 0.999; // clamp below close-packing
            core::real_t eta_c = 1.0 - eta;
            core::real_t p_hs =
                rho * RT * (1.0 + eta + eta * eta - eta * eta * eta) / (eta_c * eta_c * eta_c);
            return p_hs - a * rho * rho;
        }

        OPENCAL_EOS_HD core::real_t psi(core::real_t rho, core::real_t G) const
        {
            core::real_t p = pressure(rho);
            core::real_t diff = 2.0 * (p - rho * cs_sq());
            if (diff <= 0.0)
                return 0.0;
            return std::sqrt(diff / (G * cs_sq()));
        }

        static constexpr core::real_t cs_sq()
        {
            return 1.0 / 3.0;
        }

        OPENCAL_EOS_HD core::real_t dp_drho(core::real_t rho) const
        {
            // Numerical derivative for simplicity
            core::real_t dr = 0.001;
            return (pressure(rho + dr) - pressure(rho - dr)) / (2.0 * dr);
        }
    };

    // =============================================================================
    // van der Waals
    // =============================================================================

    /**
     * @brief van der Waals equation of state.
     *
     *   p = ρ·R·T / (1 − b·ρ) − a·ρ²
     *
     * Critical point:
     *   ρ_c = 1/(3b), T_c = 8a/(27Rb), p_c = a/(27b²)
     *
     * In lattice units, set T < T_c (= 0.037) for phase separation.
     * Typical: a = 9/49, b = 2/21, T = 0.85·T_c
     *
     * Reference: van der Waals (1873).
     */
    struct VanDerWaalsEOS
    {
        core::real_t a;  ///< attraction parameter
        core::real_t b;  ///< excluded volume
        core::real_t RT; ///< R·T

        explicit VanDerWaalsEOS(core::real_t a_ = 9.0 / 49.0, core::real_t b_ = 2.0 / 21.0,
                                core::real_t RT_ = 1.0 / 3.0)
            : a(a_), b(b_), RT(RT_)
        {
        }

        OPENCAL_EOS_HD core::real_t pressure(core::real_t rho) const
        {
            core::real_t denom = 1.0 - b * rho;
            if (denom <= 0.0)
                return 0.0;
            return rho * RT / denom - a * rho * rho;
        }

        OPENCAL_EOS_HD core::real_t psi(core::real_t rho, core::real_t G) const
        {
            core::real_t p = pressure(rho);
            core::real_t diff = 2.0 * (p - rho * cs_sq());
            if (diff <= 0.0)
                return 0.0;
            return std::sqrt(diff / (G * cs_sq()));
        }

        static constexpr core::real_t cs_sq()
        {
            return 1.0 / 3.0;
        }

        core::real_t T_c() const
        {
            return 8.0 * a / (27.0 * RT * b);
        }
    };

    // =============================================================================
    // Peng-Robinson
    // =============================================================================

    /**
     * @brief Peng-Robinson equation of state (for realistic fluids).
     *
     *   p = ρ·R·T / (1 − b·ρ) − a·α(T)·ρ² / (1 + 2b·ρ − b²·ρ²)
     *
     * where α(T) = [1 + κ(1 − √(T/T_c))]²,
     * κ = 0.37464 + 1.54226·ω − 0.26992·ω² (acentric factor ω).
     *
     * Reference: Peng & Robinson (1976), Ind. Eng. Chem. Fundam. 15, 59.
     */
    struct PengRobinsonEOS
    {
        core::real_t a;     ///< attraction parameter
        core::real_t b;     ///< co-volume
        core::real_t RT;    ///< R·T
        core::real_t omega; ///< acentric factor

        explicit PengRobinsonEOS(core::real_t a_ = 2.0 / 49.0, core::real_t b_ = 2.0 / 21.0,
                                 core::real_t RT_ = 1.0 / 3.0, core::real_t omega_ = 0.344)
            : a(a_), b(b_), RT(RT_), omega(omega_)
        {
        }

        OPENCAL_EOS_HD core::real_t alpha_T() const
        {
            // Simplified: use a fixed reduced temperature
            core::real_t kappa = 0.37464 + 1.54226 * omega - 0.26992 * omega * omega;
            core::real_t Tr = RT / (a / (0.45724 * b)); // approximate T/T_c
            core::real_t clamped_Tr = Tr > core::real_t(0.01) ? Tr : core::real_t(0.01);
            core::real_t sqrt_Tr = std::sqrt(clamped_Tr);
            core::real_t val = 1.0 + kappa * (1.0 - sqrt_Tr);
            return val * val;
        }

        OPENCAL_EOS_HD core::real_t pressure(core::real_t rho) const
        {
            core::real_t denom = 1.0 - b * rho;
            if (denom <= 0.0)
                return 0.0;
            core::real_t alpha = alpha_T();
            core::real_t p_rep = rho * RT / denom;
            core::real_t p_att = a * alpha * rho * rho / (1.0 + 2.0 * b * rho - b * b * rho * rho);
            return p_rep - p_att;
        }

        OPENCAL_EOS_HD core::real_t psi(core::real_t rho, core::real_t G) const
        {
            core::real_t p = pressure(rho);
            core::real_t diff = 2.0 * (p - rho * cs_sq());
            if (diff <= 0.0)
                return 0.0;
            return std::sqrt(diff / (G * cs_sq()));
        }

        static constexpr core::real_t cs_sq()
        {
            return 1.0 / 3.0;
        }
    };

#undef OPENCAL_EOS_HD

} // namespace opencal::dynamics::multiphase
