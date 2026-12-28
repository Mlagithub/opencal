#pragma once
// ============================================================================
//  macroscopic.hpp — 宏观量计算 (compute_rho, compute_velocity,
//                     DefaultMacroCompute, compute_and_write_macro_zcs)
// ============================================================================
//
//  compute_rho / compute_velocity:
//    Generic free functions using PdfAccessor callables.
//
//  DefaultMacroCompute<Lattice>:
//    Mixin base providing the standard LBM macro computation (ρ = Σf_i,
//    u = j/ρ, half-force correction written to MacroView) as the default
//    implementation of compute_and_write_macro. All CollisionOp leaf nodes
//    inherit this. Combinators override for scalar / ZCS modes.
//
//  compute_and_write_macro_zcs<Lattice>:
//    Shared ZCS consistent-conservative macro compute. Reads ρ from
//    MacroView (set by PhaseFieldCoupling), computes momentum j = Σc_i f_i,
//    writes u = j/ρ (no half-force correction) and u_phy = u + F/(2ρ).
//    Used by LiftToMomentSpace (PhaseMrtTransform).

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/channel.hpp>
#include <OpenCAL/dynamics/rules/force_rule.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

namespace opencal::dynamics
{

    // ============================================================================
    //  compute_rho / compute_velocity — generic callable-based free functions
    // ============================================================================

    /**
     * @brief Computes macroscopic density from distribution functions.
     */
    template <typename Lattice, typename PdfAccessor>
    inline core::real_t compute_rho(const PdfAccessor &f)
    {
        core::real_t rho = 0.0;
        for (int i = 0; i < Lattice::Q; ++i)
        {
            rho += f(i);
        }
        return rho;
    }

    /**
     * @brief Computes macroscopic velocity from distribution functions.
     */
    template <typename Lattice, typename PdfAccessor>
    inline core::Vector<core::real_t, Lattice::D> compute_velocity(const PdfAccessor &f,
                                                                   core::real_t rho)
    {
        core::Vector<core::real_t, Lattice::D> j;

        for (int i = 0; i < Lattice::Q; ++i)
        {
            core::real_t fi = f(i);
            for (int d = 0; d < Lattice::D; ++d)
            {
                j[d] += fi * static_cast<core::real_t>(Lattice::c[i][d]);
            }
        }

        j.scale(1.0 / rho);
        return j;
    }

    // ============================================================================
    //  DefaultMacroCompute — standard LBM macro computation (mixin base)
    // ============================================================================

    template <typename Lattice> struct DefaultMacroCompute
    {
        static constexpr int Q = Lattice::Q;
        static constexpr int D = Lattice::D;

        /// Standard LBM: ρ = Σf_i, u = j/ρ, half-force correction written to MacroView.
        OPENCAL_HOST_DEV void compute_and_write_macro(
            const core::real_t f_in[], core::Index idx,
            [[maybe_unused]] const ChannelStorage *extra, core::real_t &rho, core::real_t u[],
            opencal::representation::pdf::MacroView &macro,
            const core::Vector<core::real_t, Lattice::D> &force) const
        {
            // (1) ρ = Σ f_i
            rho = core::real_t(0);
#pragma unroll
            for (int i = 0; i < Q; ++i)
            {
                rho += f_in[i];
            }

            // (2) Momentum j = Σ c_i f_i, then u = j / ρ
            core::real_t j[D] = {};
#pragma unroll
            for (int i = 0; i < Q; ++i)
            {
                core::real_t fi = f_in[i];
#pragma unroll
                for (int d = 0; d < D; ++d)
                {
                    j[d] += fi * static_cast<core::real_t>(Lattice::c_at(i, d));
                }
            }
            core::real_t inv_rho = core::real_t(1) / rho;
#pragma unroll
            for (int d = 0; d < D; ++d)
            {
                u[d] = j[d] * inv_rho;
            }

            // (3) Write to MacroView with the half-force velocity.  The raw u
            // stays the momentum velocity the collision operator expects.
            core::real_t u_phys[D];
            core::real_t force_arr[D];
#pragma unroll
            for (int d = 0; d < D; ++d)
                force_arr[d] = force[d];
            rules::macro_velocity<Lattice>(rho, u, force_arr, u_phys);
            macro.rho(idx) = rho;
            macro.ux(idx) = u_phys[0];
            if constexpr (D >= 2)
            {
                macro.uy(idx) = u_phys[1];
            }
            if constexpr (D >= 3)
            {
                macro.uz(idx) = u_phys[2];
            }
        }
    };

    // ============================================================================
    //  compute_and_write_macro_zcs — shared ZCS macro compute
    // ============================================================================
    //
    //  ZCS consistent-conservative fluid:
    //    - rho = macro.rho(idx)  (already set by PhaseFieldCoupling)
    //    - j = Σ c_i f_in_i       (ZCS first moment is still momentum)
    //    - u = j / rho             (raw momentum velocity, NO half-force correction)
    //    - Write u_phy = u + F/(2ρ) to MacroView (for diagnostics)
    //
    //  IMPORTANT: u[] output must NOT include half-force correction.
    //  A Guo source scheme adds τ·F/ρ on top — if u[] already contains F/(2ρ),
    //  that velocity shift would double-apply the force, producing O(1/ρ²)
    //  velocity explosion at low densities.

    template <typename Lattice>
    OPENCAL_HOST_DEV inline void compute_and_write_macro_zcs(
        const core::real_t f_in[], core::Index idx, core::real_t &rho, core::real_t u[],
        opencal::representation::pdf::MacroView &macro,
        const core::Vector<core::real_t, Lattice::D> &force)
    {
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;

        // (1) rho = ρ(φ) — already set by PhaseFieldCoupling
        rho = macro.rho(idx);

        // (2) momentum j = Σ c_i f_i
        core::real_t j[D] = {};
        for (int i = 0; i < Q; ++i)
        {
            core::real_t fi = f_in[i];
            for (int d = 0; d < D; ++d)
            {
                j[d] += fi * static_cast<core::real_t>(Lattice::c_at(i, d));
            }
        }

        // (3) u = j / rho  (raw momentum velocity, no half-force correction)
        core::real_t inv_rho = core::real_t(1) / rho;
        for (int d = 0; d < D; ++d)
        {
            u[d] = j[d] * inv_rho;
        }

        // (4) Write physical velocity (with half-force correction) to MacroView
        core::real_t u_phys[D];
        core::real_t force_arr[D];
        for (int d = 0; d < D; ++d)
            force_arr[d] = force[d];
        rules::macro_velocity<Lattice>(rho, u, force_arr, u_phys);
        macro.ux(idx) = u_phys[0];
        if constexpr (D >= 2)
        {
            macro.uy(idx) = u_phys[1];
        }
        if constexpr (D >= 3)
        {
            macro.uz(idx) = u_phys[2];
        }
    }

} // namespace opencal::dynamics
