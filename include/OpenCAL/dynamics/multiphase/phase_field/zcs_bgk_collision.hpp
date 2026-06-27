#pragma once
// ============================================================================
//  zcs_bgk_collision.hpp — ZCS BGK collision operator (leaf node)
// ============================================================================
//
//  Reference: Zhan, Chai, Shi (2022), arXiv:2111.00847v1
//
//  This collision operator uses the ZCS equilibrium distribution (Eq 178-183)
//  with decoupled pressure alpha_i(p) and momentum correction m^(phiC).u.
//
//  The BGK collision step is:
//    g_out = g_in - omega (g_in - g^eq)                                  (Eq 173)
//
//  The force source term F_i (Eq 186-187) is applied separately via
//  the AddForce combinator wrapping ZcsForce.
//
//  Pressure is computed from the pre-collision distribution:
//    p = c_s^2/(1-omega_0) [sum_{i!=0} g_i + (1/2+H) u.grad_rho + s_0]  (Eq 328)
//
//  With all unspecified relaxation parameters = 1: H = 0, dt = 1.
//  Hence the coefficient is 1/2, NOT tau.
//
//  IMPORTANT: compute_pressure reconstructs the physical velocity j/rho
//  from the pre-collision PDF, rather than using the u_eff passed by
//  AddSource (which includes the half-force correction). The pressure
//  formula Eq. (328) is derived for the physical velocity, not u_eff.
//
//  Usage:
//    using ZcsFluid = AddForce<ZcsBgkCollision<D2Q9>,
//                              ZcsForce<D2Q9>, D2Q9>;
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>
#include <OpenCAL/dynamics/bgk_param_interface.hpp>
#include <OpenCAL/dynamics/extra_data_view.hpp>
#include <OpenCAL/dynamics/extra_data_handles.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/zcs_equilibrium.hpp>

namespace opencal::dynamics {

template <typename Lattice>
struct ZcsBgkCollision : BgkParamInterface<ZcsBgkCollision<Lattice>, Lattice> {
    using Base = BgkParamInterface<ZcsBgkCollision<Lattice>, Lattice>;
    using param_type = typename Base::param_type;
    using Base::get_tau;
    using Base::get_omega;
    using Base::get_body_force;
    using Base::get_shear_tau;
    using Base::modify_shear_params;
    using Base::make_device_params;
    using Base::make_default_params;

    static constexpr int Q = Lattice::Q;
    static constexpr int D = Lattice::D;

    static constexpr bool has_force       = false;
    static constexpr bool has_sgs         = false;
    static constexpr bool has_multiphase  = false;
    static constexpr bool moment_space    = false;
    static constexpr SgsVariant sgs_variant       = SgsVariant::None;
    static constexpr ForceVariant force_variant   = ForceVariant::None;

    core::real_t omega;

    OPENCAL_HOST_DEV ZcsBgkCollision() : omega(core::real_t(2.0)) {}
    explicit OPENCAL_HOST_DEV ZcsBgkCollision(core::real_t omega_) : omega(omega_) {}

    // -- Core collision (8-parameter unified signature) --
    OPENCAL_HOST_DEV void operator()(
        const core::real_t f_in[],
        core::real_t rho,
        const core::real_t u[],
        [[maybe_unused]] const core::real_t force[],
        const void* d_params,
        core::real_t f_out[],
        [[maybe_unused]] core::Index idx = 0,
        [[maybe_unused]] const ExtraDataView* extra = nullptr) const
    {
        core::real_t omega_eff = omega;
        core::real_t tau_eff = core::real_t(1) / omega;
        if (d_params != nullptr) {
            omega_eff = static_cast<const param_type*>(d_params)->omega;
            tau_eff   = static_cast<const param_type*>(d_params)->tau;
        }

        // -- Resolve m^(phiC) from ExtraDataView --
        core::real_t m_phi_c[D] = {};
        if (extra) {
            #pragma unroll
            for (int d = 0; d < D; ++d) {
                const core::real_t* ptr = extra->scalar_in_ptr(
                    extra_handles::M_PHI_C + d);
                if (ptr) m_phi_c[d] = ptr[idx];
            }
        }

        // -- Compute pressure from pre-collision distribution --
        core::real_t p = compute_pressure(f_in, rho, u, m_phi_c, tau_eff, extra, idx);

        // -- BGK collision with ZCS equilibrium --
        // Note: the equilibrium uses u_eff (velocity + half-force correction)
        // as required by the Guo velocity-shift scheme. The pressure formula
        // uses the physical velocity (reconstructed inside compute_pressure).
        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            core::real_t geq = ZcsEquilibrium<Lattice>::compute(
                i, rho, p, u, m_phi_c);
            f_out[i] = f_in[i] - omega_eff * (f_in[i] - geq);
        }
    }

private:
    /// Compute pressure from pre-collision distribution using ZCS formula.
    ///
    /// Zhan, Chai, Shi (2022) Eq. (328) with Remark 3 ("second way"):
    ///   p = c_s^2/(1-omega_0) [sum_{i!=0} g_i + (1/2+H)dt u.grad_rho + s_0(phi,u)]
    ///
    /// With all unspecified relaxation parameters = 1:
    ///   H = (s_g^2 - s_g^0) / (9 s_g^0 s_g^2) = 0
    ///   dt = 1
    ///   => coefficient = 1/2
    ///
    /// The function reconstructs the PHYSICAL velocity j/rho from the
    /// pre-collision PDF rather than using the u_eff parameter (which
    /// includes the half-force correction from AddSource). Using u_eff
    /// would add a spurious (F/rho).grad_rho contribution to the pressure.
    OPENCAL_HOST_DEV static core::real_t compute_pressure(
        const core::real_t f_in[], core::real_t rho,
        [[maybe_unused]] const core::real_t u_eff[],
        const core::real_t m_phi_c[],
        [[maybe_unused]] core::real_t tau,
        const ExtraDataView* extra, core::Index idx)
    {
        core::real_t cs2 = Lattice::cs_sq;
        core::real_t w0 = Lattice::w_at(0);

        // sum_{i!=0} f_in[i]
        core::real_t sum_nonzero = 0;
        #pragma unroll
        for (int i = 1; i < Q; ++i) sum_nonzero += f_in[i];

        // -- Reconstruct physical velocity j/rho from pre-collision PDF --
        // u_eff = u + 0.5*F/rho contains the half-force correction;
        // the pressure formula Eq. (328) requires the physical velocity.
        core::real_t u_phys[D] = {};
        {
            core::real_t j[D] = {};
            #pragma unroll
            for (int i = 0; i < Q; ++i) {
                core::real_t fi = f_in[i];
                #pragma unroll
                for (int d = 0; d < D; ++d) {
                    j[d] += fi * static_cast<core::real_t>(Lattice::c_at(i, d));
                }
            }
            core::real_t inv_rho = core::real_t(1) / rho;
            #pragma unroll
            for (int d = 0; d < D; ++d) {
                u_phys[d] = j[d] * inv_rho;
            }
        }

        // u_phys . grad_rho from ExtraDataView
        core::real_t u_dot_grad_rho = 0;
        if (extra) {
            core::real_t grad_rho[D] = {};
            #pragma unroll
            for (int d = 0; d < D; ++d) {
                const core::real_t* ptr = extra->scalar_in_ptr(
                    extra_handles::GRAD_RHO + d);
                if (ptr) grad_rho[d] = ptr[idx];
            }
            #pragma unroll
            for (int d = 0; d < D; ++d) {
                u_dot_grad_rho += u_phys[d] * grad_rho[d];
            }
        }

        // s_0(phi,u) = -omega_0 (rho|u|^2 + m^(phiC).u) / (2 c_s^2)
        // Evaluated at PHYSICAL velocity u_phys.
        core::real_t s0 = ZcsEquilibrium<Lattice>::s0_term(rho, u_phys, m_phi_c);

        // Coefficient: (1/2 + H)dt = 1/2  (H=0, dt=1)
        core::real_t half_plus_H = core::real_t(0.5);
        core::real_t bracket = sum_nonzero + half_plus_H * u_dot_grad_rho + s0;
        return cs2 / (core::real_t(1) - w0) * bracket;
    }
};

} // namespace opencal::dynamics
