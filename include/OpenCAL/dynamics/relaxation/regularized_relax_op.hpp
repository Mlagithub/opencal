#pragma once
// ============================================================================
//  regularized_relax_op.hpp — Shared Regularized relaxation operator (CPU + GPU)
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>

namespace opencal::dynamics::relaxation {

template <typename Lattice>
struct RegularizedRelaxOp {
    OPENCAL_HOST_DEV void operator()(
        const core::real_t f_in[],
        core::real_t rho,
        const core::real_t u[],
        const void* d_params,
        core::real_t f_out[]) const
    {
        const auto* p = static_cast<const backend::DeviceRegularizedParams*>(d_params);
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;
        constexpr core::real_t cs_sq = Lattice::cs_sq;
        constexpr core::real_t inv_cs4 = core::real_t(1.0) / (cs_sq * cs_sq);
        core::real_t omega = p->omega;

        core::real_t feq[Q];
        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            feq[i] = opencal::dynamics::compute_feq<Lattice>(i, rho, u);
        }

        core::real_t Pi[3][3] = {};
        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            core::real_t f_neq = f_in[i] - feq[i];
            #pragma unroll
            for (int a = 0; a < D; ++a) {
                core::real_t ca = static_cast<core::real_t>(Lattice::c_at(i, a));
                #pragma unroll
                for (int b = 0; b < D; ++b) {
                    Pi[a][b] += ca * static_cast<core::real_t>(Lattice::c_at(i, b)) * f_neq;
                }
            }
        }

        core::real_t one_minus_omega = core::real_t(1.0) - omega;
        core::real_t scale = core::real_t(0.5) * inv_cs4;

        #pragma unroll
        for (int i = 0; i < Q; ++i) {
            core::real_t sum = 0;
            #pragma unroll
            for (int a = 0; a < D; ++a) {
                core::real_t ca = static_cast<core::real_t>(Lattice::c_at(i, a));
                #pragma unroll
                for (int b = 0; b < D; ++b) {
                    core::real_t Q_ab = ca * static_cast<core::real_t>(Lattice::c_at(i, b));
                    if (a == b) Q_ab -= cs_sq;
                    sum += Q_ab * Pi[a][b];
                }
            }
            core::real_t f_neq = Lattice::w_at(i) * scale * sum;
            f_out[i] = feq[i] + one_minus_omega * f_neq;
        }
    }
};

} // namespace opencal::dynamics::relaxation
