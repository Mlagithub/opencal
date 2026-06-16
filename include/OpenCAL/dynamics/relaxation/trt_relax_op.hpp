#pragma once
// ============================================================================
//  trt_relax_op.hpp — Shared TRT relaxation operator (CPU + GPU)
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>

namespace opencal::dynamics::relaxation {

template <typename Lattice>
struct TrtRelaxOp {
    OPENCAL_HOST_DEV void operator()(
        const core::real_t f_in[],
        core::real_t rho,
        const core::real_t u[],
        const void* d_params,
        core::real_t f_out[]) const
    {
        const auto* p = static_cast<const backend::DeviceTrtParams*>(d_params);
        core::real_t omega_plus  = p->omega_plus;
        core::real_t omega_minus = p->omega_minus;

        #pragma unroll
        for (int i = 0; i < Lattice::Q; ++i) {
            int o = Lattice::opp_at(i);
            core::real_t f_plus  = core::real_t(0.5) * (f_in[i] + f_in[o]);
            core::real_t f_minus = core::real_t(0.5) * (f_in[i] - f_in[o]);
            core::real_t feq_plus  = core::real_t(0.5) * (opencal::dynamics::compute_feq<Lattice>(i, rho, u)
                                                       + opencal::dynamics::compute_feq<Lattice>(o, rho, u));
            core::real_t feq_minus = core::real_t(0.5) * (opencal::dynamics::compute_feq<Lattice>(i, rho, u)
                                                       - opencal::dynamics::compute_feq<Lattice>(o, rho, u));
            f_out[i] = f_in[i]
                     - omega_plus  * (f_plus  - feq_plus)
                     - omega_minus * (f_minus - feq_minus);
        }
    }
};

} // namespace opencal::dynamics::relaxation
