#pragma once
// ============================================================================
//  bgk_relax_op.hpp — Shared BGK relaxation operator (CPU + GPU)
// ============================================================================
//
//  Phase 1: __host__ __device__ functor — one implementation for both backends.
//  Default-constructible for GPU kernel template compatibility.
//  Reads parameters from d_params (DeviceBgkParams*).

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/backend/gpu_dynamics.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>

namespace opencal::dynamics::relaxation {

template <typename Lattice>
struct BgkRelaxOp {
    OPENCAL_HOST_DEV void operator()(
        const core::real_t f_in[],
        core::real_t rho,
        const core::real_t u[],
        const void* d_params,
        core::real_t f_out[]) const
    {
        const auto* p = static_cast<const backend::DeviceBgkParams*>(d_params);
        core::real_t omega = p->omega;
        #pragma unroll
        for (int i = 0; i < Lattice::Q; ++i) {
            core::real_t feq = opencal::dynamics::compute_feq<Lattice>(i, rho, u);
            f_out[i] = f_in[i] - omega * (f_in[i] - feq);
        }
    }
};

} // namespace opencal::dynamics::relaxation
