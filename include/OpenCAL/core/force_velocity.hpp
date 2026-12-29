#pragma once
// ============================================================================
//  force_velocity.hpp — half-force physical velocity, defined once
// ============================================================================
//
//  A node stores the momentum velocity u = sum_i c_i f_i / rho.  Under a body
//  force F the velocity seen by equilibrium and by observers is
//
//      u_phys = u + F / (2 rho)
//
//  The PDF macro view, the moment macro view and the representation-layer
//  adapters all derive from this single definition so they cannot drift apart.
//  A non-positive density carries no meaningful force, so its velocity is left
//  unchanged instead of producing an infinity that would propagate through the
//  update.

#include <OpenCAL/core/types.hpp>

namespace opencal::core
{

    /// Physical velocity for a state of dimension D.  Host and device callable,
    /// allocates nothing and touches only scalars and flat arrays.
    template <int D>
    OPENCAL_HOST_DEV inline void effective_velocity_d(real_t rho, const real_t u[],
                                                      const real_t force[], real_t u_phys[])
    {
        const real_t inv2rho = rho > real_t(0) ? real_t(0.5) / rho : real_t(0);
        for (int d = 0; d < D; ++d)
            u_phys[d] = u[d] + force[d] * inv2rho;
    }

    /// Lattice-typed form: the dimension comes from the lattice descriptor.
    template <class Lattice>
    OPENCAL_HOST_DEV inline void effective_velocity(real_t rho, const real_t u[],
                                                    const real_t force[], real_t u_phys[])
    {
        effective_velocity_d<Lattice::D>(rho, u, force, u_phys);
    }

} // namespace opencal::core
