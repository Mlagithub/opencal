#pragma once
// ============================================================================
//  central_moment_collision.hpp — central-moment relaxation in closed form
// ============================================================================
//
//  The diagonal components are projected onto the trace-free part before
//  relaxation; the shear components relax exactly like BGK.  Force terms are
//  not part of this rule; the moment kernel applies body forces through the
//  equilibrium shift.
//
//  Paper Eqs. 21-23 and App. C.

#include <OpenCAL/dynamics/collision/moment/common.hpp>

namespace opencal::dynamics::moment {

template <class Lattice, class MacroT, class PiT, class SgsModel, bool HasSgs>
struct CentralMomentCollision
{
    static constexpr int dim = Lattice::D;
    using view_t = opencal::representation::moment::MomentView<dim, MacroT, PiT>;
    using layout = opencal::representation::moment::MomentLayout<dim>;
    using real_t = core::real_t;

    CentralMomentCollision(real_t omega, SgsModel sgs,
                           core::span<const std::uint8_t> solid)
        : omega_(omega), sgs_(std::move(sgs)), solid_(solid) {}

    static constexpr const char *name() { return "CentralMoment"; }

    void prepare(const view_t &cur,
                 real_t *pi_post,
                 real_t *omega_eff,
                 backend::BackendKind backend) const
    {
        detail::fill_relaxation_rates<HasSgs, Lattice>(
            cur, solid_, omega_, sgs_, omega_eff, backend);

        const core::Index count = cur.num_nodes();
        auto relax_node = [&](core::Index n) {
            const real_t relax = real_t(1) - omega_eff[n];
            const core::Index base = n * layout::n_pi;

            if constexpr (dim == 2) {
                // pi: xx, xy, yy.  A traceless Pi makes this identical to BGK.
                const real_t xx = cur.pi(n, 0);
                const real_t yy = cur.pi(n, 2);
                pi_post[base + 0] = real_t(0.5) * relax * (xx - yy);
                pi_post[base + 1] = relax * cur.pi(n, 1);
                pi_post[base + 2] = -pi_post[base + 0];
            } else {
                const real_t third = relax / real_t(3);
                const real_t xx = cur.pi(n, 0);
                const real_t yy = cur.pi(n, 3);
                const real_t zz = cur.pi(n, 5);
                pi_post[base + 0] = third * (real_t(2) * xx - yy - zz);
                pi_post[base + 3] = third * (real_t(2) * yy - xx - zz);
                pi_post[base + 5] = third * (real_t(2) * zz - xx - yy);
                pi_post[base + 1] = relax * cur.pi(n, 1);
                pi_post[base + 2] = relax * cur.pi(n, 2);
                pi_post[base + 4] = relax * cur.pi(n, 4);
            }
        };
        backend::run_range(backend, 0, count, relax_node);
    }

private:
    real_t omega_;
    SgsModel sgs_;
    core::span<const std::uint8_t> solid_;
};

} // namespace opencal::dynamics::moment
