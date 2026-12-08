#pragma once
// ============================================================================
//  bgk_collision.hpp — moment-space BGK relaxation
// ============================================================================
//
//  Pi relaxes toward zero at a single rate.  The policy is a plain value type:
//  the registry wraps it in MomentCollisionOperator, so no inheritance is
//  involved in selecting a collision rule.

#include <OpenCAL/dynamics/collision/moment/common.hpp>

namespace opencal::dynamics::moment {

template <class Lattice, class MacroT, class PiT, class SgsModel, bool HasSgs>
struct BgkCollision
{
    static constexpr int dim = Lattice::D;
    using view_t = opencal::representation::moment::MomentView<dim, MacroT, PiT>;
    using layout = opencal::representation::moment::MomentLayout<dim>;
    using real_t = core::real_t;

    BgkCollision(real_t omega, SgsModel sgs,
                 core::span<const std::uint8_t> solid)
        : omega_(omega), sgs_(std::move(sgs)), solid_(solid) {}

    static constexpr const char *name() { return "BGK"; }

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
            for (int c = 0; c < layout::n_pi; ++c)
                pi_post[base + c] = relax * cur.pi(n, c);
        };
        backend::run_range(backend, 0, count, relax_node);
    }

private:
    real_t omega_;
    SgsModel sgs_;
    core::span<const std::uint8_t> solid_;
};

} // namespace opencal::dynamics::moment
