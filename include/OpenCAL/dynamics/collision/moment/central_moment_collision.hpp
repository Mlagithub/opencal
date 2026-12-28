#pragma once
// ============================================================================
//  central_moment_collision.hpp — central-moment relaxation policy
// ============================================================================
//
//  The policy gathers the non-equilibrium second moment of a node into the
//  compact symmetric layout, applies the central-moment rule and writes the
//  relaxed tensor back for the gather stage.  Body forces are not part of the
//  rule; the kernel adds the source moments separately.

#include <OpenCAL/dynamics/collision/moment/common.hpp>
#include <OpenCAL/dynamics/rules/central_moment_rule.hpp>

namespace opencal::dynamics::moment
{

    template <class Lattice, class MacroT, class PiT, class SgsModel, bool HasSgs>
    struct CentralMomentCollision
    {
        static constexpr int dim = Lattice::D;
        using view_t = opencal::representation::moment::MomentView<dim, MacroT, PiT>;
        using layout = opencal::representation::moment::MomentLayout<dim>;
        using real_t = core::real_t;

        CentralMomentCollision(real_t omega, SgsModel sgs, core::span<const std::uint8_t> solid)
            : omega_(omega), sgs_(std::move(sgs)), solid_(solid)
        {
        }

        static constexpr const char *name()
        {
            return "CentralMoment";
        }

        void prepare(const view_t &cur, real_t *pi_post, core::Index pi_stride, real_t *omega_eff,
                     BackendKind backend,
                     const MaterialPropertyTable *material_properties = nullptr,
                     const std::int16_t *material_ids = nullptr) const
        {
            detail::fill_relaxation_rates<HasSgs, Lattice>(
                cur, solid_, omega_, sgs_, omega_eff, backend, material_properties, material_ids);

            const core::Index count = cur.num_nodes();
            auto relax_node = [&](core::Index n)
            {
                real_t pi[layout::n_pi];
                for (int c = 0; c < layout::n_pi; ++c)
                    pi[c] = cur.pi(n, c);
                real_t relaxed[layout::n_pi];
                rules::central_moment::relax_pi<Lattice>(pi, omega_eff[n], relaxed);
                detail::store_pi_post(pi_post, pi_stride, n, relaxed);
            };
            backend::run_range(backend, 0, count, relax_node);
        }

      private:
        real_t omega_;
        SgsModel sgs_;
        core::span<const std::uint8_t> solid_;
    };

} // namespace opencal::dynamics::moment
