#pragma once
// ============================================================================
//  pressure_outlet.hpp — fix the density on an outlet patch
// ============================================================================
//
//  In moment space a prescribed density with free velocity and stress is
//  exactly: rho = rho_target while u and Pi follow the streamed donor.  The
//  donor must already hold its next-layer value, so the write belongs to the
//  post-stream stage; pinning rho without touching momentum or stress is what
//  gives an open outlet a density reference without reflecting waves.

#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#include <memory>
#include <stdexcept>
#include <vector>

namespace opencal::boundaries::moment
{

    template <int D, class MacroT = core::real_t, class PiT = core::real_t>
    class PressureOutlet final : public IMomentBoundary<D, MacroT, PiT>
    {
      public:
        using base_t = IMomentBoundary<D, MacroT, PiT>;
        using context_t = typename base_t::context_t;
        using layout = opencal::representation::moment::MomentLayout<D>;

        explicit PressureOutlet(const BoundarySpec &spec)
            : patch_(spec.patch), rho_target_(spec.rho)
        {
            // Assembly already rejects a non-positive target, but the registry
            // can be constructed directly; a non-positive density here would
            // inject an unphysical state instead of failing at the source.
            if (!(rho_target_ > core::real_t(0)))
                throw std::invalid_argument("PressureOutlet: target density must be positive");
        }

        const char *name() const override
        {
            return "PressureOutlet";
        }

        void post_stream(context_t &ctx) override
        {
            for (const PatchNode &p : patch_)
            {
                if (!p.has_donor)
                    continue;

                const core::Index donor = p.donor;
                ctx.nxt.set_rho(p.node, rho_target_);
                for (int d = 0; d < D; ++d)
                    ctx.nxt.set_u(p.node, d, ctx.nxt.u(donor, d));
                for (int c = 0; c < layout::n_pi; ++c)
                    ctx.nxt.set_pi(p.node, c, ctx.nxt.pi(donor, c));
            }
        }

        static std::unique_ptr<base_t> make(const BoundarySpec &spec)
        {
            return std::make_unique<PressureOutlet>(spec);
        }

      private:
        std::vector<PatchNode> patch_;
        core::real_t rho_target_;
    };

} // namespace opencal::boundaries::moment
