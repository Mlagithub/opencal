#pragma once
// ============================================================================
//  zero_gradient.hpp — copy the neighbour value onto the outlet patch
// ============================================================================
//
//  A zero gradient outflow lets rho, u and Pi leave unchanged across the
//  boundary, so the patch takes the already streamed value of its donor.  The
//  donor must be an interior node, i.e. it was written earlier in the same
//  step.

#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#include <memory>
#include <vector>

namespace opencal::boundaries::moment
{

    template <int D, class MacroT = core::real_t, class PiT = core::real_t>
    class ZeroGradientOutlet final : public IMomentBoundary<D, MacroT, PiT>
    {
      public:
        using base_t = IMomentBoundary<D, MacroT, PiT>;
        using context_t = typename base_t::context_t;
        using layout = opencal::representation::moment::MomentLayout<D>;

        explicit ZeroGradientOutlet(const BoundarySpec &spec) : patch_(spec.patch)
        {
        }

        const char *name() const override
        {
            return "ZeroGradientOutlet";
        }

        void post_stream(context_t &ctx) override
        {
            for (const PatchNode &p : patch_)
            {
                if (!p.has_donor)
                    continue;

                const core::Index donor = p.donor;
                ctx.nxt.set_rho(p.node, ctx.nxt.rho(donor));
                for (int d = 0; d < D; ++d)
                    ctx.nxt.set_u(p.node, d, ctx.nxt.u(donor, d));
                for (int c = 0; c < layout::n_pi; ++c)
                    ctx.nxt.set_pi(p.node, c, ctx.nxt.pi(donor, c));
            }
        }

        static std::unique_ptr<base_t> make(const BoundarySpec &spec)
        {
            return std::make_unique<ZeroGradientOutlet>(spec);
        }

      private:
        std::vector<PatchNode> patch_;
    };

} // namespace opencal::boundaries::moment
