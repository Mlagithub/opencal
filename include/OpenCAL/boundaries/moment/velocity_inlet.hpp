#pragma once
// ============================================================================
//  velocity_inlet.hpp — prescribed density and velocity on a patch
// ============================================================================
//
//  The condition overwrites the whole state of each patch node.  Pi is reset
//  because an inflow carries fluid with no memory of the non-equilibrium
//  stress behind it; reusing a stale Pi would inject an artificial stress at
//  the inlet.

#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/core/types.hpp>

#include <array>
#include <memory>
#include <vector>

namespace opencal::boundaries::moment
{

    template <int D, class MacroT = core::real_t, class PiT = core::real_t>
    class VelocityInlet final : public IMomentBoundary<D, MacroT, PiT>
    {
    public:
        using base_t = IMomentBoundary<D, MacroT, PiT>;
        using context_t = typename base_t::context_t;
        using layout = opencal::representation::moment::MomentLayout<D>;

        explicit VelocityInlet(const BoundarySpec &spec)
            : patch_(spec.patch), rho_(spec.rho), velocity_(spec.velocity) {}

        const char *name() const override { return "VelocityInlet"; }

        void post_stream(context_t &ctx) override
        {
            for (const PatchNode &p : patch_)
            {
                ctx.nxt.set_rho(p.node, rho_);
                for (int d = 0; d < D; ++d)
                    ctx.nxt.set_u(p.node, d, velocity_[d]);
                for (int c = 0; c < layout::n_pi; ++c)
                    ctx.nxt.set_pi(p.node, c, core::real_t(0));
            }
        }

        static std::unique_ptr<base_t> make(const BoundarySpec &spec)
        {
            return std::make_unique<VelocityInlet>(spec);
        }

    private:
        std::vector<PatchNode> patch_;
        core::real_t rho_;
        std::array<core::real_t, 3> velocity_;
    };

} // namespace opencal::boundaries::moment
