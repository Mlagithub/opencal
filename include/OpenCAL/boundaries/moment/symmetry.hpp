#pragma once
// ============================================================================
//  symmetry.hpp — free-slip mirror plane
// ============================================================================
//
//  The patch is a ghost layer mirrored across the plane normal to `axis`.  A
//  mirror flips the normal velocity and every Pi component with exactly one
//  normal index, which is the sign change of the second moment under
//  reflection; tangential parts are copied unchanged.

#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/core/types.hpp>

#include <memory>
#include <vector>

namespace opencal::boundaries::moment
{

    template <int D, class MacroT = core::real_t, class PiT = core::real_t>
    class Symmetry final : public IMomentBoundary<D, MacroT, PiT>
    {
    public:
        using base_t = IMomentBoundary<D, MacroT, PiT>;
        using context_t = typename base_t::context_t;

        explicit Symmetry(const BoundarySpec &spec)
            : patch_(spec.patch), axis_(spec.axis) {}

        const char *name() const override { return "Symmetry"; }

        int axis() const { return axis_; }

        void post_stream(context_t &ctx) override
        {
            for (const PatchNode &p : patch_)
            {
                if (!p.has_donor)
                    continue;

                const core::Index n = p.node;
                const core::Index donor = p.donor;

                ctx.nxt.set_rho(n, ctx.nxt.rho(donor));
                for (int d = 0; d < D; ++d)
                {
                    const core::real_t u = ctx.nxt.u(donor, d);
                    ctx.nxt.set_u(n, d, d == axis_ ? -u : u);
                }
                for (int i = 0; i < D; ++i)
                    for (int j = i; j < D; ++j)
                    {
                        const core::real_t sign =
                            (i == axis_ ? -1 : 1) * (j == axis_ ? -1 : 1);
                        ctx.nxt.set_pi(n, i, j,
                                       sign * ctx.nxt.pi(donor, i, j));
                    }
            }
        }

        static std::unique_ptr<base_t> make(const BoundarySpec &spec)
        {
            return std::make_unique<Symmetry>(spec);
        }

    private:
        std::vector<PatchNode> patch_;
        int axis_;
    };

} // namespace opencal::boundaries::moment
