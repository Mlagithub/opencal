#pragma once
// ============================================================================
//  convective_outlet.hpp — advecting outflow for one patch value
// ============================================================================
//
//  The patch value is blended between its own previous state and the streamed
//  donor:
//
//      phi_new = (phi_old + c * phi_donor) / (1 + c),   c = U dt / dx
//
//  Applying the same blend to rho, u and Pi keeps the three moments
//  consistent.  c = 0 degenerates to a frozen patch and c -> inf to a zero
//  gradient, so a single condition spans both limits.

#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/core/types.hpp>

#include <memory>
#include <vector>

namespace opencal::boundaries::moment
{

    template <int D, class MacroT = core::real_t, class PiT = core::real_t>
    class ConvectiveOutlet final : public IMomentBoundary<D, MacroT, PiT>
    {
    public:
        using base_t = IMomentBoundary<D, MacroT, PiT>;
        using context_t = typename base_t::context_t;
        using layout = opencal::representation::moment::MomentLayout<D>;

        explicit ConvectiveOutlet(const BoundarySpec &spec)
            : patch_(spec.patch), coefficient_(spec.coefficient) {}

        const char *name() const override { return "ConvectiveOutlet"; }

        void post_stream(context_t &ctx) override
        {
            const core::real_t c = coefficient_;
            const core::real_t inv = core::real_t(1) / (core::real_t(1) + c);

            for (const PatchNode &p : patch_)
            {
                if (!p.has_donor)
                    continue;

                const core::Index n = p.node;
                const core::Index donor = p.donor;

                ctx.nxt.set_rho(
                    n, (ctx.cur.rho(n) + c * ctx.nxt.rho(donor)) * inv);
                for (int d = 0; d < D; ++d)
                    ctx.nxt.set_u(
                        n, d, (ctx.cur.u(n, d) + c * ctx.nxt.u(donor, d)) * inv);
                for (int k = 0; k < layout::n_pi; ++k)
                    ctx.nxt.set_pi(
                        n, k, (ctx.cur.pi(n, k) + c * ctx.nxt.pi(donor, k)) * inv);
            }
        }

        static std::unique_ptr<base_t> make(const BoundarySpec &spec)
        {
            return std::make_unique<ConvectiveOutlet>(spec);
        }

    private:
        std::vector<PatchNode> patch_;
        core::real_t coefficient_;
    };

} // namespace opencal::boundaries::moment
