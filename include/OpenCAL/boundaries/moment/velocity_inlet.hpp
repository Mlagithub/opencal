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
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#include <array>
#include <cmath>
#include <cstdint>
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
            : patch_(spec.patch), rho_(spec.rho), velocity_(spec.velocity),
              node_velocity_(spec.node_velocity), ramp_steps_(spec.ramp_steps)
        {
        }

        const char *name() const override
        {
            return "VelocityInlet";
        }

        void post_stream(context_t &ctx) override
        {
            const core::real_t ramp = ramped_fraction(ctx.step);
            for (std::size_t i = 0; i < patch_.size(); ++i)
            {
                const PatchNode &p = patch_[i];
                const std::array<core::real_t, 3> &base =
                    node_velocity_.empty() ? velocity_ : node_velocity_[i];
                ctx.nxt.set_rho(p.node, rho_);
                for (int d = 0; d < D; ++d)
                    ctx.nxt.set_u(p.node, d, base[d] * ramp);
                for (int c = 0; c < layout::n_pi; ++c)
                    ctx.nxt.set_pi(p.node, c, core::real_t(0));
            }
        }

        static std::unique_ptr<base_t> make(const BoundarySpec &spec)
        {
            return std::make_unique<VelocityInlet>(spec);
        }

      private:
        /// 余弦斜坡：两端一阶导为零，阶跃入口不再激起进出口之间的驻波。
        core::real_t ramped_fraction(std::uint64_t step) const
        {
            if (ramp_steps_ <= 0)
                return core::real_t(1);
            const auto limit = static_cast<std::uint64_t>(ramp_steps_);
            if (step >= limit)
                return core::real_t(1);
            const auto s = static_cast<core::real_t>(step) / static_cast<core::real_t>(limit);
            return core::real_t(0.5) *
                   (core::real_t(1) - std::cos(core::real_t(3.14159265358979323846) * s));
        }

        std::vector<PatchNode> patch_;
        core::real_t rho_;
        std::array<core::real_t, 3> velocity_;
        std::vector<std::array<core::real_t, 3>> node_velocity_;
        /// 0 表示入口速度不爬升。
        int ramp_steps_ = 0;
    };

} // namespace opencal::boundaries::moment
