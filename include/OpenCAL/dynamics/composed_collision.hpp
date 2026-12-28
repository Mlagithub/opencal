#pragma once

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/channel.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>
#include <OpenCAL/dynamics/physics_config.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <configweave/config.h>

#include <array>
#include <cstdint>

namespace opencal::dynamics
{

    /**
     * @brief Node-local collision policy over PDF storage.
     *
     * Holds configuration and the collision combinator only. Neighbor access,
     * force accumulation and buffer swaps belong to the streaming scheme.
     *
     * The type is used as a compile-time policy rather than through virtual
     * dispatch: gather_then_collapse needs the static force_variant to select its
     * stability path, and per-node virtual calls would add overhead to the hot
     * loop without buying anything.
     */
    template <typename Lattice, typename CollisionOp> class ComposedCollision
    {
      public:
        using CollisionType = CollisionOp;
        using ParamType = typename CollisionOp::param_type;

        static constexpr ForceVariant force_variant = CollisionOp::force_variant;

        ComposedCollision() = delete;

        explicit ComposedCollision(core::real_t omega) : omega_(omega), collision_(omega)
        {
        }

        void compute_and_write_macro(const core::real_t f_in[], core::Index idx,
                                     const ChannelStorage *extra, core::real_t &rho_r,
                                     core::real_t u[],
                                     opencal::representation::pdf::MacroView &macro,
                                     const core::Vector<core::real_t, Lattice::D> &force) const
        {
            collision_.compute_and_write_macro(f_in, idx, extra, rho_r, u, macro, force);
        }

        std::array<core::real_t, Lattice::Q> relax(
            const std::array<core::real_t, Lattice::Q> &f_in, core::real_t rho,
            const core::Vector<core::real_t, Lattice::D> &u,
            const core::Vector<core::real_t, Lattice::D> &force, core::Index idx = 0,
            const ChannelStorage *extra = nullptr) const
        {
            return relax_with_omega(f_in, rho, u, force, idx, extra, omega_);
        }

        std::array<core::real_t, Lattice::Q> relax_with_omega(
            const std::array<core::real_t, Lattice::Q> &f_in, core::real_t rho,
            const core::Vector<core::real_t, Lattice::D> &u,
            const core::Vector<core::real_t, Lattice::D> &force, core::Index idx,
            const ChannelStorage *extra, core::real_t omega) const
        {
            std::array<core::real_t, Lattice::Q> f_out{};

            ParamType params = CollisionType::make_device_params(omega, body_force_);

            core::real_t u_eff[Lattice::D];
            for (int d = 0; d < Lattice::D; ++d)
                u_eff[d] = u[d];

            collision_(f_in.data(), rho, u_eff, force.data_ptr(), &params, f_out.data(), idx,
                       extra);
            return f_out;
        }

        core::real_t base_omega() const noexcept
        {
            return omega_;
        }

        void configure(const cfg::View &cfg)
        {
            if (auto v = cfg.lookup("BodyForce"))
            {
                auto arr = v->array_view();
                if (arr)
                {
                    for (size_t j = 0; j < arr->size() && j < 3; ++j)
                    {
                        auto child = v->at(j);
                        if (child)
                        {
                            auto val = child->get_number();
                            if (val)
                                body_force_[j] = static_cast<core::real_t>(*val);
                        }
                    }
                }
            }
            if constexpr (CollisionOp::has_sgs)
            {
                if constexpr (CollisionOp::sgs_variant == SgsVariant::Smagorinsky)
                {
                    // Only an explicit key overrides the coefficient; an absent
                    // key keeps whatever the model was constructed with (which is
                    // the shared default unless the caller chose otherwise).
                    if (auto cs = cfg.lookup("SmagorinskyCs"))
                    {
                        if (auto value = cs->get_number())
                            collision_.sgs_model.set_Cs(static_cast<core::real_t>(*value));
                    }
                }
                else if constexpr (CollisionOp::sgs_variant == SgsVariant::Wale)
                {
                    if (auto cw = cfg.lookup("WaleCw"))
                    {
                        if (auto value = cw->get_number())
                            collision_.sgs_model.set_Cw(static_cast<core::real_t>(*value));
                    }
                }
            }
        }

        core::Vector<core::real_t, 3> body_force() const
        {
            return {body_force_[0], body_force_[1], body_force_[2]};
        }

        CollisionOp &collision()
        {
            return collision_;
        }
        const CollisionOp &collision() const
        {
            return collision_;
        }

        ParamType device_params() const
        {
            return CollisionType::make_device_params(omega_, body_force_);
        }

#ifdef OPENCAL_ENABLE_CUDA
        bool device_params_dirty() const
        {
            return params_dirty_;
        }
        void clear_device_params_dirty()
        {
            params_dirty_ = false;
        }
#endif

      private:
        core::real_t omega_;
        CollisionOp collision_;
        core::Vector<core::real_t, 3> body_force_{};
#ifdef OPENCAL_ENABLE_CUDA
        mutable bool params_dirty_ = false;
#endif
    };

} // namespace opencal::dynamics
