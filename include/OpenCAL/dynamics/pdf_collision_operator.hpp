#pragma once

#include <OpenCAL/backend/executor.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/neighbor_offsets.hpp>
#include <OpenCAL/dynamics/channel.hpp>
#include <OpenCAL/dynamics/material_property.hpp>
#include <OpenCAL/dynamics/pdf_collision_config.hpp>
#include <OpenCAL/dynamics/relaxation/relaxation_kernel.hpp>
#include <OpenCAL/interfaces/ICollisionOperator.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <cstdint>
#include <type_traits>

namespace opencal::dynamics
{

    /**
     * @brief Batch inputs for the PDF collision policy.
     *
     * The scheme owns all of these; passing them per call lets one operator serve
     * any node batch without keeping a back-pointer to the scheme.
     */
    template <typename Lattice> struct PdfCollisionContext
    {
        int parity = 0;
        BackendKind backend = BackendKind::CpuSerial;
        core::Vector<core::real_t, 3> body_force{};
        const domain::ForceView *force_field = nullptr;
        const domain::NeighborOffsets<Lattice> *offsets = nullptr;
        const ChannelStorage *channels = nullptr;
        /// 标志场，用于区分可用邻居与物理面包络（包络没有发送方）。
        const domain::FlagField *flag_field = nullptr;
        /// 按材质编号解析的物性表；为空表示使用碰撞算子的常数松弛率。
        const MaterialPropertyTable *material_properties = nullptr;
        const std::int16_t *material_ids = nullptr;
    };

    /**
     * @brief Fused collide-and-stream for the pull scheme, behind the generic
     *        collision interface.
     *
     * The class keeps the collision policy as a compile-time template, so the node
     * loop has no virtual calls; only the batch entry point is virtual.  A caller
     * that wants a different relaxation rule swaps the operator instead of the
     * scheme.
     */
    template <typename Lattice, typename Collision>
    class PdfCollisionOperator final
        : public core::ICollisionOperator<opencal::representation::pdf::PdfView<Lattice>,
                                          PdfCollisionContext<Lattice>>,
          public IPdfCollisionConfig
    {
      public:
        using view_t = opencal::representation::pdf::PdfView<Lattice>;
        using context_t = PdfCollisionContext<Lattice>;
        using real_t = core::real_t;

        /// The operator owns its policy so a registry can return a type-erased
        /// operator without keeping the concrete policy alive elsewhere.
        PdfCollisionOperator(opencal::representation::pdf::MacroView &macro, Collision collision)
            : macro_(macro), collision_(std::move(collision))
        {
        }

        void relax(view_t view, core::span<const core::Index> nodes,
                   const context_t &context) override
        {
            err_mask_ = 0;
            const auto force_base = context.body_force;

            auto node_force = [&](core::Index idx)
            {
                core::Vector<real_t, Lattice::D> force{};
                if (context.force_field)
                {
                    auto fv = context.force_field->force(idx);
                    for (int d = 0; d < Lattice::D; ++d)
                        force[d] = fv[d];
                }
                for (int d = 0; d < Lattice::D; ++d)
                    force[d] += force_base[d];
                return force;
            };

            if (context.offsets)
            {
                auto run_batch = [&](auto material_tag)
                {
                    constexpr bool with_material = decltype(material_tag)::value;
                    err_mask_ = backend::run_for_each_mask(
                        context.backend, nodes,
                        [&](core::Index idx)
                        {
                            std::uint64_t local = 0;
                            const auto force = node_force(idx);
                            if constexpr (with_material)
                            {
                                relaxation::gather_then_collapse<Lattice>(
                                    view, macro_, idx, context.parity, *context.offsets, collision_,
                                    local, force, context.channels, context.material_properties,
                                    context.material_ids);
                            }
                            else
                            {
                                relaxation::gather_then_collapse<Lattice>(
                                    view, macro_, idx, context.parity, *context.offsets, collision_,
                                    local, force, context.channels);
                            }
                            return local;
                        });
                };
                if (context.material_properties && context.material_ids &&
                    context.material_properties->has_viscosity_override())
                    run_batch(std::true_type{});
                else
                    run_batch(std::false_type{});
            }
            else
            {
                auto run_batch = [&](auto material_tag)
                {
                    constexpr bool with_material = decltype(material_tag)::value;
                    err_mask_ = backend::run_for_each_mask(
                        context.backend, nodes,
                        [&](core::Index idx)
                        {
                            std::uint64_t local = 0;
                            const auto force = node_force(idx);
                            if constexpr (with_material)
                            {
                                relaxation::gather_then_collapse<Lattice>(
                                    view, macro_, idx, context.parity, collision_, local, force,
                                    context.channels, context.flag_field,
                                    context.material_properties, context.material_ids);
                            }
                            else
                            {
                                relaxation::gather_then_collapse<Lattice>(
                                    view, macro_, idx, context.parity, collision_, local, force,
                                    context.channels, context.flag_field);
                            }
                            return local;
                        });
                };
                if (context.material_properties && context.material_ids &&
                    context.material_properties->has_viscosity_override())
                    run_batch(std::true_type{});
                else
                    run_batch(std::false_type{});
            }
        }

        std::uint64_t last_error_mask() const override
        {
            return err_mask_;
        }

        // ── IPdfCollisionConfig ─────────────────────────────────────────────
        void configure(const cfg::View &cfg) override
        {
            if constexpr (requires { collision_.configure(cfg); })
                collision_.configure(cfg);
        }

        core::Vector<core::real_t, 3> body_force() const override
        {
            if constexpr (requires { collision_.body_force(); })
                return collision_.body_force();
            return {};
        }

        void set_body_force(const core::Vector<core::real_t, 3> &force) override
        {
            if constexpr (requires { collision_.set_body_force(force); })
                collision_.set_body_force(force);
        }

        void set_advection_macro_handle(int handle) override
        {
            if constexpr (requires { collision_.collision().set_advection_macro_handle(handle); })
                collision_.collision().set_advection_macro_handle(handle);
        }

        void set_source_mobility(core::real_t mobility) override
        {
            if constexpr (requires { collision_.collision().source_scheme_.M; })
                collision_.collision().source_scheme_.M = mobility;
        }

      private:
        opencal::representation::pdf::MacroView &macro_;
        Collision collision_;
        std::uint64_t err_mask_ = 0;
    };

} // namespace opencal::dynamics
