#pragma once

#include <OpenCAL/backend/executor.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/neighbor_offsets.hpp>
#include <OpenCAL/dynamics/channel.hpp>
#include <OpenCAL/dynamics/collision/pdf/bgk_collision.hpp>
#include <OpenCAL/dynamics/combinator/add_source.hpp>
#include <OpenCAL/dynamics/composed_collision.hpp>
#include <OpenCAL/dynamics/force/guo_force.hpp>
#include <OpenCAL/dynamics/material_property.hpp>
#include <OpenCAL/dynamics/pdf_collision_config.hpp>
#include <OpenCAL/dynamics/relaxation/relaxation_kernel.hpp>
#include <OpenCAL/interfaces/ICollisionOperator.hpp>
#include <OpenCAL/representation/pdf/streaming.hpp>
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

        static constexpr bool is_contiguous_bgk =
            std::is_same_v<Collision, ComposedCollision<Lattice, BgkCollision<Lattice>>> ||
            std::is_same_v<Collision,
                           ComposedCollision<Lattice, AddSource<BgkCollision<Lattice>,
                                                                GuoForce<Lattice>, Lattice>>>;

        bool supports_contiguous_bgk() const noexcept
        {
            return is_contiguous_bgk;
        }

        /// Fuse intra-brick streaming swaps with unit-stride AVX2 BGK collision
        /// so each full brick is visited once while resident in L1/L2 cache.
        void relax_fused_bricks(view_t view, core::span<const representation::pdf::PdfBrick> bricks,
                                core::span<const representation::pdf::NodeRun> tail_runs,
                                int parity, BackendKind backend_kind)
        {
            if constexpr (is_contiguous_bgk)
            {
                const int next_parity = 1 - parity;
                const real_t omega = collision_.base_omega();
                std::uint64_t mask = backend::run_range_mask(
                    backend_kind, 0, static_cast<core::Index>(bricks.size()),
                    [&](core::Index brick_index)
                    {
                        const auto &brick = bricks[brick_index];
                        representation::pdf::stream_pdf_brick_internal<Lattice>(view, parity,
                                                                                brick);
                        std::uint64_t local_mask = 0;
                        const core::Index nx = view.nx();
                        const core::Index ny = view.ny();
                        const core::Index count = static_cast<core::Index>(brick.x1 - brick.x0);
                        for (int iz = brick.z0; iz < brick.z1; ++iz)
                        {
                            const core::Index z_base = static_cast<core::Index>(iz) * ny * nx;
                            for (int iy = brick.y0; iy < brick.y1; ++iy)
                            {
                                const core::Index row_begin = z_base +
                                                              static_cast<core::Index>(iy) * nx +
                                                              static_cast<core::Index>(brick.x0);
                                relaxation::bgk_collapse_contiguous_run<Lattice>(
                                    view, macro_, row_begin, count, next_parity, omega, local_mask);
                            }
                        }
                        return local_mask;
                    });
                if (!tail_runs.empty())
                {
                    mask |= backend::run_range_mask(
                        backend_kind, 0, static_cast<core::Index>(tail_runs.size()),
                        [&](core::Index run_index)
                        {
                            const auto &run = tail_runs[run_index];
                            std::uint64_t local_mask = 0;
                            relaxation::bgk_collapse_contiguous_run<Lattice>(
                                view, macro_, run.begin, run.count, next_parity, omega, local_mask);
                            return local_mask;
                        });
                }
                err_mask_ = mask;
            }
            else
            {
                (void)view;
                (void)bricks;
                (void)tail_runs;
                (void)parity;
                (void)backend_kind;
                err_mask_ = 0;
            }
        }

        /// Vectorized BGK collision over precomputed row-aligned contiguous runs.
        void relax_runs(view_t view, core::span<const representation::pdf::NodeRun> runs,
                        int parity, BackendKind backend_kind)
        {
            if constexpr (is_contiguous_bgk)
            {
                const int next_parity = 1 - parity;
                const real_t omega = collision_.base_omega();
                err_mask_ = backend::run_range_mask(
                    backend_kind, 0, static_cast<core::Index>(runs.size()),
                    [&](core::Index run_index)
                    {
                        const auto &run = runs[run_index];
                        std::uint64_t local_mask = 0;
                        relaxation::bgk_collapse_contiguous_run<Lattice>(
                            view, macro_, run.begin, run.count, next_parity, omega, local_mask);
                        return local_mask;
                    });
            }
            else
            {
                (void)view;
                (void)runs;
                (void)parity;
                (void)backend_kind;
                err_mask_ = 0;
            }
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
