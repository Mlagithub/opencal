#pragma once

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/observers/force_snapshot.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

namespace opencal::observers
{

    template <typename Lattice> class MomentumExchangeForce : public CsvTimeSeriesObserver
    {
      public:
        MomentumExchangeForce() = default;

        /// Two-phase init: extracts the per-block field views, boundary_indices,
        /// interval and output_path from args.
        void configure_impl(const pipeline::ObserverFactoryArgs &args) override
        {
            configure_csv(std::string(args.output_path), args.interval,
                          {"ForceX", "ForceY", "ForceZ"});

            // Zones are named explicitly because a channel's own walls would
            // otherwise dominate the measured force.
            std::vector<std::string> zone_filter;
            if (auto zones = args.config.lookup("zones"))
            {
                if (auto array = zones->array_view())
                {
                    for (std::size_t k = 0; k < array->size(); ++k)
                    {
                        if (auto item = zones->at(k))
                            zone_filter.push_back(
                                core::get_val_or<std::string>(item.value(), std::string{}));
                    }
                }
            }

            // 壁面可以落在任意一块上，甚至分属多个 rank：视图、标志场与节点表
            // 都按块各取一份，采样时只累加，归约留到最后做一次。
            for (auto &blk : args.sim.blocks)
            {
                if (blk.distributions.empty())
                    continue;
                BlockTarget target;
                auto state = blk.distributions[0].pdf_state<Lattice>();
                target.view.emplace(state.field_view());
                target.flags = blk.flag_field.get();
                ASSERT_ENSURE(target.flags != nullptr, InvalidArgument, "MomentumExchangeForce",
                              "MomentumExchangeForce needs the node flag field");
                target.nx = blk.nx;
                target.ny = blk.ny;
                target.nz = blk.nz;
                target.per_x = blk.per_x;
                target.per_y = blk.per_y;
                target.per_z = blk.per_z;

                if (blk.index_lists)
                {
                    for (std::size_t zi = 0; zi < args.prep.zones.size(); ++zi)
                    {
                        const auto &zd = args.prep.zones[zi];
                        if (zd.boundary_kind != "BounceBack")
                            continue;
                        if (!zone_filter.empty() &&
                            std::find(zone_filter.begin(), zone_filter.end(), zd.name) ==
                                zone_filter.end())
                            continue;
                        for (auto idx : blk.index_lists->get_nodes(zd.flag_type))
                        {
                            // 同 ForceCoefficients：材质下载荷只有按材质名才能和
                            // zone 对上，zone 序号在材质装配后已不是材质编号。
                            if (blk.node_in_material_zone(idx, zd))
                                target.boundary_indices.push_back(idx);
                        }
                    }
                }
                blocks_.push_back(std::move(target));
            }

            if (!zone_filter.empty())
            {
                bool matched = false;
                for (const auto &zd : args.prep.zones)
                {
                    if (zd.boundary_kind != "BounceBack")
                        continue;
                    if (std::find(zone_filter.begin(), zone_filter.end(), zd.name) !=
                        zone_filter.end())
                        matched = true;
                }
                ASSERT_ENSURE(matched, InvalidArgument, "MomentumExchangeForce",
                              "no BounceBack zone matches the requested zones");
            }
        }

      protected:
        std::vector<core::real_t> compute(core::Index /*step*/, int parity) const override
        {
            core::Vector<core::real_t, 3> force{};
            for (const auto &target : blocks_)
            {
                if (target.boundary_indices.empty() || !target.view)
                    continue;
                auto snapshot = sample_momentum_exchange<Lattice>(
                    *target.view, *target.flags, target.nx, target.ny, target.nz, target.per_x,
                    target.per_y, target.per_z,
                    core::span<const core::Index>(target.boundary_indices.data(),
                                                  target.boundary_indices.size()),
                    parity);
                force += snapshot.total();
            }

            force = communication::global_sum_vec(force);
            return {force[0], force[1], force[2]};
        }

      private:
        /// 一块的壁面采样材料：分布视图、标志场、局部尺寸与命中节点。
        struct BlockTarget
        {
            std::optional<domain::AnyFieldView> view;
            const domain::FlagField *flags = nullptr;
            core::Index nx = 0, ny = 0, nz = 1;
            bool per_x = false, per_y = false, per_z = false;
            std::vector<core::Index> boundary_indices;
        };

        std::vector<BlockTarget> blocks_;
    };

    /// Backward compatibility alias.
    template <typename Lattice> using DragForce = MomentumExchangeForce<Lattice>;

} // namespace opencal::observers
