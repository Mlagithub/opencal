#pragma once

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/observers/force_snapshot.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace opencal::observers
{

    /// 一次壁面力采样：总力，以及（若可用）平衡态即压力那部分。
    struct WallForceSample
    {
        core::Vector<core::real_t, 3> total{};
        core::Vector<core::real_t, 3> pressure{};
        /// false 表示该表示没有压力/粘性分解。
        bool has_split = false;
    };

    /**
     * @brief 采样感兴趣壁面上的合力（已跨 rank 归约）。
     *
     * Moment 直接读引擎累计的壁面力，PDF 走动量交换。zone 过滤两边都要做：
     * 槽道算例的壁面摩擦比物体阻力大一到两个量级，不过滤就不是同一个量。
     * ForceCoefficients 与 StrouhalNumber 共用这一份采样，避免两处各自解释
     * “哪些节点算物体”。
     */
    template <typename Lattice> class WallForceSampler
    {
      public:
        void configure(const pipeline::ObserverFactoryArgs &args)
        {
            moment_ = args.services.moment();

            if constexpr (Lattice::D >= 1)
                flow_dir_[0] = static_cast<core::real_t>(
                    core::get_val_or<double>(args.config, "flow_dir_x", 1.0));
            if constexpr (Lattice::D >= 2)
                flow_dir_[1] = static_cast<core::real_t>(
                    core::get_val_or<double>(args.config, "flow_dir_y", 0.0));
            if constexpr (Lattice::D >= 3)
                flow_dir_[2] = static_cast<core::real_t>(
                    core::get_val_or<double>(args.config, "flow_dir_z", 0.0));

            // Collect boundary indices from BounceBack zones.  A channel also has
            // no-slip walls, whose friction is one to two orders of magnitude above
            // the body drag, so the zone names must be able to single out the body.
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

            if (moment_ == nullptr)
            {
                // 每块各有一份分布视图、标志场与节点表：壁面可能落在任意一块
                // （甚至分属多个 rank），采样必须按块进行。
                for (auto &blk : args.sim.blocks)
                {
                    if (blk.distributions.empty())
                        continue;
                    BlockTarget target;
                    auto state = blk.distributions[0].pdf_state<Lattice>();
                    target.view.emplace(state.field_view());
                    target.flags = blk.flag_field.get();
                    ASSERT_ENSURE(target.flags != nullptr, InvalidArgument, "WallForceSampler",
                                  "wall force sampling needs the node flag field");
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
                                // Every BounceBack zone may share one NodeFlag, so the
                                // zone can only be recovered through the material the
                                // node carries.  Material ids are table indices after
                                // the material pass, not zone indices.
                                if (blk.node_in_material_zone(idx, zd))
                                    target.boundary_indices.push_back(idx);
                            }
                        }
                    }
                    blocks_.push_back(std::move(target));
                }

                // 某些块（或本 rank）可能没有壁面节点，这是合法的；但如果请求的
                // zone 名根本不存在于 BounceBack 列表里，就是配置错误。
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
                    ASSERT_ENSURE(matched, InvalidArgument, "WallForceSampler",
                                  "no BounceBack zone matches the requested zones");
                }
            }
        }

        /// Moment 有力扩展、PDF 有分布视图时才能采样。
        bool available() const
        {
            return moment_ != nullptr || !blocks_.empty();
        }

        WallForceSample sample(int parity) const
        {
            WallForceSample out;
            if (moment_ != nullptr)
            {
                const auto force = moment_->wall_force();
                for (int d = 0; d < 3; ++d)
                    out.total[d] = force[d];

                const auto mp = moment_->wall_force_pressure();
                for (int d = 0; d < 3; ++d)
                    out.pressure[d] = mp[d];
                out.has_split = true;
                return out;
            }

            core::Vector<core::real_t, 3> total{};
            core::Vector<core::real_t, 3> pressure{};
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
                total += snapshot.total();

                // PDF 的分解口径与 Moment 一致：压力只取平衡态各向同性项 w·rho。
                auto pressure_snapshot = sample_momentum_exchange_pressure<Lattice>(
                    *target.view, *target.flags, target.nx, target.ny, target.nz, target.per_x,
                    target.per_y, target.per_z,
                    core::span<const core::Index>(target.boundary_indices.data(),
                                                  target.boundary_indices.size()),
                    parity);
                pressure += pressure_snapshot.total();
            }
            // 本 rank 的块先全部累加，再把 6 个分量打包成一次集合通信：总力与
            // 压力分量属于同一算子，分开归约会让每样本多一次全局同步。
            std::array<core::real_t, 6> sums{total[0],    total[1],    total[2],
                                             pressure[0], pressure[1], pressure[2]};
            communication::global_sum_array(core::span<core::real_t>(sums.data(), sums.size()));
            for (int d = 0; d < 3; ++d)
            {
                out.total[d] = sums[static_cast<std::size_t>(d)];
                out.pressure[d] = sums[static_cast<std::size_t>(3 + d)];
            }
            out.has_split = true;
            return out;
        }

        const core::Vector<core::real_t, Lattice::D> &flow_dir() const
        {
            return flow_dir_;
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

        const observers::IMomentServices *moment_ = nullptr;
        std::vector<BlockTarget> blocks_;
        core::Vector<core::real_t, Lattice::D> flow_dir_{};
    };

    template <typename Lattice> class ForceCoefficients : public CsvTimeSeriesObserver
    {
      public:
        ForceCoefficients() = default;

        /// 分布视图与壁面索引要等装配完成才拿得到，所以采样侧的初始化放在这里。
        void configure_impl(const pipeline::ObserverFactoryArgs &args) override
        {
            configure_csv(std::string(args.output_path), args.interval,
                          {"ForceX", "ForceY", "ForceZ", "Cd", "Cl", "Cs", "Cd_p", "Cd_v"});

            sampler_.configure(args);

            core::real_t ref_vel = static_cast<core::real_t>(
                core::get_val_or<double>(args.config, "ref_velocity", 1.0));
            // Both the accumulated wall force and this area are in lattice units, so
            // Cd = F / (0.5 rho U^2 A) is dimensionless without a dx conversion.
            // Passing a physical area silently scales every coefficient by dx^-2
            // (for a 16-cell diameter that is a factor of 256).
            core::real_t ref_area =
                static_cast<core::real_t>(core::get_val_or<double>(args.config, "ref_area", 1.0));
            q_ = 0.5 * core::RHO_0 * ref_vel * ref_vel * ref_area;
        }

        /// PDF needs its distribution view; moment needs the wall-force extension.
        bool supports(const observers::IObservationServices &services) const override
        {
            return services.moment() != nullptr || services.macro().has_value();
        }

      protected:
        std::vector<core::real_t> compute(core::Index /*step*/, int parity) const override
        {
            if (!sampler_.available())
                return {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

            const auto sample = sampler_.sample(parity);
            const auto &F = sample.total;
            const auto &flow_dir = sampler_.flow_dir();

            core::real_t fd = F[0] * flow_dir[0];
            if constexpr (Lattice::D >= 2)
                fd += F[1] * flow_dir[1];
            if constexpr (Lattice::D >= 3)
                fd += F[2] * flow_dir[2];

            // Signed lift along the in-plane direction normal to the flow, so the
            // sign carries the shedding phase (needed for Strouhal analysis).
            core::real_t fl = 0;
            if constexpr (Lattice::D >= 2)
                fl = F[0] * (-flow_dir[1]) + F[1] * flow_dir[0];

            core::real_t Cd = fd / q_;
            core::real_t Cl = fl / q_;
            core::real_t Cs = F[2] / q_;

            // 壁面力按「平衡态 / 非平衡态」拆开：前者是压力阻力，后者是粘性阻力
            // （近壁解析不足时台阶壁面剪切会虚高，这一列用来区分两种机制）。
            core::real_t Cdp = 0;
            core::real_t Cdv = 0;
            if (sample.has_split)
            {
                core::real_t fdp = sample.pressure[0] * flow_dir[0];
                if constexpr (Lattice::D >= 2)
                    fdp += sample.pressure[1] * flow_dir[1];
                if constexpr (Lattice::D >= 3)
                    fdp += sample.pressure[2] * flow_dir[2];
                Cdp = fdp / q_;
                Cdv = Cd - Cdp;
            }

            return {F[0], F[1], F[2], Cd, Cl, Cs, Cdp, Cdv};
        }

      private:
        WallForceSampler<Lattice> sampler_;
        core::real_t q_ = 1.0;
    };

} // namespace opencal::observers
