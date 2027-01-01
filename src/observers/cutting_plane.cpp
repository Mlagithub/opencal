#include <OpenCAL/observers/cutting_plane.hpp>

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/io/logger.hpp>

#include <paramweave/parameter.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <utility>
#include <vector>

namespace opencal::observers
{

    void CuttingPlane::configure_impl(const pipeline::ObserverFactoryArgs &args)
    {
        configure_csv(std::string(args.output_path), args.interval, build_columns());

        plane_axis_ = static_cast<int>(
            paramweave::get_or_default<paramweave::ExecutionObserversAnyPlaneAxisKey>(args.config));
        plane_pos_ = static_cast<core::Index>(
            paramweave::get_or_default<paramweave::ExecutionObserversAnyPlanePosKey>(args.config));

        ASSERT_ENSURE(plane_axis_ >= 0 && plane_axis_ < 3, InvalidArgument, "CuttingPlane",
                      "plane_axis must be 0, 1 or 2");
        // 切面位置是全局下标，截断也必须用全局轴长：按本 rank 的块范围截断
        // 会让分解后的各块落在不同平面上，拼出来的统计既不是同一个面，也不
        // 随分解方式收敛到串行结果。
        const core::LatticeBox global = domain::GridGeometry(args.sim.global_domain).box();
        const core::Index extents[3]{static_cast<core::Index>(global.hi.x),
                                     static_cast<core::Index>(global.hi.y),
                                     static_cast<core::Index>(global.hi.z)};
        targets_ = make_sample_targets(args.sim, args.services);
        build_indices(extents[static_cast<std::size_t>(plane_axis_)]);
    }

    void CuttingPlane::configure_direct(int axis, core::Index pos, core::Index axis_extent,
                                        std::vector<SampleTarget> targets)
    {
        plane_axis_ = axis;
        plane_pos_ = pos;
        targets_ = std::move(targets);
        build_indices(axis_extent);
    }

    core::Index CuttingPlane::num_plane_nodes() const
    {
        core::Index n = 0;
        for (const auto &target : targets_)
            n += target.nodes.size();
        return n;
    }

    void CuttingPlane::build_indices(core::Index axis_extent)
    {
        ASSERT_ENSURE(plane_axis_ >= 0 && plane_axis_ < 3, InvalidArgument, "CuttingPlane",
                      "plane_axis must be 0, 1 or 2");
        ASSERT_ENSURE(axis_extent > 0, InvalidArgument, "CuttingPlane", "plane axis has no extent");
        // 位置越界时钳到最后一层而不是越界访问。所有 rank 用同一个全局轴长，
        // 所以截断结果一致，平面不会被拆到不同的层上。
        const core::Index pos = std::min(plane_pos_, axis_extent - 1);

        const SamplingView sampling;
        for (auto &target : targets_)
        {
            const int scale = target.refinement_scale;
            target.nodes = sampling.collect_nodes(
                target,
                [this, pos, scale](int global_x, int global_y, int global_z)
                {
                    const std::array<int, 3> c{global_x, global_y, global_z};
                    return static_cast<core::Index>(c[static_cast<std::size_t>(plane_axis_)] /
                                                    scale) == pos;
                });
        }
    }

    std::vector<core::real_t> CuttingPlane::compute(core::Index step, int /*parity*/) const
    {
        // 每块只取一次宏观场；任一块拿不到就整次采样作废。只累加能拿到视图的
        // 块会让平面平均与最大速度悄悄只覆盖平面的一部分，结果看上去合理却偏差。
        std::vector<std::optional<domain::MacroFieldView>> views;
        views.reserve(targets_.size());
        bool local_missing = false;
        const SamplingView sampling;
        for (const auto &target : targets_)
        {
            auto view = sampling.live_macro(target);
            if (!view && !target.nodes.empty())
                local_missing = true;
            views.push_back(std::move(view));
        }

        core::real_t rho_sum = 0.0;
        core::real_t node_count = 0.0;
        core::real_t max_speed = 0.0;

        if (!local_missing)
        {
            for (std::size_t bi = 0; bi < targets_.size(); ++bi)
            {
                const auto &target = targets_[bi];
                if (target.nodes.empty())
                    continue;
                const auto &view = *views[bi];
                core::real_t local_max = 0.0;
                for (auto idx : target.nodes)
                {
                    rho_sum += view.rho(idx) * target.surface_weight;
                    const core::real_t u2 = view.ux(idx) * view.ux(idx) +
                                            view.uy(idx) * view.uy(idx) +
                                            view.uz(idx) * view.uz(idx);
                    local_max = std::max(local_max, u2);
                }
                node_count +=
                    static_cast<core::real_t>(target.nodes.size()) * target.surface_weight;
                max_speed = std::max(max_speed, std::sqrt(local_max));
            }
        }

        // 缺视图标志并入求和数组：所有 rank 必须同时进入归约，再按同一个全局
        // 标志一致地作废整次采样，而不是缺视图的 rank 在集合通信前各自返回。
        std::array<core::real_t, 3> sums{rho_sum, node_count,
                                         local_missing ? core::real_t{1} : core::real_t{0}};
        communication::global_sum_array(core::span<core::real_t>(sums.data(), sums.size()));
        communication::global_max_array(core::span<core::real_t>(&max_speed, 1));

        if (sums[2] != core::real_t{0})
        {
            // 同一步内多个块缺视图只提示一次，否则每步刷屏。
            if (warned_step_ != step)
            {
                warned_step_ = step;
                OPENCAL_WARN("CuttingPlane: macro field unavailable for at least "
                             "one block at step ",
                             static_cast<long long>(step), "; the whole sample is skipped");
            }
            return {};
        }

        rho_sum = sums[0];
        node_count = sums[1];
        const core::real_t avg_rho = node_count > 0.0 ? rho_sum / node_count : core::real_t(0);
        return {avg_rho, max_speed};
    }

} // namespace opencal::observers
