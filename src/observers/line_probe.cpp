#include <OpenCAL/observers/line_probe.hpp>

#include <OpenCAL/config/lbm_keys.hpp>

#include <paramweave/parameter.h>

#include <algorithm>
#include <array>

namespace opencal::observers
{

    void LineProbe::configure_impl(const pipeline::ObserverFactoryArgs &args)
    {
        const core::LatticeBox global_box = domain::GridGeometry(args.sim.global_domain).box();
        const core::Index global[3]{static_cast<core::Index>(global_box.hi.x),
                                    static_cast<core::Index>(global_box.hi.y),
                                    static_cast<core::Index>(global_box.hi.z)};
        LineSpec spec;
        spec.axis = static_cast<int>(
            paramweave::get_or_default<paramweave::ExecutionObserversAnyLineprobeAxisKey>(
                args.config));
        spec.x = static_cast<core::Index>(
            paramweave::get_or_default<paramweave::ExecutionObserversAnyXKey>(args.config));
        spec.y = static_cast<core::Index>(
            paramweave::get_or_default<paramweave::ExecutionObserversAnyYKey>(args.config));
        spec.z = static_cast<core::Index>(
            paramweave::get_or_default<paramweave::ExecutionObserversAnyZKey>(args.config));
        spec.start =
            paramweave::get_or_default<paramweave::ExecutionObserversAnyStartKey>(args.config);
        spec.end = paramweave::get_or_default<paramweave::ExecutionObserversAnyEndKey>(args.config);

        ASSERT_ENSURE(spec.axis >= 0 && spec.axis < 3, InvalidArgument, "LineProbe",
                      "axis must be 0, 1 or 2");
        const core::Index n = global[static_cast<std::size_t>(spec.axis)];
        ASSERT_ENSURE(n > 0, InvalidArgument, "LineProbe", "line axis has no extent");
        const core::Index first = spec.start < 0 ? 0 : static_cast<core::Index>(spec.start);
        const core::Index last = spec.end < 0 ? n - 1 : static_cast<core::Index>(spec.end);
        ASSERT_ENSURE(first <= last && last < n, InvalidArgument, "LineProbe",
                      "line range [" + std::to_string(spec.start) + ", " +
                          std::to_string(spec.end) + ") exceeds axis extent " + std::to_string(n));

        // 配置坐标是全局格点：分解只改变节点放在哪个块，不改变它的全局坐标。
        std::array<int, 3> transverse{static_cast<int>(spec.x), static_cast<int>(spec.y),
                                      static_cast<int>(spec.z)};
        for (int d = 0; d < 3; ++d)
        {
            if (d == spec.axis)
                continue;
            ASSERT_ENSURE(transverse[static_cast<std::size_t>(d)] >= 0 &&
                              static_cast<core::Index>(transverse[static_cast<std::size_t>(d)]) <
                                  global[static_cast<std::size_t>(d)],
                          InvalidArgument, "LineProbe", "transverse index exceeds axis extent");
        }

        targets_ = make_sample_targets(args.sim, args.services);
        samples_.clear();
        const SamplingView sampling;
        for (std::size_t ti = 0; ti < targets_.size(); ++ti)
        {
            auto &target = targets_[ti];
            const int scale = target.refinement_scale;
            auto nodes = sampling.collect_nodes(
                target,
                [&](int global_x, int global_y, int global_z)
                {
                    std::array<int, 3> c{global_x, global_y, global_z};
                    for (int &coordinate : c)
                        coordinate /= scale;
                    const auto axis = static_cast<std::size_t>(spec.axis);
                    if (static_cast<core::Index>(c[axis]) < first ||
                        static_cast<core::Index>(c[axis]) > last)
                        return false;
                    for (std::size_t d = 0; d < 3; ++d)
                        if (static_cast<int>(d) != spec.axis && c[d] != transverse[d])
                            return false;
                    return true;
                });
            for (auto node : nodes)
            {
                const core::LatticeIndex cell = sampling.to_global(target, node);
                const std::array<int, 3> c{cell.x, cell.y, cell.z};
                samples_.push_back({ti, node, c[static_cast<std::size_t>(spec.axis)]});
            }
        }
        // 同一 rank 的多个块各给一段，下游按行序取剖面，所以在这里按轴坐标重排。
        std::stable_sort(samples_.begin(), samples_.end(),
                         [](const LineSample &a, const LineSample &b)
                         { return a.coord < b.coord; });

        configure_csv(std::string(args.output_path), args.interval,
                      {"X", "Y", "Z", "rho", "ux", "uy", "uz"}, false);
    }

    core::SamplingRequest LineProbe::sampling_request() const
    {
        core::SamplingRequest request;
        if (samples_.empty())
        {
            request.kind = core::SamplingKind::None;
            return request;
        }
        request.kind = core::SamplingKind::Nodes;
        request.nodes.reserve(samples_.size());
        for (const auto &sample : samples_)
        {
            const auto &target = targets_[sample.target];
            request.nodes.push_back(
                core::BlockNodeSample{target.block_index, target.distribution, sample.node});
        }
        return request;
    }

    std::vector<core::real_t> LineProbe::compute(core::Index /*step*/, int /*parity*/) const
    {
        // 每个块只取一次宏观场：样本按块分组，逐样本取会让同一步的宏观场重复
        // 重建（力矩表示下每次都是一次全网格重算）。
        std::vector<std::optional<domain::MacroFieldView>> views;
        views.reserve(targets_.size());
        const SamplingView sampling;
        for (const auto &target : targets_)
            views.push_back(sampling.live_macro(target));

        std::vector<core::real_t> vals;
        vals.reserve(samples_.size() * 4);
        for (const auto &sample : samples_)
        {
            const auto &view = views[sample.target];
            if (!view)
                return {};
            vals.push_back(view->rho(sample.node));
            vals.push_back(view->ux(sample.node));
            vals.push_back(view->uy(sample.node));
            vals.push_back(view->uz(sample.node));
        }
        return vals;
    }

    void LineProbe::write_rows(core::Index step, int parity) const
    {
        (void)parity;
        if (!out_.is_open())
            return;

        // 每个块只取一次宏观场：样本按块分组，逐样本取会让力矩路径的每一次都
        // 落到全网格重算上。先建好 views 再遍历，块交替时也不会反复重建。
        std::vector<std::optional<domain::MacroFieldView>> views;
        views.reserve(targets_.size());
        const SamplingView sampling;
        for (const auto &target : targets_)
            views.push_back(sampling.live_macro(target));

        // A step with any missing macro view is dropped as a whole, matching
        // compute(): writing only the blocks that happened to be available
        // would silently produce a line with holes.
        for (const auto &view : views)
            if (!view)
                return;

        // 整条线的所有行攒进同一块缓冲区再一次写出：逐行流插入会让每个值都走
        // 一遍格式化状态机，这条线越长开销越明显。
        row_.clear();
        for (const auto &sample : samples_)
        {
            const auto &view = views[sample.target];
            const core::LatticeIndex cell =
                sampling.to_global(targets_[sample.target], sample.node);
            csv::append_int(row_, step);
            csv::append_separator(row_);
            csv::append_int(row_, cell.x);
            csv::append_separator(row_);
            csv::append_int(row_, cell.y);
            csv::append_separator(row_);
            csv::append_int(row_, cell.z);
            csv::append_separator(row_);
            csv::append_value(row_, view->rho(sample.node));
            csv::append_separator(row_);
            csv::append_value(row_, view->ux(sample.node));
            csv::append_separator(row_);
            csv::append_value(row_, view->uy(sample.node));
            csv::append_separator(row_);
            csv::append_value(row_, view->uz(sample.node));
            row_ += '\n';
        }
        flush_rows();
    }

} // namespace opencal::observers
