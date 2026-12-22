#include <OpenCAL/observers/flow_rate.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/io/logger.hpp>

#include <array>
#include <optional>
#include <utility>
#include <vector>

namespace opencal::observers {

void FlowRateObserver::configure_impl(const pipeline::ObserverFactoryArgs& args)
{
    const int axis = static_cast<int>(
        core::get_val_or<int64_t>(args.config, "axis", int64_t(2)));
    ASSERT_ENSURE(axis >= 0 && axis < 3, InvalidArgument, "FlowRate",
                  "axis must be 0, 1 or 2");
    const auto global = global_dims(args.sim);
    const core::Index pos = static_cast<core::Index>(
        core::get_val_or<int64_t>(args.config, "pos", int64_t(0)));
    ASSERT_ENSURE(static_cast<core::Index>(pos) < global[static_cast<std::size_t>(axis)],
                  InvalidArgument, "FlowRate",
                  "plane position exceeds axis extent " +
                      std::to_string(global[static_cast<std::size_t>(axis)]));

    normal_ = core::Vector<core::real_t, 3>{0, 0, 0};
    normal_[static_cast<std::size_t>(axis)] = 1;

    face_area_ = static_cast<core::real_t>(
        core::get_val_or<double>(args.config, "face_area", 1.0));

    targets_ = make_sample_targets(args.sim, args.services);
    for (auto& target : targets_)
        target.nodes = collect_nodes(target, [axis, pos](int gx, int gy, int gz) {
            const std::array<int, 3> c{gx, gy, gz};
            return static_cast<core::Index>(c[static_cast<std::size_t>(axis)]) == pos;
        });

    configure_csv(std::string(args.output_path), args.interval,
                  {"mass_flow", "vol_flow"});
}

std::vector<core::real_t> FlowRateObserver::compute(core::Index step,
                                                    int /*parity*/) const
{
    // 每块只取一次宏观场；任一块拿不到就整次采样作废。只累加能拿到视图的
    // 块会让流量悄悄少算一段横截面，数值看上去仍然合理。
    std::vector<std::optional<domain::MacroFieldView>> views;
    views.reserve(targets_.size());
    bool local_missing = false;
    for (const auto& target : targets_) {
        auto view = live_macro(target);
        if (!view && !target.nodes.empty())
            local_missing = true;
        views.push_back(std::move(view));
    }

    core::real_t mass_flow = 0.0, vol_flow = 0.0;
    if (!local_missing) {
        for (std::size_t bi = 0; bi < targets_.size(); ++bi) {
            const auto& target = targets_[bi];
            if (target.nodes.empty())
                continue;
            const auto& view = *views[bi];
            for (auto idx : target.nodes) {
                const core::real_t rho = view.rho(idx);
                const core::Vector<core::real_t, 3> u =
                    view.velocity<3>(idx);
                const core::real_t un =
                    u[0] * normal_[0] + u[1] * normal_[1] + u[2] * normal_[2];
                mass_flow += rho * un * face_area_;
                vol_flow += un * face_area_;
            }
        }
    }
    // 归约只能在所有块累加完之后做一次：每块各归约会把同一平面的其他块
    // 重复合计。两个流量同一算子，打包成一次集合通信；缺视图标志并入同一
    // 数组，保证所有 rank 同时进入归约并按同一个全局标志作废整次采样。
    std::array<core::real_t, 3> flows{
        mass_flow, vol_flow, local_missing ? core::real_t{1} : core::real_t{0}};
    communication::global_sum_array(
        core::span<core::real_t>(flows.data(), flows.size()));
    if (flows[2] != core::real_t{0}) {
        // 同一步内多个块缺视图只提示一次，否则每步刷屏。
        if (warned_step_ != step) {
            warned_step_ = step;
            OPENCAL_WARN("FlowRate: macro field unavailable for at least one "
                         "block at step ",
                         static_cast<long long>(step),
                         "; the whole sample is skipped");
        }
        return {};
    }
    return {flows[0], flows[1]};
}

} // namespace opencal::observers
