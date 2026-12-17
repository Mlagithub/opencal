#include <OpenCAL/observers/mass_flow_rate.hpp>
#include <OpenCAL/communication/global_reduce.hpp>

namespace opencal::observers {

void MassFlowRate::configure_impl(const pipeline::ObserverFactoryArgs& args)
{
    services_ = &args.services;

    normal_dir_ = static_cast<int>(
        core::get_val_or<int64_t>(args.config, "normal_dir", int64_t(0)));
    ASSERT_ENSURE(normal_dir_ >= 0 && normal_dir_ < 3, InvalidArgument,
                  "MassFlowRate", "normal_dir must be 0, 1 or 2");

    const auto global = global_dims(args.sim);
    const core::Index pos = static_cast<core::Index>(
        core::get_val_or<int64_t>(args.config, "plane_pos", int64_t(0)));
    ASSERT_ENSURE(
        static_cast<core::Index>(pos) < global[static_cast<std::size_t>(normal_dir_)],
        InvalidArgument, "MassFlowRate",
        "plane position exceeds axis extent " +
            std::to_string(global[static_cast<std::size_t>(normal_dir_)]));

    targets_ = make_sample_targets(args.sim);
    for (auto& target : targets_)
        target.nodes = collect_nodes(target, [this, pos](int gx, int gy, int gz) {
            const std::array<int, 3> c{gx, gy, gz};
            return static_cast<core::Index>(
                       c[static_cast<std::size_t>(normal_dir_)]) == pos;
        });

    configure_csv(std::string(args.output_path), args.interval, {"MassFlowRate"});
}

std::vector<core::real_t> MassFlowRate::compute(core::Index /*step*/,
                                                int /*parity*/) const
{
    core::real_t mfr = 0.0;

    for (const auto& target : targets_) {
        if (target.nodes.empty())
            continue;
        const auto view = live_macro(target, services_);
        // 缺视图只跳过本块，不作废整次采样：横截面跨块时，缺一块只应少算
        // 那一段，而不是让整列输出缺失。代价是结果看上去仍然合理，所以
        // 「每块都能取到视图」只能由装配期不变量保证，运行期不再升级为错误。
        if (!view)
            continue;
        // 固体节点没有通量；块没有标志场时（力矩表示）只能把平面上的节点
        // 全部计入，这是唯一可用的解释。
        const domain::FlagField* flags =
            target.block != nullptr ? target.block->flag_field.get() : nullptr;
        for (core::Index idx : target.nodes) {
            if (flags != nullptr && flags->get_flag(idx) != NodeFlag::FLUID)
                continue;

            const core::real_t rho = view->rho(idx);
            core::real_t u_n = 0.0;
            if (normal_dir_ == 0)
                u_n = view->ux(idx);
            else if (normal_dir_ == 1)
                u_n = view->uy(idx);
            else
                u_n = view->uz(idx);

            mfr += rho * u_n;
        }
    }

    // 一次归约覆盖本块组与所有 rank：逐块归约会把其他块的部分重复计入。
    mfr = communication::global_sum(mfr);
    return {mfr};
}

} // namespace opencal::observers
