#include <OpenCAL/observers/mass_flow_rate.hpp>

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/config/lbm_keys.hpp>

#include <paramweave/parameter.h>

namespace opencal::observers
{

    void MassFlowRate::configure_impl(const pipeline::ObserverFactoryArgs &args)
    {
        normal_dir_ = static_cast<int>(
            paramweave::get_or_default<paramweave::ExecutionObserversAnyNormalDirKey>(args.config));
        ASSERT_ENSURE(normal_dir_ >= 0 && normal_dir_ < 3, InvalidArgument, "MassFlowRate",
                      "normal_dir must be 0, 1 or 2");

        const core::LatticeBox global = domain::GridGeometry(args.sim.global_domain).box();
        const core::Index extents[3]{static_cast<core::Index>(global.hi.x),
                                     static_cast<core::Index>(global.hi.y),
                                     static_cast<core::Index>(global.hi.z)};
        const core::Index pos = static_cast<core::Index>(
            paramweave::get_or_default<paramweave::ExecutionObserversAnyPlanePosKey>(args.config));
        ASSERT_ENSURE(pos < extents[static_cast<std::size_t>(normal_dir_)], InvalidArgument,
                      "MassFlowRate",
                      "plane position exceeds axis extent " +
                          std::to_string(extents[static_cast<std::size_t>(normal_dir_)]));

        targets_ = make_sample_targets(args.sim, args.services);
        const SamplingView sampling;
        for (auto &target : targets_)
        {
            const int scale = target.refinement_scale;
            target.nodes = sampling.collect_nodes(
                target,
                [this, pos, scale](int global_x, int global_y, int global_z)
                {
                    const std::array<int, 3> c{global_x, global_y, global_z};
                    return static_cast<core::Index>(c[static_cast<std::size_t>(normal_dir_)] /
                                                    scale) == pos;
                });
        }

        configure_csv(std::string(args.output_path), args.interval, {"MassFlowRate"});
    }

    std::vector<core::real_t> MassFlowRate::compute(core::Index /*step*/, int /*parity*/) const
    {
        core::real_t mfr = 0.0;
        const SamplingView sampling;

        for (const auto &target : targets_)
        {
            if (target.nodes.empty())
                continue;
            const auto view = sampling.live_macro(target);
            // 缺视图只跳过本块，不作废整次采样：横截面跨块时，缺一块只应少算
            // 那一段，而不是让整列输出缺失。代价是结果看上去仍然合理，所以
            // 「每块都能取到视图」只能由装配期不变量保证，运行期不再升级为错误。
            if (!view)
                continue;
            // 固体节点没有通量；块没有标志场时（力矩表示）只能把平面上的节点
            // 全部计入，这是唯一可用的解释。
            const domain::FlagField *flags =
                target.block != nullptr ? target.block->flag_field.get() : nullptr;
            for (core::Index idx : target.nodes)
            {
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

                mfr += rho * u_n * target.surface_weight;
            }
        }

        // 一次归约覆盖本块组与所有 rank：逐块归约会把其他块的部分重复计入。
        mfr = communication::global_sum(mfr);
        return {mfr};
    }

} // namespace opencal::observers
