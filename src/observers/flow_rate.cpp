#include <OpenCAL/observers/flow_rate.hpp>
#include <OpenCAL/communication/global_reduce.hpp>

namespace opencal::observers {

void FlowRateObserver::configure_impl(const pipeline::ObserverFactoryArgs& args)
{
    services_ = &args.services;
    const auto& blk = args.sim.block();
    if (!blk.distributions.empty())
        macro_ = blk.distributions[0].macro_field();
    // 力矩表示下装配层没有宏观场，宏观能力由 services 提供。
    if (!macro_.has_value())
        macro_ = args.services.macro(0);
    ASSERT_ENSURE(macro_.has_value(), InvalidArgument, "FlowRate",
                  "FlowRate requires a macroscopic field view");

    PlaneSpec spec;
    spec.axis = static_cast<int>(
        core::get_val_or<int64_t>(args.config, "axis", int64_t(2)));
    spec.pos = core::get_val_or<int64_t>(args.config, "pos", int64_t(0));
    face_nodes_ = build_plane_nodes(*macro_, spec);

    normal_ = core::Vector<core::real_t, 3>{0, 0, 0};
    normal_[static_cast<std::size_t>(spec.axis)] = 1;

    face_area_ = static_cast<core::real_t>(
        core::get_val_or<double>(args.config, "face_area", 1.0));

    configure_csv(std::string(args.output_path), args.interval,
                  {"mass_flow", "vol_flow"});
}

std::vector<core::real_t> FlowRateObserver::compute(core::Index /*step*/,
                                                    int /*parity*/) const
{
    core::real_t mass_flow = 0.0, vol_flow = 0.0;
    std::optional<domain::MacroFieldView> live;
    if (services_ != nullptr)
        live = services_->macro(0);
    const domain::MacroFieldView& view = live.has_value() ? *live : *macro_;
    for (auto idx : face_nodes_) {
        const core::real_t rho = view.rho(idx);
        const core::Vector<core::real_t, 3> u = view.template velocity<3>(idx);
        const core::real_t un =
            u[0] * normal_[0] + u[1] * normal_[1] + u[2] * normal_[2];
        mass_flow += rho * un * face_area_;
        vol_flow += un * face_area_;
    }
    mass_flow = communication::global_sum(mass_flow);
    vol_flow = communication::global_sum(vol_flow);
    return {mass_flow, vol_flow};
}

} // namespace opencal::observers
