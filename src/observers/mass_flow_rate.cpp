#include <OpenCAL/observers/mass_flow_rate.hpp>
#include <OpenCAL/communication/global_reduce.hpp>

namespace opencal::observers {

void MassFlowRate::configure_impl(const pipeline::ObserverFactoryArgs& args)
{
    services_ = &args.services;
    const auto& blk = args.sim.block();
    if (!blk.distributions.empty())
        macro_ = blk.distributions[0].macro_field();
    // 力矩表示下装配层没有宏观场，宏观能力由 services 提供。
    if (!macro_.has_value())
        macro_ = args.services.macro(0);
    ASSERT_ENSURE(macro_.has_value(), InvalidArgument, "MassFlowRate",
                  "MassFlowRate requires a macroscopic field view");
    if (blk.flag_field)
        flag_field_ = blk.flag_field.get();

    normal_dir_ = static_cast<int>(
        core::get_val_or<int64_t>(args.config, "normal_dir", int64_t(0)));

    PlaneSpec spec;
    spec.axis = normal_dir_;
    spec.pos = core::get_val_or<int64_t>(args.config, "plane_pos", int64_t(0));
    plane_nodes_ = build_plane_nodes(*macro_, spec);

    configure_csv(std::string(args.output_path), args.interval, {"MassFlowRate"});
}

std::vector<core::real_t> MassFlowRate::compute(core::Index /*step*/,
                                                int /*parity*/) const
{
    refresh_macro_view(services_, macro_);
    core::real_t mfr = 0.0;

    for (core::Index idx : plane_nodes_) {
        // Solid nodes carry no flux; with the flag field absent every node of
        // the plane is counted, which is the only interpretation available.
        if (flag_field_ != nullptr &&
            flag_field_->get_flag(idx) != NodeFlag::FLUID)
            continue;

        const core::real_t rho = macro_->rho(idx);
        core::real_t u_n = 0.0;
        if (normal_dir_ == 0)
            u_n = macro_->ux(idx);
        else if (normal_dir_ == 1)
            u_n = macro_->uy(idx);
        else
            u_n = macro_->uz(idx);

        mfr += rho * u_n;
    }

    mfr = communication::global_sum(mfr);
    return {mfr};
}

} // namespace opencal::observers
