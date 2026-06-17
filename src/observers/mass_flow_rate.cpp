#include <OpenCAL/observers/mass_flow_rate.hpp>
#include <OpenCAL/communication/global_reduce.hpp>

namespace opencal::observers {

std::vector<core::real_t> MassFlowRate::compute(core::Index /*step*/, int /*parity*/) const {
    core::real_t mfr = 0.0;

    for (core::Index idx : plane_nodes_) {
        if (flag_field_->get_flag(idx) != core::NodeFlag::FLUID) continue;

        core::real_t rho = macro_->rho(idx);
        core::real_t u_n = 0.0;
        if (normal_dir_ == 0) u_n = macro_->ux(idx);
        else if (normal_dir_ == 1) u_n = macro_->uy(idx);
        else u_n = macro_->uz(idx);

        mfr += rho * u_n;
    }

    mfr = communication::global_sum(mfr);
    return {mfr};
}

} // namespace opencal::observers
