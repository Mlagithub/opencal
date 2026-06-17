#include <OpenCAL/observers/flow_rate.hpp>
#include <OpenCAL/communication/global_reduce.hpp>

namespace opencal::observers {

std::vector<core::real_t> FlowRateObserver::compute(core::Index /*step*/, int /*parity*/) const {
    core::real_t mass_flow = 0.0, vol_flow = 0.0;
    for (auto idx : face_nodes_) {
        core::real_t rho = macro_->rho(idx);
        core::Vector<core::real_t, 3> u = macro_->template velocity<3>(idx);
        core::real_t un = u[0]*normal_[0] + u[1]*normal_[1] + u[2]*normal_[2];
        mass_flow += rho * un * face_area_;
        vol_flow += un * face_area_;
    }
    mass_flow = communication::global_sum(mass_flow);
    vol_flow = communication::global_sum(vol_flow);
    return {mass_flow, vol_flow};
}

} // namespace opencal::observers
