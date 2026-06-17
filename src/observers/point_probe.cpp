#include <OpenCAL/observers/point_probe.hpp>

namespace opencal::observers {

std::vector<core::real_t> PointProbe::compute(core::Index /*step*/, int /*parity*/) const {
    return {
        macro_->rho(probe_idx_),
        macro_->ux(probe_idx_),
        macro_->uy(probe_idx_),
        macro_->uz(probe_idx_)
    };
}

} // namespace opencal::observers
