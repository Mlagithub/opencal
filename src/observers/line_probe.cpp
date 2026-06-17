#include <OpenCAL/observers/line_probe.hpp>

namespace opencal::observers {

std::vector<std::string> LineProbe::build_columns(size_t n) {
    std::vector<std::string> cols;
    for (size_t i = 0; i < n; ++i) {
        auto s = std::to_string(i);
        cols.push_back("rho_" + s);
        cols.push_back("ux_" + s);
        cols.push_back("uy_" + s);
    }
    return cols;
}

std::vector<core::real_t> LineProbe::compute(core::Index /*step*/, int /*parity*/) const {
    std::vector<core::real_t> vals;
    vals.reserve(line_nodes_.size() * 3);
    for (auto idx : line_nodes_) {
        vals.push_back(macro_->rho(idx));
        vals.push_back(macro_->ux(idx));
        vals.push_back(macro_->uy(idx));
    }
    return vals;
}

} // namespace opencal::observers
