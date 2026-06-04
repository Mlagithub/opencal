#pragma once

#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/domain/field.hpp>
#include <vector>
#include <string>
#include <sstream>

namespace opencal::lbm::observers {

/**
 * @brief Samples macroscopic values along a line of grid points.
 *
 * Writes a CSV with columns: Step, Idx0_rho, Idx0_ux, Idx0_uy, Idx1_rho, ...
 * Useful for boundary layer profiles, velocity cross-sections, etc.
 *
 * For large lines, prefer to write a dedicated VTK 2D slice via
 * cutting_plane.hpp instead of this dense CSV.
 */
class LineProbe : public CsvTimeSeriesObserver {
public:
    /**
     * @param macro      Macroscopic field.
     * @param line_nodes Flat indices along the probe line (ordered).
     * @param interval   Sample every N steps.
     * @param filepath   Output CSV.
     */
    LineProbe(const domain::MacroField& macro,
              std::vector<core::Index> line_nodes,
              core::Index interval,
              const std::string& filepath)
        : CsvTimeSeriesObserver(filepath, interval, build_columns(line_nodes.size())),
          macro_(macro), line_nodes_(std::move(line_nodes))
    {}

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override {
        std::vector<core::real_t> vals;
        vals.reserve(line_nodes_.size() * 3);
        for (auto idx : line_nodes_) {
            vals.push_back(macro_.rho(idx));
            vals.push_back(macro_.ux(idx));
            vals.push_back(macro_.uy(idx));
        }
        return vals;
    }

private:
    static std::vector<std::string> build_columns(size_t n) {
        std::vector<std::string> cols;
        for (size_t i = 0; i < n; ++i) {
            auto s = std::to_string(i);
            cols.push_back("rho_" + s);
            cols.push_back("ux_" + s);
            cols.push_back("uy_" + s);
        }
        return cols;
    }

    const domain::MacroField& macro_;
    std::vector<core::Index> line_nodes_;
};

} // namespace opencal::lbm::observers
