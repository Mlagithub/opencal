#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/indexing.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <vector>
#include <string>
#include <fstream>
#include <OpenCAL/core/interfaces/ObserverConfig.hpp>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::observers {

/**
 * @brief Cutting plane observer -- exports a 2D slice of a 3D field.
 *
 * Samples macroscopic fields (rho, u, or a scalar) on a specified
 * cutting plane and writes them as CSV.
 *
 * The plane is defined by a fixed coordinate on one axis:
 *   - axis=0: constant-x plane (yz-slice) at x=position
 *   - axis=1: constant-y plane (xz-slice) at y=position
 *   - axis=2: constant-z plane (xy-slice) at z=position
 */
class CuttingPlane : public CsvTimeSeriesObserver {
public:
    CuttingPlane(const domain::MacroView& macro,
                 core::Index interval,
                 const std::string& filepath,
                 int plane_axis, core::Index plane_pos);

    explicit CuttingPlane(const core::CuttingPlaneConfig& cfg);

    /// Factory constructor (matches IObserver ComponentFactory signature)
    explicit CuttingPlane(const core::ObserverConfig& base)
        : CuttingPlane(static_cast<const core::CuttingPlaneConfig&>(base)) {}

    void write_snapshot(const std::string& filepath,
                        core::Index /*step*/, int /*parity*/) const;

    core::Index num_plane_nodes() const { return plane_indices_.size(); }

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

private:
    static std::vector<std::string> build_columns() {
        return {"AvgRho", "MaxU"};
    }

    void build_indices();

    const domain::MacroView& macro_;
    int plane_axis_;
    core::Index plane_pos_;
    std::vector<core::Index> plane_indices_;
};

} // namespace opencal::observers
// -- Self-registration -------------------------------------------------
OPENCAL_REGISTER_PLAIN(opencal::core::IObserver, opencal::observers::CuttingPlane,
                     (const opencal::core::ObserverConfig&), "CuttingPlane", cutting_plane);
