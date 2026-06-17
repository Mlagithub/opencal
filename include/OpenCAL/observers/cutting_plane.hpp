#pragma once

#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/indexing.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/pipeline/observer_factory_registry.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/component_factory.hpp>
#include <vector>
#include <string>
#include <fstream>

namespace opencal::observers {

class CuttingPlane : public CsvTimeSeriesObserver {
public:
    CuttingPlane() = default;

    /// Legacy constructor — kept for backward compatibility.
    CuttingPlane(const domain::MacroView& macro,
                 core::Index interval,
                 const std::string& filepath,
                 int plane_axis, core::Index plane_pos);

    /// Two-phase init: extracts macro, plane_axis, plane_pos, interval, output_path.
    void configure(const pipeline::ObserverFactoryArgs& args) override;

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

    const domain::MacroView* macro_ = nullptr;
    int plane_axis_ = 2;
    core::Index plane_pos_ = 0;
    std::vector<core::Index> plane_indices_;
};

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::CuttingPlane,
                              "CuttingPlane", cutting_plane);
