#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/io/async_export.hpp>
#include <OpenCAL/io/vtk_xml.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <fstream>
#include <string>
#include <vector>
#include <map>
#include <filesystem>
#include <iomanip>

namespace opencal {
struct SimulationAssembly;
}

namespace opencal::observers {

/**
 * @brief Unified output manager for all observers.
 *
 * Centralises file naming, directory creation, metadata tracking,
 * and multi-format output (CSV, VTK, binary) for all observers.
 *
 * Replaces the per-observer ad-hoc file management pattern with a
 * single point of control. Each observer registers its output channels,
 * and the manager handles:
 *   - Output directory structure
 *   - Consistent file naming: {output_dir}/{channel_name}.{ext}
 *   - Metadata manifest: metadata.yaml in output root
 *   - Optional VTK FieldData injection
 *
 * Usage:
 * @code
 *   ObserverOutput out("output/my_case");
 *   out.register_channel("force_coeffs", "csv");
 *   out.register_channel("center_probe", "csv");
 *   out.register_channel("field", "vti");
 *
 *   // In observer's compute():
 *   out.write_csv("force_coeffs", {1.2, 3.4, 5.6});
 *
 *   // Write VTK field snapshot
 *   out.write_vti("field", macro, step, Nx, Ny, Nz);
 *
 *   // Write manifest
 *   out.write_manifest();
 * @endcode
 */
class ObserverOutput {
public:
    /**
     * @param output_dir  Root output directory.
     */
    explicit ObserverOutput(const std::string& output_dir);

    // =========================================================================
    // Registration
    // =========================================================================

    /**
     * @brief Register an output channel.
     *
     * @param name  Channel name (used as filename stem).
     * @param ext   File extension ("csv", "vti", "bin").
     * @param columns  Column names (for CSV channels).
     */
    void register_csv(const std::string& name,
                      const std::vector<std::string>& columns);

    void register_vti(const std::string& name);

    // =========================================================================
    // Write
    // =========================================================================

    /// Write one CSV row (step auto-prepended).
    void write_csv_row(const std::string& channel,
                       core::Index step,
                       const std::vector<core::real_t>& values);

    /// Unified VTK ImageData snapshot.
    bool write_vti_snapshot(const std::string& channel,
                            const domain::MacroFieldView& macro,
                            core::Index step,
                            double dx, double dy, double dz,
                            const std::vector<domain::AnyFieldView>& fields,
                            int index_width = 8);

    /// Primary user-facing overload: macro field + optional extra field.
    bool write_vti_snapshot(const std::string& channel,
                            const domain::MacroFieldView& macro,
                            core::Index step,
                            const domain::AnyFieldView* extra = nullptr);

    /// SimulationAssembly overload: handles parallel domain decomposition automatically.
    bool write_vti_snapshot(const std::string& channel,
                            const opencal::SimulationAssembly& sim,
                            core::Index step,
                            double dx = 1.0, double dy = 1.0, double dz = 1.0,
                            int index_width = 8);

    // =========================================================================
    // Async delivery
    // =========================================================================

    /// 绑定后台写盘队列。未绑定时快照在调用线程直接写（测试与库调用）。
    void set_export_queue(io::AsyncExportQueue* queue) { queue_ = queue; }

    // =========================================================================
    // Manifest
    // =========================================================================

    /// Write metadata.yaml manifest with all registered channels.
    void write_manifest(core::Index Nx = 0, core::Index Ny = 0, core::Index Nz = 0,
                        double Re = 0, double tau = 0);

    // =========================================================================
    // Query
    // =========================================================================

    const std::string& dir() const { return output_dir_; }

private:
    struct Channel {
        std::string name;
        std::string ext;
        std::vector<std::string> columns;
    };

    std::string output_dir_;
    std::map<std::string, Channel> channels_;
    /// 快照写盘队列；为空时同步写。
    io::AsyncExportQueue* queue_ = nullptr;
};

/// Write the end-of-run manifest for the primary macro block, when present.
/// Keeps output bookkeeping out of the Simulation facade.
void write_run_manifest(const SimulationAssembly& sim,
                        const std::string& output_dir,
                        const std::string& channel = "field");

} // namespace opencal::observers
