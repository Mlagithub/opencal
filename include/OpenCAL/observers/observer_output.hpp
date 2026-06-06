#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/io/vtk_xml.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/scalar_field.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <fstream>
#include <string>
#include <vector>
#include <map>
#include <filesystem>
#include <iomanip>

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
    explicit ObserverOutput(const std::string& output_dir)
        : output_dir_(output_dir)
    {
        std::filesystem::create_directories(output_dir_);
    }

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
                      const std::vector<std::string>& columns)
    {
        channels_[name] = {name, "csv", columns};
        // Create CSV file with header
        std::string fname = output_dir_ + "/" + name + ".csv";
        std::ofstream out(fname);
        if (out.is_open()) {
            out << "Step";
            for (auto& c : columns) out << "," << c;
            out << "\n";
        }
    }

    void register_vti(const std::string& name) {
        channels_[name] = {name, "vti", {}};
    }

    // =========================================================================
    // Write
    // =========================================================================

    /// Write one CSV row (step auto-prepended).
    void write_csv_row(const std::string& channel,
                       core::Index step,
                       const std::vector<core::real_t>& values)
    {
        std::string fname = output_dir_ + "/" + channel + ".csv";
        std::ofstream out(fname, std::ios::app);
        if (!out.is_open()) return;
        out << step;
        for (auto v : values) out << "," << v;
        out << "\n";
    }

    /// Unified VTK ImageData snapshot.
    bool write_vti_snapshot(const std::string& channel,
                            core::Index step,
                            core::Index Nx, core::Index Ny, core::Index Nz,
                            double dx, double dy, double dz,
                            const std::vector<domain::AnyFieldView>& fields)
    {
        std::ostringstream fname;
        fname << output_dir_ << "/" << channel << "_step_"
              << std::setw(8) << std::setfill('0') << step << ".vti";

        io::VtkXmlWriter vti(fname.str(), Nx, Ny, Nz, dx, dy, dz);
        for (const auto& field : fields) {
            vti.add_field(field);
        }
        vti.set_field_data("Step", step);
        return vti.write();
    }

    /// Legacy overload for backward compatibility
    bool write_vti_snapshot(const std::string& channel,
                            const domain::MacroView& macro,
                            core::Index step,
                            core::Index Nx, core::Index Ny, core::Index Nz,
                            double dx = 1.0, double dy = 1.0, double dz = 1.0,
                            const domain::ScalarView* temperature = nullptr)
    {
        std::vector<domain::AnyFieldView> fields;
        fields.push_back(domain::AnyFieldView(macro));
        if (temperature) {
            fields.push_back(domain::AnyFieldView(*temperature));
        }
        return write_vti_snapshot(channel, step, Nx, Ny, Nz, dx, dy, dz, fields);
    }

    // =========================================================================
    // Manifest
    // =========================================================================

    /// Write metadata.yaml manifest with all registered channels.
    void write_manifest(core::Index Nx = 0, core::Index Ny = 0, core::Index Nz = 0,
                        double Re = 0, double tau = 0)
    {
        std::string fname = output_dir_ + "/metadata.yaml";
        std::ofstream out(fname);
        if (!out.is_open()) return;

        out << "# OpenCAL Observer Output Manifest\n"
            << "output_dir: \"" << output_dir_ << "\"\n"
            << "grid: [" << Nx << ", " << Ny << ", " << Nz << "]\n"
            << "Re: " << Re << "\n"
            << "tau: " << tau << "\n"
            << "channels:\n";
        for (auto& [name, ch] : channels_) {
            out << "  - name: \"" << name << "\"\n"
                << "    format: \"" << ch.ext << "\"\n";
            if (!ch.columns.empty()) {
                out << "    columns: [";
                for (size_t i = 0; i < ch.columns.size(); ++i) {
                    if (i > 0) out << ", ";
                    out << "\"" << ch.columns[i] << "\"";
                }
                out << "]\n";
            }
        }
    }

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
};

} // namespace opencal::observers
