#pragma once

#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/io/logger.hpp>
#include <fstream>
#include <string>
#include <vector>
#include <bit>

namespace opencal::io {

/**
 * @brief Exporter for macroscopic fields (e.g. to VTK format).
 */
class Exporter {
public:
    Exporter(const domain::MacroView& macro, core::Index Nx, core::Index Ny, core::Index Nz = 1,
             float dx = 1.0f, float dy = 1.0f, float dz = 1.0f)
        : macro_(macro), Nx_(Nx), Ny_(Ny), Nz_(Nz), dx_(dx), dy_(dy), dz_(dz) {}

    /**
     * @brief Writes a legacy VTK file (Structured Points).
     * @param filepath The output file path.
     * @param use_binary If true, writes in binary format; otherwise ASCII.
     */
    void write_vtk(const std::string& filepath, bool use_binary = true) const {
        write_vtk_impl(filepath, use_binary);
    }

    // =========================================================================
    // Data descriptor API — register extra fields before exporting
    // =========================================================================

    /**
     * @brief Register a scalar field for export.
     * @param name      Field name in the VTK output.
     * @param data_ptr  Pointer to contiguous float / real_t data (num_nodes elements).
     */
    void add_scalar(const std::string& name, const core::real_t* data_ptr) {
        scalars_.push_back({name, data_ptr});
    }

    /**
     * @brief Register a vector field for export.
     * @param name  Field name in the VTK output.
     * @param c0    X-component data pointer.
     * @param c1    Y-component data pointer.
     * @param c2    Z-component data pointer.
     */
    void add_vector(const std::string& name,
                    const core::real_t* c0,
                    const core::real_t* c1,
                    const core::real_t* c2) {
        vectors_.push_back({name, c0, c1, c2});
    }

    /**
     * @brief Register any generic field for export.
     * 
     * Components are exported as individual scalars.
     */
    void add_field(domain::AnyFieldView field, const std::string& prefix = "") {
        for (int c = 0; c < field.num_components(); ++c) {
            std::string name = prefix + field.name(c);
            add_scalar(name, field.data(c));
        }
    }

    /**
     * @brief Set the output directory and case name for auto-naming.
     *
     * Files written by write_step() will be placed as:
     *   <dir>/<case_name>_<step>.vtk
     */
    void set_output_dir(const std::string& dir, const std::string& case_name) {
        output_dir_ = dir;
        case_name_ = case_name;
    }

    /**
     * @brief Write a time step using automatic file naming.
     *
     * Produces: <output_dir>/<case_name>_<step>.vtk
     * Includes all registered scalars and vectors in addition to the
     * built-in Density and Velocity fields.
     */
    void write_step(core::Index step, bool use_binary = true) const {
        std::string fname = output_dir_ + "/" + case_name_ + "_"
                          + std::to_string(step) + ".vtk";
        write_vtk_impl(fname, use_binary);
    }

private:
    /// Internal implementation shared by write_vtk() and write_step().
    void write_vtk_impl(const std::string& filepath, bool use_binary) const {
        std::ofstream out;
        if (use_binary) {
            out.open(filepath, std::ios::out | std::ios::binary);
        } else {
            out.open(filepath);
        }

        if (!out.is_open()) {
            kp::io::error("Exporter failed to open file: ", filepath);
            return;
        }

        // Write Header
        out << "# vtk DataFile Version 3.0\n"
            << "OpenCAL LBM Macroscopic Field\n"
            << (use_binary ? "BINARY\n" : "ASCII\n")
            << "DATASET STRUCTURED_POINTS\n"
            << "DIMENSIONS " << Nx_ << " " << Ny_ << " " << Nz_ << "\n"
            << "ORIGIN 0 0 0\n"
            << "SPACING " << dx_ << " " << dy_ << " " << dz_ << "\n"
            << "POINT_DATA " << macro_.num_nodes() << "\n";

        // Write Density
        out << "SCALARS Density float 1\nLOOKUP_TABLE default\n";
        write_scalar_data(out, macro_.rho_data(), use_binary);

        // Write Velocity
        out << "VECTORS Velocity float\n";
        write_vector_data(out, macro_.ux_data(), macro_.uy_data(), macro_.uz_data(), use_binary);

        // Write registered custom scalars
        for (const auto& s : scalars_) {
            out << "SCALARS " << s.name << " float 1\nLOOKUP_TABLE default\n";
            write_scalar_data(out, s.data, use_binary);
        }

        // Write registered custom vectors
        for (const auto& v : vectors_) {
            out << "VECTORS " << v.name << " float\n";
            write_vector_data(out, v.c0, v.c1, v.c2, use_binary);
        }
    }

    float swap_endian(float val) const {
        if constexpr (std::endian::native == std::endian::little) {
            uint32_t bytes = std::bit_cast<uint32_t>(val);
            bytes = ((bytes >> 24) & 0xff) |
                    ((bytes << 8) & 0xff0000) |
                    ((bytes >> 8) & 0xff00) |
                    ((bytes << 24) & 0xff000000);
            return std::bit_cast<float>(bytes);
        }
        return val;
    }

    void write_scalar_data(std::ofstream& out, const core::real_t* data, bool binary) const {
        if (binary) {
            std::vector<float> buf(macro_.num_nodes());
            for (core::Index i = 0; i < macro_.num_nodes(); ++i) {
                buf[i] = swap_endian(static_cast<float>(data[i]));
            }
            out.write(reinterpret_cast<const char*>(buf.data()), buf.size() * sizeof(float));
            out << "\n";
        } else {
            for (core::Index i = 0; i < macro_.num_nodes(); ++i) {
                out << static_cast<float>(data[i]) << "\n";
            }
        }
    }

    void write_vector_data(std::ofstream& out, const core::real_t* ux, const core::real_t* uy, const core::real_t* uz, bool binary) const {
        if (binary) {
            std::vector<float> buf(macro_.num_nodes() * 3);
            for (core::Index i = 0; i < macro_.num_nodes(); ++i) {
                buf[i * 3 + 0] = swap_endian(static_cast<float>(ux[i]));
                buf[i * 3 + 1] = swap_endian(static_cast<float>(uy[i]));
                buf[i * 3 + 2] = swap_endian(static_cast<float>(uz[i]));
            }
            out.write(reinterpret_cast<const char*>(buf.data()), buf.size() * sizeof(float));
            out << "\n";
        } else {
            for (core::Index i = 0; i < macro_.num_nodes(); ++i) {
                out << static_cast<float>(ux[i]) << " " 
                    << static_cast<float>(uy[i]) << " " 
                    << static_cast<float>(uz[i]) << "\n";
            }
        }
    }

    const domain::MacroView& macro_;
    core::Index Nx_, Ny_, Nz_;
    float dx_, dy_, dz_;

    // Data descriptor storage
    struct ScalarDesc {
        std::string name;
        const core::real_t* data;
    };
    struct VectorDesc {
        std::string name;
        const core::real_t* c0;
        const core::real_t* c1;
        const core::real_t* c2;
    };
    mutable std::vector<ScalarDesc> scalars_;
    mutable std::vector<VectorDesc> vectors_;

    // Output directory for auto-naming
    std::string output_dir_ = ".";
    std::string case_name_ = "output";
};

} // namespace opencal::io
