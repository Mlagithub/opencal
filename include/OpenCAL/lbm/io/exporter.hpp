#pragma once

#include <OpenCAL/lbm/domain/field.hpp>
#include <OpenCAL/lbm/io/logger.hpp>
#include <fstream>
#include <string>
#include <vector>
#include <bit>

namespace opencal::lbm::io {

/**
 * @brief Exporter for macroscopic fields (e.g. to VTK format).
 */
class Exporter {
public:
    Exporter(const domain::MacroField& macro, core::Index Nx, core::Index Ny, core::Index Nz = 1,
             float dx = 1.0f, float dy = 1.0f, float dz = 1.0f)
        : macro_(macro), Nx_(Nx), Ny_(Ny), Nz_(Nz), dx_(dx), dy_(dy), dz_(dz) {}

    /**
     * @brief Writes a legacy VTK file (Structured Points).
     * @param filepath The output file path.
     * @param use_binary If true, writes in binary format; otherwise ASCII.
     */
    void write_vtk(const std::string& filepath, bool use_binary = true) const {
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
    }

private:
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

    const domain::MacroField& macro_;
    core::Index Nx_, Ny_, Nz_;
    float dx_, dy_, dz_;
};

} // namespace opencal::lbm::io
