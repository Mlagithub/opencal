#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/io/logger.hpp>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <iomanip>
#include <cstring>
#include <map>

namespace opencal::io {

namespace detail {

/// Byte-swap to big-endian (VTK XML binary requirement).
inline uint32_t htobe32(uint32_t x) {
    return ((x >> 24) & 0x000000FFu) |
           ((x >>  8) & 0x0000FF00u) |
           ((x <<  8) & 0x00FF0000u) |
           ((x << 24) & 0xFF000000u);
}

inline uint64_t htobe64(uint64_t x) {
    return ((x >> 56) & 0x00000000000000FFull) |
           ((x >> 40) & 0x000000000000FF00ull) |
           ((x >> 24) & 0x0000000000FF0000ull) |
           ((x >>  8) & 0x00000000FF000000ull) |
           ((x <<  8) & 0x000000FF00000000ull) |
           ((x << 24) & 0x0000FF0000000000ull) |
           ((x << 40) & 0x00FF000000000000ull) |
           ((x << 56) & 0xFF00000000000000ull);
}

/// Write base64 without line breaks (single contiguous block).
inline void write_base64_block(std::ostream& out, const unsigned char* data,
                               std::size_t byte_count) {
    static const char T[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (std::size_t i = 0; i < byte_count; i += 3) {
        unsigned b0 = data[i];
        unsigned b1 = (i + 1 < byte_count) ? data[i + 1] : 0;
        unsigned b2 = (i + 2 < byte_count) ? data[i + 2] : 0;
        unsigned triple = (b0 << 16) | (b1 << 8) | b2;
        out << T[(triple >> 18) & 0x3F];
        out << T[(triple >> 12) & 0x3F];
        out << ((i + 1 < byte_count) ? T[(triple >> 6) & 0x3F] : '=');
        out << ((i + 2 < byte_count) ? T[triple & 0x3F] : '=');
    }
}

/// Write float array in VTK XML binary format.
/// The ENTIRE content (header + data) is base64-encoded.
/// Decoded bytes: [4-byte big-endian header = # of bytes of float data]
///                [float data, each float in big-endian]
inline void write_vtk_binary(std::ostream& out, const float* data,
                             std::size_t count) {
    std::size_t data_bytes = count * sizeof(float);
    std::size_t total = sizeof(uint32_t) + data_bytes;
    std::vector<unsigned char> buf(total);

    // Header: uint32 big-endian = number of bytes of float data
    uint32_t nbytes = static_cast<uint32_t>(data_bytes);
    uint32_t h_be = htobe32(nbytes);
    std::memcpy(buf.data(), &h_be, sizeof(h_be));

    // Float data: each float in big-endian
    for (std::size_t i = 0; i < count; ++i) {
        uint32_t raw;
        std::memcpy(&raw, &data[i], sizeof(float));
        uint32_t be = htobe32(raw);
        std::memcpy(&buf[sizeof(uint32_t) + i * sizeof(float)], &be, sizeof(float));
    }

    // Base64 encode the entire buffer (header + data) as one contiguous block
    write_base64_block(out, buf.data(), total);
}

} // namespace detail

// =============================================================================
// VTK XML ImageData (.vti) Writer
// =============================================================================

class VtkXmlWriter {
public:
    VtkXmlWriter(const std::string& filepath,
                 const domain::MacroView& macro,
                 double dx = 1.0, double dy = 1.0, double dz = 1.0)
        : filepath_(filepath), macro_(macro), num_points_(macro.num_nodes()),
          dx_(dx), dy_(dy), dz_(dz)
    {}

    void add_scalar(const std::string& name,
                    const core::real_t* data,
                    const std::string& /*component_name*/ = "")
    {
        scalars_.push_back({name, data});
    }

    void add_vector(const std::string& name,
                    const core::real_t* ux,
                    const core::real_t* uy,
                    const core::real_t* uz)
    {
        vectors_.push_back({name, ux, uy, uz});
    }

    void add_field(domain::AnyFieldView field, const std::string& prefix = "") {
        std::vector<bool> grouped(field.num_components(), false);

        // 1) Vector groups: combine x/y/z components into a single multi-component array
        for (int g = 0; g < field.num_vec_groups(); ++g) {
            domain::VecGroupInfo vg = field.vec_group(g);
            const core::real_t* uz_ptr = (vg.z_idx >= 0) ? field.data(vg.z_idx) : nullptr;
            add_vector(vg.name, field.data(vg.x_idx), field.data(vg.y_idx), uz_ptr);
            grouped[vg.x_idx] = true;
            grouped[vg.y_idx] = true;
            if (vg.z_idx >= 0) grouped[vg.z_idx] = true;
        }

        // 2) Remaining ungrouped components → scalars
        for (int c = 0; c < field.num_components(); ++c) {
            if (grouped[c]) continue;
            std::string name = prefix + field.name(c);
            add_scalar(name, field.data(c));
        }
    }

    template <typename T>
    void set_field_data(const std::string& key, T value) {
        std::ostringstream oss;
        oss << std::setprecision(12) << value;
        field_data_[key] = oss.str();
    }

    bool write() {
        std::ofstream out(filepath_, std::ios::binary);
        if (!out.is_open()) {
            OPENCAL_ERROR("VtkXmlWriter: cannot open ", filepath_);
            return false;
        }

        out << "<?xml version=\"1.0\"?>\n"
            << "<VTKFile type=\"ImageData\" version=\"1.0\""
            << " byte_order=\"BigEndian\""
            << " header_type=\"UInt32\">\n"
            << "  <ImageData WholeExtent=\"0 " << (macro_.nx() - 1)
            << " 0 " << (macro_.ny() - 1)
            << " 0 " << (macro_.nz() - 1) << "\""
            << " Origin=\"0 0 0\""
            << " Spacing=\"" << dx_ << " " << dy_ << " " << dz_ << "\">\n"
            << "    <Piece Extent=\"0 " << (macro_.nx() - 1)
            << " 0 " << (macro_.ny() - 1)
            << " 0 " << (macro_.nz() - 1) << "\">\n"
            << "      <PointData";

        if (!scalars_.empty()) {
            out << " Scalars=\"" << scalars_[0].name << "\"";
        }
        if (!vectors_.empty()) {
            out << " Vectors=\"" << vectors_[0].name << "\"";
        }
        out << ">\n";

        // Scalars
        for (auto& s : scalars_) {
            out << "        <DataArray type=\"Float32\""
                << " Name=\"" << s.name << "\""
                << " NumberOfComponents=\"1\""
                << " format=\"binary\">";

            // Convert real_t → float
            std::vector<float> fbuf(num_points_);
            for (core::Index i = 0; i < num_points_; ++i)
                fbuf[i] = static_cast<float>(s.data[i]);

            detail::write_vtk_binary(out, fbuf.data(), num_points_);
            out << "\n        </DataArray>\n";
        }

        // Vectors
        for (auto& v : vectors_) {
            out << "        <DataArray type=\"Float32\""
                << " Name=\"" << v.name << "\""
                << " NumberOfComponents=\"3\""
                << " format=\"binary\">";

            std::vector<float> fbuf(num_points_ * 3);
            for (core::Index i = 0; i < num_points_; ++i) {
                fbuf[i * 3 + 0] = static_cast<float>(v.ux[i]);
                fbuf[i * 3 + 1] = static_cast<float>(v.uy[i]);
                fbuf[i * 3 + 2] = v.uz ? static_cast<float>(v.uz[i]) : 0.0f;
            }
            detail::write_vtk_binary(out, fbuf.data(), num_points_ * 3);
            out << "\n        </DataArray>\n";
        }

        out << "      </PointData>\n"
            << "    </Piece>\n"
            << "  </ImageData>\n";

        // FieldData (metadata)
        if (!field_data_.empty()) {
            out << "  <FieldData>\n";
            for (auto& [key, val] : field_data_) {
                out << "    <DataArray type=\"String\""
                    << " Name=\"" << key << "\""
                    << " NumberOfTuples=\"1\">\n"
                    << "      " << val << "\n"
                    << "    </DataArray>\n";
            }
            out << "  </FieldData>\n";
        }

        out << "</VTKFile>\n";
        return true;
    }

private:
    struct SEntry { std::string name; const core::real_t* data; };
    struct VEntry { std::string name; const core::real_t* ux, *uy, *uz; };

    std::string filepath_;
    const domain::MacroView& macro_;
    core::Index num_points_;
    double dx_, dy_, dz_;
    std::vector<SEntry> scalars_;
    std::vector<VEntry> vectors_;
    std::map<std::string, std::string> field_data_;
};

// =============================================================================
// VTK XML Parallel ImageData (.pvti) Writer
// =============================================================================

class VtkPvtiWriter {
public:
    VtkPvtiWriter(const std::string& filepath,
                  core::Index gnx, core::Index gny, core::Index gnz,
                  double dx = 1.0, double dy = 1.0, double dz = 1.0)
        : filepath_(filepath), gnx_(gnx), gny_(gny), gnz_(gnz),
          dx_(dx), dy_(dy), dz_(dz)
    {}

    void add_piece(const std::string& vti_filename,
                   core::Index x0, core::Index x1,
                   core::Index y0, core::Index y1,
                   core::Index z0, core::Index z1)
    {
        pieces_.push_back({vti_filename, x0, x1, y0, y1, z0, z1});
    }

    bool write() {
        std::ofstream out(filepath_);
        if (!out.is_open()) return false;
        out << "<?xml version=\"1.0\"?>\n"
            << "<VTKFile type=\"PImageData\" version=\"1.0\""
            << " byte_order=\"BigEndian\">\n"
            << "  <PImageData WholeExtent=\"0 " << (gnx_ - 1)
            << " 0 " << (gny_ - 1)
            << " 0 " << (gnz_ - 1) << "\""
            << " GhostLevel=\"0\""
            << " Origin=\"0 0 0\""
            << " Spacing=\"" << dx_ << " " << dy_ << " " << dz_ << "\">\n";
        for (auto& p : pieces_) {
            out << "    <Piece Extent=\""
                << p.x0 << " " << p.x1 << " "
                << p.y0 << " " << p.y1 << " "
                << p.z0 << " " << p.z1 << "\""
                << " Source=\"" << p.filename << "\"/>\n";
        }
        out << "  </PImageData>\n</VTKFile>\n";
        return true;
    }

private:
    struct Piece { std::string filename; core::Index x0, x1, y0, y1, z0, z1; };
    std::string filepath_;
    core::Index gnx_, gny_, gnz_;
    double dx_, dy_, dz_;
    std::vector<Piece> pieces_;
};

} // namespace opencal::io
