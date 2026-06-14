#include <OpenCAL/io/vtk_xml.hpp>

namespace opencal::io {

// =============================================================================
// VtkXmlWriter
// =============================================================================

bool VtkXmlWriter::write() {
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

// =============================================================================
// VtkPvtiWriter
// =============================================================================

bool VtkPvtiWriter::write() {
    std::ofstream out(filepath_);
    if (!out.is_open()) {
        OPENCAL_ERROR("VtkPvtiWriter: cannot open ", filepath_);
        return false;
    }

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

} // namespace opencal::io
