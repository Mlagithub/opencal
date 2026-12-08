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
        << "  <ImageData WholeExtent=\"" << gnx_min_ << " " << gnx_max_
        << " " << gny_min_ << " " << gny_max_
        << " " << gnz_min_ << " " << gnz_max_ << "\""
        << " Origin=\"0 0 0\""
        << " Spacing=\"" << dx_ << " " << dy_ << " " << dz_ << "\">\n"
        << "    <Piece Extent=\""
        << ox_ << " " << (ox_ + static_cast<int>(nx_) - 1) << " "
        << oy_ << " " << (oy_ + static_cast<int>(ny_) - 1) << " "
        << oz_ << " " << (oz_ + static_cast<int>(nz_) - 1) << "\">\n"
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
        out << "        <DataArray type=\"" << detail::vtk_real_type() << "\""
            << " Name=\"" << s.name << "\""
            << " NumberOfComponents=\"1\""
            << " format=\"binary\">";

        // Convert to core::real_t
        std::vector<core::real_t> fbuf(num_points_);
        for (core::Index i = 0; i < num_points_; ++i)
            fbuf[i] = static_cast<core::real_t>(s.data[i]);

        detail::write_vtk_binary(out, fbuf.data(), num_points_);
        out << "\n        </DataArray>\n";
    }

    // Vectors
    for (auto& v : vectors_) {
        out << "        <DataArray type=\"" << detail::vtk_real_type() << "\""
            << " Name=\"" << v.name << "\""
            << " NumberOfComponents=\"3\""
            << " format=\"binary\">";

        std::vector<core::real_t> fbuf(num_points_ * 3);
        for (core::Index i = 0; i < num_points_; ++i) {
            fbuf[i * 3 + 0] = static_cast<core::real_t>(v.ux[i]);
            fbuf[i * 3 + 1] = static_cast<core::real_t>(v.uy[i]);
            fbuf[i * 3 + 2] = v.uz ? static_cast<core::real_t>(v.uz[i]) : core::real_t(0);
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
        << "  <PImageData WholeExtent=\"" << gnx_min_ << " " << gnx_max_
        << " " << gny_min_ << " " << gny_max_
        << " " << gnz_min_ << " " << gnz_max_ << "\""
        << " GhostLevel=\"0\""
        << " Origin=\"0 0 0\""
        << " Spacing=\"" << dx_ << " " << dy_ << " " << dz_ << "\">\n";

    // Write PPointData with PDataArrays
    out << "    <PPointData";
    if (!scalars_.empty()) {
        out << " Scalars=\"" << scalars_[0] << "\"";
    }
    if (!vectors_.empty()) {
        out << " Vectors=\"" << vectors_[0] << "\"";
    }
    out << ">\n";

    for (const auto& s : scalars_) {
        out << "      <PDataArray type=\"" << detail::vtk_real_type() << "\" Name=\"" << s << "\" NumberOfComponents=\"1\"/>\n";
    }
    for (const auto& v : vectors_) {
        out << "      <PDataArray type=\"" << detail::vtk_real_type() << "\" Name=\"" << v << "\" NumberOfComponents=\"3\"/>\n";
    }
    out << "    </PPointData>\n";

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
