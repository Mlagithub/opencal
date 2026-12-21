#include <OpenCAL/io/vtk_xml.hpp>

#include <OpenCAL/io/atomic_file.hpp>

#include <utility>

namespace opencal::io {

// =============================================================================
// VtkImageSnapshot
// =============================================================================

std::size_t VtkImageSnapshot::staged_bytes() const {
    std::size_t bytes = 0;
    for (const auto& array : arrays)
        bytes += array.values.size() * sizeof(core::real_t);
    return bytes;
}

namespace {

/// One `<DataArray ...>base64</DataArray>` element, appended to `body`.
void append_array_element(std::string& body, const VtkArrayData& array) {
    std::ostringstream head;
    head << "        <DataArray type=\"" << detail::vtk_real_type() << "\""
         << " Name=\"" << array.name << "\""
         << " NumberOfComponents=\"" << array.components << "\""
         << " format=\"binary\">";
    body += head.str();
    detail::append_binary_array(body, array.values.data(), array.values.size());
    body += "\n        </DataArray>\n";
}

} // namespace

bool VtkImageSnapshot::write() const {
    std::ostringstream head;
    head << "<?xml version=\"1.0\"?>\n"
         << "<VTKFile type=\"ImageData\" version=\"1.0\""
         << " byte_order=\"BigEndian\""
         << " header_type=\"UInt32\">\n"
         << "  <ImageData WholeExtent=\"" << gnx_min << " " << gnx_max
         << " " << gny_min << " " << gny_max
         << " " << gnz_min << " " << gnz_max << "\""
         << " Origin=\"0 0 0\""
         << " Spacing=\"" << dx << " " << dy << " " << dz << "\">\n"
         << "    <Piece Extent=\""
         << ox << " " << (ox + static_cast<int>(nx) - 1) << " "
         << oy << " " << (oy + static_cast<int>(ny) - 1) << " "
         << oz << " " << (oz + static_cast<int>(nz) - 1) << "\">\n"
         << "      <PointData";

    const VtkArrayData* first_scalar = nullptr;
    const VtkArrayData* first_vector = nullptr;
    for (const auto& array : arrays) {
        if (array.vector) {
            if (first_vector == nullptr) first_vector = &array;
        } else if (first_scalar == nullptr) {
            first_scalar = &array;
        }
    }
    if (first_scalar != nullptr)
        head << " Scalars=\"" << first_scalar->name << "\"";
    if (first_vector != nullptr)
        head << " Vectors=\"" << first_vector->name << "\"";
    head << ">\n";

    std::string body = head.str();
    // base64 每 3 字节输出 4 字符，膨胀率是 4/3；每个 DataArray 还要多出一段
    // 元素头与 4 字节大端长度前缀。按真实膨胀率预留，峰值只剩「字段值拷贝 +
    // 编码结果」两份，不会因为过量预留把拼接峰值推到三倍。
    const std::size_t staged = staged_bytes();
    body.reserve(body.size() + (staged + 2) / 3 * 4 +
                 arrays.size() * 256 + 1024);

    // 标量在前、向量在后：与 add_field 的收集顺序一致。
    for (const auto& array : arrays)
        if (!array.vector) append_array_element(body, array);
    for (const auto& array : arrays)
        if (array.vector) append_array_element(body, array);

    body += "      </PointData>\n"
            "    </Piece>\n"
            "  </ImageData>\n";

    if (!field_data.empty()) {
        body += "  <FieldData>\n";
        for (const auto& [key, val] : field_data) {
            body += "    <DataArray type=\"String\""
                    " Name=\"" + key + "\""
                    " NumberOfTuples=\"1\">\n"
                    "      " + val + "\n"
                    "    </DataArray>\n";
        }
        body += "  </FieldData>\n";
    }

    body += "</VTKFile>\n";

    // 快照在运行中就可能被外部读到：临时名落盘后原子替换，读方不会看到半份
    // XML，也不会看到文件短暂消失。
    if (!write_text_file_atomic(filepath, body)) {
        OPENCAL_ERROR("VtkImageSnapshot: write failed for ", filepath);
        return false;
    }
    return true;
}

bool write_text_file(const std::string& path, const std::string& body) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open())
        return false;
    out.write(body.data(), static_cast<std::streamsize>(body.size()));
    return static_cast<bool>(out);
}

// =============================================================================
// VtkXmlWriter
// =============================================================================

VtkImageSnapshot VtkXmlWriter::snapshot() const {
    VtkImageSnapshot snap;
    snap.filepath = filepath_;
    snap.nx = nx_;
    snap.ny = ny_;
    snap.nz = nz_;
    snap.dx = dx_;
    snap.dy = dy_;
    snap.dz = dz_;
    snap.ox = ox_;
    snap.oy = oy_;
    snap.oz = oz_;
    snap.gnx_min = gnx_min_;
    snap.gnx_max = gnx_max_;
    snap.gny_min = gny_min_;
    snap.gny_max = gny_max_;
    snap.gnz_min = gnz_min_;
    snap.gnz_max = gnz_max_;
    snap.field_data = field_data_;

    // 向量组与散列标量的分组规则与 add_field() 完全相同，只是数据在这里
    // 一次拷出，写文件时不再触碰模拟缓冲区。
    for (auto& v : vectors_) {
        VtkArrayData array;
        array.name = v.name;
        array.components = 3;
        array.vector = true;
        array.values.resize(static_cast<std::size_t>(num_points_) * 3);
        for (core::Index i = 0; i < num_points_; ++i) {
            array.values[i * 3 + 0] = static_cast<core::real_t>(v.ux[i]);
            array.values[i * 3 + 1] = static_cast<core::real_t>(v.uy[i]);
            array.values[i * 3 + 2] =
                v.uz ? static_cast<core::real_t>(v.uz[i]) : core::real_t(0);
        }
        snap.arrays.push_back(std::move(array));
    }
    for (auto& s : scalars_) {
        VtkArrayData array;
        array.name = s.name;
        array.components = 1;
        array.vector = false;
        array.values.resize(static_cast<std::size_t>(num_points_));
        for (core::Index i = 0; i < num_points_; ++i)
            array.values[i] = static_cast<core::real_t>(s.data[i]);
        snap.arrays.push_back(std::move(array));
    }
    return snap;
}

bool VtkXmlWriter::write() {
    return snapshot().write();
}

// =============================================================================
// VtkPvtiWriter
// =============================================================================

bool VtkPvtiWriter::write() {
    const std::string body = render();
    if (!write_text_file(filepath_, body)) {
        OPENCAL_ERROR("VtkPvtiWriter: write failed for ", filepath_);
        return false;
    }
    return true;
}

std::string VtkPvtiWriter::render() const {
    std::ostringstream out;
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

    for (const auto& p : pieces_) {
        out << "    <Piece Extent=\""
            << p.x0 << " " << p.x1 << " "
            << p.y0 << " " << p.y1 << " "
            << p.z0 << " " << p.z1 << "\""
            << " Source=\"" << p.filename << "\"/>\n";
    }
    out << "  </PImageData>\n</VTKFile>\n";
    return out.str();
}

} // namespace opencal::io
