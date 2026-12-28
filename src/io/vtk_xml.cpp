#include <OpenCAL/io/vtk_xml.hpp>

#include <OpenCAL/io/atomic_file.hpp>

#include <utility>

namespace opencal::io
{

    // =============================================================================
    // VtkImageSnapshot
    // =============================================================================

    VtkImageSnapshot VtkImageSnapshot::piece(std::string filepath, core::Index nx, core::Index ny,
                                             core::Index nz, double spacing_x, double spacing_y,
                                             double spacing_z)
    {
        ASSERT_ENSURE(nx > 0 && ny > 0 && nz > 0, ConfigValidationFailed, "VtkImageSnapshot",
                      "snapshot dimensions must be positive");
        VtkImageSnapshot snapshot;
        snapshot.filepath = std::move(filepath);
        snapshot.nx = nx;
        snapshot.ny = ny;
        snapshot.nz = nz;
        snapshot.spacing_x = spacing_x;
        snapshot.spacing_y = spacing_y;
        snapshot.spacing_z = spacing_z;
        snapshot.gnx_max = static_cast<int>(nx) - 1;
        snapshot.gny_max = static_cast<int>(ny) - 1;
        snapshot.gnz_max = static_cast<int>(nz) - 1;
        return snapshot;
    }

    VtkImageSnapshot VtkImageSnapshot::materialized() const
    {
        // 借用来源在这里落成自有拷贝：调用方跨线程或跨步保留快照时，字段可能
        // 已经推进到下一步。同步写不经过这里，因此不产生这份拷贝。
        VtkImageSnapshot copy = *this;
        for (auto &array : copy.arrays)
        {
            if (!array.values.empty())
                continue;
            const std::size_t nodes = array.borrowed_nodes;
            const auto components = static_cast<std::size_t>(array.components);
            array.values.assign(nodes * components, core::real_t(0));
            for (int c = 0; c < array.components; ++c)
            {
                const core::real_t *src = array.borrowed[c];
                if (src == nullptr)
                    continue;
                for (std::size_t i = 0; i < nodes; ++i)
                    array.values[i * components + static_cast<std::size_t>(c)] = src[i];
            }
            array.borrowed[0] = array.borrowed[1] = array.borrowed[2] = nullptr;
            array.borrowed_nodes = 0;
        }
        return copy;
    }

    std::size_t VtkImageSnapshot::staged_bytes() const
    {
        std::size_t bytes = 0;
        for (const auto &array : arrays)
            bytes += array.value_count() * sizeof(core::real_t);
        return bytes;
    }

    namespace
    {

        /// 三分量数组的编码：直接从三个分量数组按节点交错写入大端缓冲，避免先把
        /// 它们合成一份交错的临时数组。空分量（2D 的 uz）按 0 写出。
        void append_vector_array(std::string &body, const core::real_t *ux, const core::real_t *uy,
                                 const core::real_t *uz, std::size_t nodes)
        {
            constexpr std::size_t elem_size = sizeof(core::real_t);
            const std::size_t data_bytes = nodes * 3 * elem_size;
            const std::size_t total = sizeof(uint32_t) + data_bytes;
            std::vector<unsigned char> buf(total);

            const uint32_t nbytes = static_cast<uint32_t>(data_bytes);
            const uint32_t h_be = detail::htobe32(nbytes);
            std::memcpy(buf.data(), &h_be, sizeof(h_be));

            const core::real_t *src[3] = {ux, uy, uz};
            for (std::size_t i = 0; i < nodes; ++i)
            {
                for (int c = 0; c < 3; ++c)
                {
                    unsigned char *dst = buf.data() + sizeof(uint32_t) +
                                         (i * 3 + static_cast<std::size_t>(c)) * elem_size;
                    if (src[c] == nullptr)
                    {
                        std::memset(dst, 0, elem_size);
                        continue;
                    }
                    if constexpr (elem_size == 4)
                    {
                        uint32_t raw;
                        std::memcpy(&raw, &src[c][i], sizeof(raw));
                        const uint32_t be = detail::htobe32(raw);
                        std::memcpy(dst, &be, sizeof(be));
                    }
                    else
                    {
                        uint64_t raw;
                        std::memcpy(&raw, &src[c][i], sizeof(raw));
                        const uint64_t be = detail::htobe64(raw);
                        std::memcpy(dst, &be, sizeof(be));
                    }
                }
            }
            detail::append_base64(body, buf.data(), total);
        }

        /// One `<DataArray ...>base64</DataArray>` element, appended to `body`.
        void append_array_element(std::string &body, const VtkArrayData &array)
        {
            std::ostringstream head;
            head << "        <DataArray type=\"" << detail::vtk_real_type() << "\""
                 << " Name=\"" << array.name << "\""
                 << " NumberOfComponents=\"" << array.components << "\""
                 << " format=\"binary\">";
            body += head.str();
            if (!array.values.empty())
            {
                detail::append_binary_array(body, array.values.data(), array.values.size());
            }
            else if (array.components == 3)
            {
                append_vector_array(body, array.borrowed[0], array.borrowed[1], array.borrowed[2],
                                    array.borrowed_nodes);
            }
            else
            {
                detail::append_binary_array(body, array.borrowed[0], array.borrowed_nodes);
            }
            body += "\n        </DataArray>\n";
        }

    } // namespace

    bool VtkImageSnapshot::write() const
    {
        std::ostringstream head;
        head << "<?xml version=\"1.0\"?>\n"
             << "<VTKFile type=\"ImageData\" version=\"1.0\""
             << " byte_order=\"BigEndian\""
             << " header_type=\"UInt32\">\n"
             << "  <ImageData WholeExtent=\"" << gnx_min << " " << gnx_max << " " << gny_min << " "
             << gny_max << " " << gnz_min << " " << gnz_max << "\""
             << " Origin=\"0 0 0\""
             << " Spacing=\"" << spacing_x << " " << spacing_y << " " << spacing_z << "\">\n"
             << "    <Piece Extent=\"" << ox << " " << (ox + static_cast<int>(nx) - 1) << " " << oy
             << " " << (oy + static_cast<int>(ny) - 1) << " " << oz << " "
             << (oz + static_cast<int>(nz) - 1) << "\">\n"
             << "      <PointData";

        const VtkArrayData *first_scalar = nullptr;
        const VtkArrayData *first_vector = nullptr;
        for (const auto &array : arrays)
        {
            if (array.vector)
            {
                if (first_vector == nullptr)
                    first_vector = &array;
            }
            else if (first_scalar == nullptr)
            {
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
        body.reserve(body.size() + (staged + 2) / 3 * 4 + arrays.size() * 256 + 1024);

        // 标量在前、向量在后：与 add_field 的收集顺序一致。
        for (const auto &array : arrays)
            if (!array.vector)
                append_array_element(body, array);
        for (const auto &array : arrays)
            if (array.vector)
                append_array_element(body, array);

        body += "      </PointData>\n"
                "    </Piece>\n"
                "  </ImageData>\n";

        if (!field_data.empty())
        {
            body += "  <FieldData>\n";
            for (const auto &[key, val] : field_data)
            {
                body += "    <DataArray type=\"String\""
                        " Name=\"" +
                        key +
                        "\""
                        " NumberOfTuples=\"1\">\n"
                        "      " +
                        val +
                        "\n"
                        "    </DataArray>\n";
            }
            body += "  </FieldData>\n";
        }

        body += "</VTKFile>\n";

        // 快照在运行中就可能被外部读到：临时名落盘后原子替换，读方不会看到半份
        // XML，也不会看到文件短暂消失。
        if (!write_text_file_atomic(filepath, body))
        {
            OPENCAL_ERROR("VtkImageSnapshot: write failed for ", filepath);
            return false;
        }
        return true;
    }

    // =============================================================================
    // VtkXmlWriter
    // =============================================================================

    void append_field_arrays(VtkImageSnapshot &snapshot, domain::AnyFieldView field,
                             const std::string &prefix)
    {
        const core::Index nodes = field.num_nodes();
        std::vector<bool> grouped(static_cast<std::size_t>(field.num_components()), false);

        for (int g = 0; g < field.num_vec_groups(); ++g)
        {
            const domain::VecGroupInfo vg = field.vec_group(g);
            VtkArrayData array;
            array.name = prefix + vg.name;
            array.components = 3;
            array.vector = true;
            array.values.resize(static_cast<std::size_t>(nodes) * 3);
            const core::real_t *ux = field.data(vg.x_idx);
            const core::real_t *uy = field.data(vg.y_idx);
            const core::real_t *uz = (vg.z_idx >= 0) ? field.data(vg.z_idx) : nullptr;
            for (core::Index i = 0; i < nodes; ++i)
            {
                array.values[static_cast<std::size_t>(i) * 3 + 0] = ux[i];
                array.values[static_cast<std::size_t>(i) * 3 + 1] = uy[i];
                array.values[static_cast<std::size_t>(i) * 3 + 2] = uz ? uz[i] : core::real_t(0);
            }
            grouped[static_cast<std::size_t>(vg.x_idx)] = true;
            grouped[static_cast<std::size_t>(vg.y_idx)] = true;
            if (vg.z_idx >= 0)
                grouped[static_cast<std::size_t>(vg.z_idx)] = true;
            snapshot.arrays.push_back(std::move(array));
        }

        for (int c = 0; c < field.num_components(); ++c)
        {
            if (grouped[static_cast<std::size_t>(c)])
                continue;
            VtkArrayData array;
            array.name = prefix + field.name(c);
            array.components = 1;
            array.vector = false;
            const core::real_t *src = field.data(c);
            array.values.assign(src, src + nodes);
            snapshot.arrays.push_back(std::move(array));
        }
    }

    // =============================================================================
    // VtkPvtiWriter
    // =============================================================================

    bool VtkPvtiWriter::write()
    {
        // 与其它整文件产物共用原子替换：清单要么不存在，要么完整可见。
        if (!write_text_file_atomic(filepath_, render()))
        {
            OPENCAL_ERROR("VtkPvtiWriter: write failed for ", filepath_);
            return false;
        }
        return true;
    }

    std::string VtkPvtiWriter::render() const
    {
        std::ostringstream out;
        out << "<?xml version=\"1.0\"?>\n"
            << "<VTKFile type=\"PImageData\" version=\"1.0\""
            << " byte_order=\"BigEndian\">\n"
            << "  <PImageData WholeExtent=\"" << gnx_min_ << " " << gnx_max_ << " " << gny_min_
            << " " << gny_max_ << " " << gnz_min_ << " " << gnz_max_ << "\""
            << " GhostLevel=\"0\""
            << " Origin=\"0 0 0\""
            << " Spacing=\"" << spacing_x_ << " " << spacing_y_ << " " << spacing_z_ << "\">\n";

        // Write PPointData with PDataArrays
        out << "    <PPointData";
        if (!scalars_.empty())
        {
            out << " Scalars=\"" << scalars_[0] << "\"";
        }
        if (!vectors_.empty())
        {
            out << " Vectors=\"" << vectors_[0] << "\"";
        }
        out << ">\n";

        for (const auto &s : scalars_)
        {
            out << "      <PDataArray type=\"" << detail::vtk_real_type() << "\" Name=\"" << s
                << "\" NumberOfComponents=\"1\"/>\n";
        }
        for (const auto &v : vectors_)
        {
            out << "      <PDataArray type=\"" << detail::vtk_real_type() << "\" Name=\"" << v
                << "\" NumberOfComponents=\"3\"/>\n";
        }
        out << "    </PPointData>\n";

        for (const auto &p : pieces_)
        {
            out << "    <Piece Extent=\"" << p.x0 << " " << p.x1 << " " << p.y0 << " " << p.y1
                << " " << p.z0 << " " << p.z1 << "\""
                << " Source=\"" << p.filename << "\"/>\n";
        }
        out << "  </PImageData>\n</VTKFile>\n";
        return out.str();
    }

} // namespace opencal::io
