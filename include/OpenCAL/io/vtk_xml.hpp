#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/io/logger.hpp>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <iomanip>
#include <cstring>
#include <map>

namespace opencal::io {

namespace detail {

/// VTK XML type string for core::real_t: "Float32" or "Float64".
inline constexpr const char* vtk_real_type() {
    if constexpr (sizeof(core::real_t) == 4) return "Float32";
    else return "Float64";
}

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

/// Write base64 without line breaks into a pre-sized output buffer.
/// Appends to `out`; the caller reserves room so the encode loop does not
/// reallocate once per element.
inline void append_base64(std::string& out, const unsigned char* data,
                          std::size_t byte_count) {
    static const char T[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const std::size_t base = out.size();
    out.resize(base + ((byte_count + 2) / 3) * 4);
    char* dst = out.data() + base;
    for (std::size_t i = 0; i < byte_count; i += 3) {
        unsigned b0 = data[i];
        unsigned b1 = (i + 1 < byte_count) ? data[i + 1] : 0;
        unsigned b2 = (i + 2 < byte_count) ? data[i + 2] : 0;
        unsigned triple = (b0 << 16) | (b1 << 8) | b2;
        *dst++ = T[(triple >> 18) & 0x3F];
        *dst++ = T[(triple >> 12) & 0x3F];
        *dst++ = ((i + 1 < byte_count) ? T[(triple >> 6) & 0x3F] : '=');
        *dst++ = ((i + 2 < byte_count) ? T[triple & 0x3F] : '=');
    }
}

/// Append one VTK XML binary array to `out`.
/// The ENTIRE content (header + data) is base64-encoded.
/// Decoded bytes: [4-byte big-endian header = # of bytes of core::real_t data]
///                [core::real_t data, each core::real_t in big-endian]
inline void append_binary_array(std::string& out, const core::real_t* data,
                                std::size_t count) {
    constexpr std::size_t elem_size = sizeof(core::real_t);
    const std::size_t data_bytes = count * elem_size;
    const std::size_t total = sizeof(uint32_t) + data_bytes;
    std::vector<unsigned char> buf(total);

    // Header: uint32 big-endian = number of bytes of core::real_t data
    uint32_t nbytes = static_cast<uint32_t>(data_bytes);
    uint32_t h_be = htobe32(nbytes);
    std::memcpy(buf.data(), &h_be, sizeof(h_be));

    // Data: each core::real_t in big-endian (4 or 8 bytes depending on real_t)
    for (std::size_t i = 0; i < count; ++i) {
        if constexpr (elem_size == 4) {
            uint32_t raw;
            std::memcpy(&raw, &data[i], sizeof(raw));
            uint32_t be = htobe32(raw);
            std::memcpy(buf.data() + sizeof(uint32_t) + i * elem_size, &be, elem_size);
        } else if constexpr (elem_size == 8) {
            uint64_t raw;
            std::memcpy(&raw, &data[i], sizeof(raw));
            uint64_t be = htobe64(raw);
            std::memcpy(buf.data() + sizeof(uint32_t) + i * elem_size, &be, elem_size);
        }
    }

    append_base64(out, buf.data(), total);
}

} // namespace detail

// =============================================================================
//  VtkArrayData / VtkImageSnapshot — 与模拟缓冲区解耦的 VTI piece
// =============================================================================
//
//  主线程把字段拷进 VtkArrayData，之后写文件的线程只看到这份拷贝。这样异步
//  写盘不会跨步持有模拟视图，也不会在写文件时读到下一步的数据。

/// 一段已经拷出模拟缓冲区的 DataArray。
struct VtkArrayData {
    std::string name;
    /// 分量数：`vector == true` 时固定 3，否则为 1。
    int components = 1;
    /// 由向量组收集而来的三分量数组。输出顺序先标量、后向量，与同步写入器
    /// 收集字段的顺序一致。
    bool vector = false;
    /// 节点交错布局：values[node * components + component]。
    std::vector<core::real_t> values;
};

/// 一份完整的 VTI piece：文件名、extent、Spacing 与 FieldData 都由主线程
/// 决定，write() 只做编码与落盘。
struct VtkImageSnapshot {
    std::string filepath;
    core::Index nx = 0, ny = 0, nz = 1;
    double dx = 1.0, dy = 1.0, dz = 1.0;
    int ox = 0, oy = 0, oz = 0;
    int gnx_min = 0, gnx_max = 0;
    int gny_min = 0, gny_max = 0;
    int gnz_min = 0, gnz_max = 0;
    std::vector<VtkArrayData> arrays;
    std::map<std::string, std::string> field_data;

    /// staging 数据量（字段值字节数），用于同步/异步阈值判断。
    std::size_t staged_bytes() const;
    /// 编码（大端 + base64 写入预分配缓冲）并一次写出整个文件。
    bool write() const;
};

/// 把一段已经渲染好的文本一次写盘，失败返回 false（错误信息由调用方补充）。
/// 渲染与落盘分开是为了让清单能被搬进写盘队列：主线程只产出文本。
bool write_text_file(const std::string& path, const std::string& body);

// =============================================================================
// VTK XML ImageData (.vti) Writer
// =============================================================================
//
// Writes VTK ImageData format — a regular, axis-aligned, uniformly-spaced grid.
// This is the correct format for Phase 1 MPI: every block after uniform
// decomposition is a rectangular cuboid, so Piece Extent + WholeExtent
// faithfully represent the domain.
//
// Limitation: ImageData does NOT support non-rectangular blocks or varying
// resolution within a single piece.  When AMR or non-uniform (METIS graph)
// decomposition introduces irregular block shapes or cross-resolution
// boundaries, the writer must switch to VTK StructuredGrid (retains regular
// topology but allows non-rectangular per-piece extents) or vtkOverlappingAMR
// / .vthb for hierarchical data.
//
// For now, for uniform-BlockForest decomposition with blocks ≥ 1 per rank,
// ImageData is correct and efficient.

class VtkXmlWriter {
public:
    VtkXmlWriter(const std::string& filepath,
                 domain::AnyFieldView field,
                 core::Index nx, core::Index ny, core::Index nz,
                 double dx = 1.0, double dy = 1.0, double dz = 1.0)
        : filepath_(filepath), num_points_(field.num_nodes()),
          dx_(dx), dy_(dy), dz_(dz),
          ox_(0), oy_(0), oz_(0),
          gnx_min_(0), gny_min_(0), gnz_min_(0),
          gnx_max_(static_cast<int>(nx) - 1),
          gny_max_(static_cast<int>(ny) - 1),
          gnz_max_(static_cast<int>(nz) - 1),
          nx_(nx), ny_(ny), nz_(nz)
    {}

    /// Set the global-coordinate extent for this parallel piece.
    /// (ox, oy, oz) is the origin of this block within the global grid
    /// (in node-index space, 0-based).  (gnx, gny, gnz) is the total
    /// global grid size.
    ///
    /// For uniform decomposition every block is rectangular — the piece
    /// extent is simply [ox, ox+nx-1] × [oy, oy+ny-1] × [oz, oz+nz-1].
    void set_global_extent(int ox, int oy, int oz,
                           int gnx_min, int gnx_max,
                           int gny_min, int gny_max,
                           int gnz_min, int gnz_max)
    {
        ox_ = ox;
        oy_ = oy;
        oz_ = oz;
        gnx_min_ = gnx_min; gnx_max_ = gnx_max;
        gny_min_ = gny_min; gny_max_ = gny_max;
        gnz_min_ = gnz_min; gnz_max_ = gnz_max;
    }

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
            add_vector(prefix + vg.name, field.data(vg.x_idx), field.data(vg.y_idx), uz_ptr);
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

    /// 把当前写入器持有的一切（含活动指针指向的数值）拷成快照。
    /// 同步写与后台写共用同一套字节布局，两条路径因此产出相同文件。
    VtkImageSnapshot snapshot() const;

    bool write();

private:
    struct SEntry { std::string name; const core::real_t* data; };
    struct VEntry { std::string name; const core::real_t* ux, *uy, *uz; };

    std::string filepath_;
    core::Index num_points_;
    double dx_, dy_, dz_;
    int ox_, oy_, oz_;
    int gnx_min_, gnx_max_, gny_min_, gny_max_, gnz_min_, gnz_max_;
    core::Index nx_, ny_, nz_;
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
                  int gnx_min, int gnx_max, int gny_min, int gny_max, int gnz_min, int gnz_max,
                  double dx = 1.0, double dy = 1.0, double dz = 1.0)
        : filepath_(filepath),
          gnx_min_(gnx_min), gnx_max_(gnx_max),
          gny_min_(gny_min), gny_max_(gny_max),
          gnz_min_(gnz_min), gnz_max_(gnz_max),
          dx_(dx), dy_(dy), dz_(dz)
    {}

    void add_piece(const std::string& vti_filename,
                   int x0, int x1,
                   int y0, int y1,
                   int z0, int z1)
    {
        pieces_.push_back({vti_filename, x0, x1, y0, y1, z0, z1});
    }

    void add_scalar(const std::string& name) {
        scalars_.push_back(name);
    }

    void add_vector(const std::string& name) {
        vectors_.push_back(name);
    }

    /// 渲染整份清单文本（不落盘）。
    ///
    /// 拆出来是为了让清单与它描述的 piece 走同一条交付路径：piece 在写盘
    /// 队列里时，清单在主线程直接写会先于本 rank 的数据可见。
    std::string render() const;

    bool write();

private:
    struct Piece { std::string filename; int x0, x1, y0, y1, z0, z1; };
    std::string filepath_;
    int gnx_min_, gnx_max_, gny_min_, gny_max_, gnz_min_, gnz_max_;
    double dx_, dy_, dz_;
    std::vector<Piece> pieces_;
    std::vector<std::string> scalars_;
    std::vector<std::string> vectors_;
};

} // namespace opencal::io
