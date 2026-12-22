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
#include <utility>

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
//  异步交付时主线程先把字段拷进 VtkArrayData.values，之后写文件的线程只看
//  到这份拷贝，不会跨步持有模拟视图；同步写（crash dump）则可以借用现场
//  字段，写出期间数据必须存活。

/// 一段 DataArray 的数值。
///
/// 两种来源，按「是否需要跨线程/跨步存活」选择：
///   - `values` 自有拷贝：异步交付必须用它，写盘线程不能触碰模拟缓冲区；
///   - `borrowed` 借用现场字段：同步写（crash dump）直接编码，省掉一份全量
///     拷贝，代价是写出期间字段必须存活。
struct VtkArrayData {
    std::string name;
    /// 分量数：`vector == true` 时固定 3，否则为 1。
    int components = 1;
    /// 由向量组收集而来的三分量数组。输出顺序先标量、后向量，与同步写入器
    /// 收集字段的顺序一致。
    bool vector = false;
    /// 节点交错布局：values[node * components + component]。
    std::vector<core::real_t> values;
    /// 借用来源：按分量给出节点数组（最多 3 个），`values` 为空时使用。
    /// 只允许在数据仍然存活的同步写出中使用。
    const core::real_t* borrowed[3] = {nullptr, nullptr, nullptr};
    /// 借用模式的节点数。
    std::size_t borrowed_nodes = 0;

    /// 元素总数（节点数 × 分量数）。
    std::size_t value_count() const
    {
        return values.empty()
                   ? borrowed_nodes * static_cast<std::size_t>(components)
                   : values.size();
    }
};

/// 一份完整的 VTI piece：文件名、extent、Spacing 与 FieldData 都由主线程
/// 决定，write() 只做编码与落盘。数组可以是拷贝，也可以借用现场字段。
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

    /// 构造一份 piece 的几何与命名骨架。写入器与观察器都从这里起步，extent、
    /// Spacing 与 WholeExtent 只在一处推导，两条路径不会悄悄分叉。
    static VtkImageSnapshot piece(std::string filepath, core::Index nx,
                                  core::Index ny, core::Index nz,
                                  double dx = 1.0, double dy = 1.0,
                                  double dz = 1.0);

    /// 把借用数组物化成自有拷贝。需要跨线程或跨步保留快照时用它；同步写直接
    /// 调 write()，不经过这里，因而不产生全量拷贝。
    VtkImageSnapshot materialized() const;

    /// staging 数据量（字段值字节数），用于同步/异步阈值判断。
    std::size_t staged_bytes() const;
    /// 编码（大端 + base64 写入预分配缓冲）并一次写出整个文件。
    bool write() const;
};

/// 把字段拷进快照的 DataArray 列表：向量组成为三分量数组，其余组件成为
/// 标量。
///
/// 分组规则只有这一份定义：`VtkXmlWriter::add_field` 与观察器直接构造快照
/// 走的是同一条 staging 路径，两条入口因此产出同一组 DataArray。
void append_field_arrays(VtkImageSnapshot& snapshot,
                         domain::AnyFieldView field,
                         const std::string& prefix = "");

/// 写入 `Step` 字段。格式与 `VtkXmlWriter::set_field_data` 相同，直接构造
/// 快照的路径与写入器路径产出的元数据逐字节一致。
inline void set_step_field_data(VtkImageSnapshot& snapshot, core::Index step)
{
    std::ostringstream oss;
    oss << std::setprecision(12) << step;
    snapshot.field_data["Step"] = oss.str();
}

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
        : snapshot_(VtkImageSnapshot::piece(filepath, nx, ny, nz, dx, dy, dz)),
          num_points_(field.num_nodes())
    {
        // 写入器只记录来源，write() 直接编码：同步路径（crash dump）因此不会
        // 为一份用完即弃的中间快照再分配一遍全量数组。
    }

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
        snapshot_.ox = ox;
        snapshot_.oy = oy;
        snapshot_.oz = oz;
        snapshot_.gnx_min = gnx_min; snapshot_.gnx_max = gnx_max;
        snapshot_.gny_min = gny_min; snapshot_.gny_max = gny_max;
        snapshot_.gnz_min = gnz_min; snapshot_.gnz_max = gnz_max;
    }

    void add_scalar(const std::string& name,
                    const core::real_t* data,
                    const std::string& /*component_name*/ = "")
    {
        VtkArrayData array;
        array.name = name;
        array.components = 1;
        array.vector = false;
        array.borrowed[0] = data;
        array.borrowed_nodes = static_cast<std::size_t>(num_points_);
        snapshot_.arrays.push_back(std::move(array));
    }

    void add_vector(const std::string& name,
                    const core::real_t* ux,
                    const core::real_t* uy,
                    const core::real_t* uz)
    {
        VtkArrayData array;
        array.name = name;
        array.components = 3;
        array.vector = true;
        array.borrowed[0] = ux;
        array.borrowed[1] = uy;
        array.borrowed[2] = uz;
        array.borrowed_nodes = static_cast<std::size_t>(num_points_);
        snapshot_.arrays.push_back(std::move(array));
    }

    void add_field(domain::AnyFieldView field, const std::string& prefix = "")
    {
        append_field_arrays(snapshot_, field, prefix);
    }

    template <typename T>
    void set_field_data(const std::string& key, T value) {
        std::ostringstream oss;
        oss << std::setprecision(12) << value;
        snapshot_.field_data[key] = oss.str();
    }

    /// 只读访问当前快照，不拷贝数值；需要自有拷贝时对返回值调 materialized()。
    const VtkImageSnapshot& snapshot() const { return snapshot_; }

    /// 同步写出：直接编码写入器借用的现场字段，不再先整体拷一份。
    bool write() { return snapshot_.write(); }

private:
    VtkImageSnapshot snapshot_;
    core::Index num_points_;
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
