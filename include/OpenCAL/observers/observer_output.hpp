#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/io/async_export.hpp>
#include <OpenCAL/io/vtk_xml.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/observers/output_naming.hpp>
#include <fstream>
#include <array>
#include <string>
#include <vector>
#include <map>
#include <filesystem>
#include <iomanip>

namespace opencal {
struct SimulationAssembly;
}

namespace opencal::observers {

/// 一片快照的附加字段（前缀 + 视图）：副分布宏观场与块上的标量数组。
///
/// 这些字段不能塞进 MacroFieldView（它只能表达 rho/u），所以作为与主宏观场
/// 并列的参数传入。前缀为空表示直接使用字段自身的名字。
struct SnapshotField {
    domain::AnyFieldView view;
    std::string prefix;
};

/// 一个 piece：宏观视图与它在分解下的身份必须绑在一起，文件名由同一个 key
/// 拼出，避免「视图在一处、名字在另一处」的漂移。
struct PieceSpec {
    domain::MacroFieldView view;
    naming::PieceKey key;
};

/// 并行输出所需的静态布局，由调用方在配置期从装配体取一次。
///
/// PVTI 的 WholeExtent、halo 与 piece 清单都来自这里；piece 的身份（rank /
/// 块号 / 是否带后缀）随 key 一起存放，输出层不再重新推导。
struct SnapshotLayout {
    std::array<core::Index, 3> global{1, 1, 1};
    std::array<int, 3> halo{0, 0, 0};

    struct Piece {
        naming::PieceKey key;
        int x0 = 0, x1 = 0, y0 = 0, y1 = 0, z0 = 0, z1 = 0;
    };
    /// 全局一致的 piece 清单（来自分解拓扑）。
    std::vector<Piece> pieces;
};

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
 *   - Consistent file naming: stems come from observers/output_naming.hpp,
 *     which appends the rank and block suffixes required by the decomposition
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
    explicit ObserverOutput(const std::string& output_dir);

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
                      const std::vector<std::string>& columns);

    void register_vti(const std::string& name);

    // =========================================================================
    // Write
    // =========================================================================

    /// Unified VTK ImageData snapshot.
    ///
    /// 返回值表示「已提交」：true 意味着每块都已交付（同步路径已写成，异步路径
    /// 已入队），false 只有一个含义——没有任何一块产出。写盘失败不走返回值：
    /// 同步路径直接抛异常，异步路径的异常由 IO 队列记账、Simulation 的 drain
    /// 报告并使运行失败。
    ///
    /// PVTI 清单走队列的保序通道，piece 走并行通道，两者进的是同一个导出队列
    /// 但本 rank 内的完成先后没有保证；跨 rank 的可见性只保证在运行结束的统一
    /// drain 之后。读输出目录应等 drain 完成，不能依赖「清单出现即代表数据就绪」。
    ///
    /// key 描述这份快照属于哪个 rank、哪个块：分解运行必须带上它，否则同一个
    /// rank 的多块会写到同一个文件。默认值取自当前 MPI 环境与「单块」假设。
    bool write_vti_snapshot(const std::string& channel,
                            const domain::MacroFieldView& macro,
                            core::Index step,
                            double dx, double dy, double dz,
                            const std::vector<domain::AnyFieldView>& fields,
                            int index_width = 8,
                            const naming::PieceKey& key =
                                naming::local_key(0, false));

    /// Primary user-facing overload: macro field + optional extra field.
    bool write_vti_snapshot(const std::string& channel,
                            const domain::MacroFieldView& macro,
                            core::Index step,
                            const domain::AnyFieldView* extra = nullptr,
                            const naming::PieceKey& key =
                                naming::local_key(0, false));

    /// 按块收集好的 piece 与显式布局：视图与命名身份同源，输出层不再读装配体。
    bool write_vti_snapshot(const std::string& channel,
                            const std::vector<PieceSpec>& pieces,
                            core::Index step,
                            double dx, double dy, double dz,
                            const std::vector<std::vector<SnapshotField>>& extras,
                            const SnapshotLayout& layout,
                            int index_width = 8);

    // =========================================================================
    // Async delivery
    // =========================================================================

    /// 绑定后台写盘队列。未绑定时快照在调用线程直接写（测试与库调用）。
    void set_export_queue(io::AsyncExportQueue* queue) { queue_ = queue; }

    // =========================================================================
    // Manifest
    // =========================================================================

    /// Write metadata.yaml manifest with all registered channels.
    void write_manifest(core::Index Nx = 0, core::Index Ny = 0, core::Index Nz = 0,
                        double Re = 0, double tau = 0);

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
    /// 快照写盘队列；为空时同步写。
    io::AsyncExportQueue* queue_ = nullptr;
};

/// Write the end-of-run manifest for the primary macro block, when present.
/// Keeps output bookkeeping out of the Simulation facade.
void write_run_manifest(const SimulationAssembly& sim,
                        const std::string& output_dir,
                        const std::string& channel = "field");

} // namespace opencal::observers
