#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/io/export_sink.hpp>
#include <OpenCAL/io/vtk_xml.hpp>
#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/observers/output_naming.hpp>

#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <string>
#include <vector>

namespace opencal
{
    struct SimulationAssembly;
}

namespace opencal::observers
{

    /// 一片快照的附加字段（前缀 + 视图）：副分布宏观场与块上的标量数组。
    ///
    /// 这些字段不能塞进 MacroFieldView（它只能表达 rho/u），所以作为与主宏观场
    /// 并列的参数传入。前缀为空表示直接使用字段自身的名字。
    struct SnapshotField
    {
        domain::AnyFieldView view;
        std::string prefix;
    };

    /// 一个 piece：宏观视图与它在分解下的身份必须绑在一起，文件名由同一个 key
    /// 拼出，避免「视图在一处、名字在另一处」的漂移。
    struct PieceSpec
    {
        domain::MacroFieldView view;
        naming::PieceKey key;
    };

    /// 并行输出所需的静态布局，由调用方在配置期从装配体取一次。
    ///
    /// PVTI 的 WholeExtent、halo 与 piece 清单都来自这里；piece 的身份（rank /
    /// 块号 / 是否带后缀）随 key 一起存放，输出层不再重新推导。
    struct SnapshotLayout
    {
        core::LatticeBox global{{0, 0, 0}, {1, 1, 1}};
        core::LatticeIndex halo{0, 0, 0};

        struct Piece
        {
            naming::PieceKey key;
            core::LatticeBox bounds;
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
    class ObserverOutput
    {
      public:
        /**
         * @param output_dir  Root output directory.
         * @param sink        产物交付入口；未绑定时快照与清单在调用线程直接写。
         */
        explicit ObserverOutput(const std::string &output_dir,
                                io::ExportSink sink = io::ExportSink{});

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
        void register_csv(const std::string &name, const std::vector<std::string> &columns);

        void register_vti(const std::string &name);

        // =========================================================================
        // Write
        // =========================================================================

        /// Unified VTK ImageData snapshot.
        ///
        /// 返回值只表示「已受理」：true 意味着每块都已交付（立即模式已写成，sink
        /// 模式已入队），false 只有一个含义——没有任何一块产出。落盘成败不走返回值：
        /// 立即模式下致命失败当场抛出；绑定执行器后（无论 IOThreads 是 0 还是 N）
        /// 失败由执行器的 drain 统一上报并使运行失败。
        ///
        /// 清单属于同一组产物，执行器保证它在该组全部片提交之后才发布；跨 rank 的
        /// 完整性只保证在所有 rank 的 drain 之后，下游仍需结合退出码判断。
        ///
        /// key 描述这份快照属于哪个 rank、哪个块：分解运行必须带上它，否则同一个
        /// rank 的多块会写到同一个文件。默认值取自当前 MPI 环境与「单块」假设。
        bool write_vti_snapshot(const std::string &channel, const domain::MacroFieldView &macro,
                                core::Index step, double spacing_x, double spacing_y,
                                double spacing_z, const std::vector<domain::AnyFieldView> &fields,
                                int index_width = 8,
                                const naming::PieceKey &key = naming::local_key(0, false));

        /// Primary user-facing overload: macro field + optional extra field.
        bool write_vti_snapshot(const std::string &channel, const domain::MacroFieldView &macro,
                                core::Index step, const domain::AnyFieldView *extra = nullptr,
                                const naming::PieceKey &key = naming::local_key(0, false));

        /// 按块收集好的 piece 与显式布局：视图与命名身份同源，输出层不再读装配体。
        bool write_vti_snapshot(const std::string &channel, const std::vector<PieceSpec> &pieces,
                                core::Index step, double spacing_x, double spacing_y,
                                double spacing_z,
                                const std::vector<std::vector<SnapshotField>> &extras,
                                const SnapshotLayout &layout, int index_width = 8);

        // =========================================================================
        // Manifest
        // =========================================================================

        /// Write metadata.yaml manifest with all registered channels.
        ///
        /// 元数据是后处理解析命名与网格的依据，写失败按致命处理：立即模式抛出，
        /// 绑定执行器后由 drain 上报，不再静默缺文件。
        bool write_manifest(core::Index Nx = 0, core::Index Ny = 0, core::Index Nz = 0,
                            double Re = 0, double tau = 0);

        // =========================================================================
        // Query
        // =========================================================================

        const std::string &dir() const
        {
            return output_dir_;
        }

      private:
        struct Channel
        {
            std::string name;
            std::string ext;
            std::vector<std::string> columns;
        };

        /// 元数据文本：渲染在主线程完成，任务只写字节。
        std::string render_manifest(core::Index Nx, core::Index Ny, core::Index Nz, double Re,
                                    double tau) const;

        std::string output_dir_;
        std::map<std::string, Channel> channels_;
        /// 产物交付入口；未绑定时同步写。
        io::ExportSink sink_;
    };

    /// Write the end-of-run manifest for the primary macro block, when present.
    /// Keeps output bookkeeping out of the Simulation facade.
    void write_run_manifest(const SimulationAssembly &sim, const std::string &output_dir,
                            const std::string &channel = "field");

} // namespace opencal::observers
