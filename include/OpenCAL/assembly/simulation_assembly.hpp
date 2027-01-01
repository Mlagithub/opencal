#pragma once
// ============================================================================
//  simulation_assembly.hpp — SimulationAssembly (all distributions equal)
// ============================================================================
//
//  Replacement for the old SimulationAssembly<Lattice>.  All distributions are
//  equal peers; there is no "primary" vs "additional" asymmetry.
//
//  Distribution stores:
//    - state (PdfStateStorage) — owning buffer + the lattice-typed view
//    - macro_view, force_view, scalar_views — direct storage (not templated)
//    - scheme (shared_ptr<IStepScheme>)

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/domain/link_table.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/interfaces/IPdfEngine.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/representation/moment/state.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/representation/pdf/state.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/representation/state_layer.hpp>
#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_assembly.hpp>
#else
namespace opencal::backend
{
    struct DeviceAssembly;
}
#endif
#include <OpenCAL/assembly/driver.hpp>
#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/dynamics/channel.hpp>
#include <OpenCAL/dynamics/material_spec.hpp>
#include <OpenCAL/io/async_export.hpp>
#include <OpenCAL/io/export_sink.hpp>

#include <configweave/config.h>

#include <any>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace opencal
{
    namespace preprocessing
    {
        struct ZoneDescriptor;
    }

    namespace observers
    {
        class IObservationServices;
    }

    // ============================================================================
    //  SimulationAssembly — the compiled, runnable result
    // ============================================================================

    struct SimulationAssembly
    {

        // =========================================================================
        //  Distribution — one LBM evolution equation
        // =========================================================================

        struct Distribution
        {
            std::string name;
            LatticeTag lattice_tag;
            /// Storage representation this block was allocated for.
            RepresentationKind representation = RepresentationKind::Pdf;
            /// Per-block link closure table for this distribution's lattice.
            std::shared_ptr<const domain::LinkTable> link_table;

            // ── Capabilities ──────────────────────────────────────────────
            bool has_macro_fields;
            bool has_force_field;

            // ── Derived properties (not stored independently) ─────────────
            int q() const
            {
                return lattice_q(lattice_tag);
            }
            int d() const
            {
                return lattice_d(lattice_tag);
            }

            // ── Physical parameters ──────────────────────────────────────
            core::real_t tau = 0.8;
            core::real_t omega() const
            {
                return 1.0 / tau;
            }
            core::real_t rho_init = 1.0;
            std::string collision_type = "BGK"; // for pipeline default dynamics creation

            // ── PDF state: one owning StateStorage (buffer + typed view) ──
            // The storage is created through PdfStateStorage so the buffer
            // size and the lattice view cannot drift apart.
            std::unique_ptr<opencal::representation::pdf::PdfStateStorage> state;

            /// Recover typed PdfView with lattice-tag guard.
            template <typename L> opencal::representation::pdf::PdfView<L> &pdf_view()
            {
                ASSERT_ENSURE(lattice_tag == lattice_tag_of<L>, InvalidArgument, "lattice",
                              "Distribution '" + name + "': lattice mismatch");
                return state->view<L>();
            }

            const std::any &pdf_view_any() const
            {
                return state->view_any();
            }
            std::any &pdf_view_any()
            {
                return state->view_any();
            }

            const std::shared_ptr<domain::FieldStorage> &pdf_storage() const
            {
                return state->storage();
            }
            std::shared_ptr<domain::FieldStorage> &pdf_storage()
            {
                return state->storage();
            }

            /// Hot-path state-layer adapter over this distribution's PDF view.
            template <typename L> opencal::representation::pdf::PdfStateLayer<L> state_layer()
            {
                return opencal::representation::pdf::PdfStateLayer<L>(pdf_view<L>());
            }

            /// Read-only cold-path view over this distribution's stored state.
            template <typename L> opencal::representation::pdf::PdfStateView pdf_state()
            {
                auto &view = pdf_view<L>();
                return opencal::representation::pdf::PdfStateView(
                    domain::AnyFieldView(view), view.num_nodes(), view.num_components());
            }

            /// Representation-neutral macroscopic view over rho/u.
            std::optional<domain::MacroFieldView> macro_field() const
            {
                if (!macro_view)
                    return std::nullopt;
                return domain::MacroFieldView(domain::AnyFieldView(*macro_view), macro_view->nx(),
                                              macro_view->ny(), macro_view->nz());
            }

            // ── Moment state (only engaged when representation == Moment) ──
            // The concrete storage is dimension-typed, so the alternatives are
            // kept in a variant: callers that know the block's dimension get a
            // compile-time-checked lookup instead of an any_cast.
            using MomentStorage =
                std::variant<std::monostate, opencal::representation::moment::MomentStateStorage<2>,
                             opencal::representation::moment::MomentStateStorage<3>>;
            MomentStorage moment_storage;

            template <int D, class MacroT = core::real_t, class PiT = core::real_t>
            opencal::representation::moment::MomentStateStorage<D, MacroT, PiT> &moment_state()
            {
                static_assert(D == 2 || D == 3, "moment storage only supports 2D or 3D");
                return std::get<
                    opencal::representation::moment::MomentStateStorage<D, MacroT, PiT>>(
                    moment_storage);
            }

            // ── Macro fields (direct storage, not templated) ─────────────
            std::shared_ptr<domain::FieldStorage> macro_storage;
            std::optional<opencal::representation::pdf::MacroView> macro_view;

            // ── Force field (direct storage) ──────────────────────────────
            std::shared_ptr<domain::FieldStorage> force_storage;
            std::optional<domain::ForceView> force_view;

            // ── Scalar fields (keys are the field names — single source of truth)
            std::unordered_map<std::string, opencal::representation::pdf::ScalarView> scalar_views;
            /// Owning storage for scalar fields (kept alive for the lifetime of this distribution).
            std::vector<std::shared_ptr<domain::FieldStorage>> scalar_storages;

            // ── Update engine (collide-and-stream shell + collision operator) ──
            // Typed IPdfEngine: PDF sweeps and the GPU backend use update
            // methods directly; the assembly-level PdfScheme stays IStepScheme.
            std::shared_ptr<core::IPdfEngine> engine;

            // ── Extra data bus (per-node scalar/vector/macro for collision) ──
            dynamics::ChannelStorage channels;

#ifdef OPENCAL_ENABLE_CUDA
            /// Device force buffer bound at runtime (e.g. by the immersed-body
            /// IBM sweep after compile).  When set, the GPU collision launcher
            /// uses this buffer instead of the compile-time force storage.
            std::shared_ptr<backend::DeviceFieldStorage> device_force_storage;
            /// When true the GPU collision launcher must not clear the device
            /// force at the start of a step: a PreCollision sweep populated it.
            std::shared_ptr<bool> device_force_pre_populated;
#endif
        };

        // =========================================================================
        //  BlockState — one locally owned block
        // =========================================================================
        //
        //  尺寸、周期、标志场、索引表与分布函数都只在一个块内有意义：每块有
        //  自己的数组，共用一份 rank 级状态会让第二块直接覆盖第一块。所有按块
        //  分配的存储集中在这里，装配只负责持有块列表。

        struct BlockState
        {
            core::Index nx = 0, ny = 0, nz = 1;
            bool per_x = false, per_y = false, per_z = false;

            std::shared_ptr<domain::FlagField> flag_field;
            std::shared_ptr<domain::IndexLists> index_lists;
            /// 供同块内 PDF 标量分布读取的流体宏观场镜像：每步按 PDF 口径
            /// 写入（当前层原始速度 + 半步体力修正），由标量输运扫部同步。
            std::shared_ptr<domain::FieldStorage> scalar_fluid_macro_storage;
            std::shared_ptr<opencal::representation::pdf::MacroView> scalar_fluid_macro;

            std::vector<Distribution> distributions;

            // 冷路径通道槽位分配器：同一块内所有分布的通道共享一个槽位命名空间，
            // 避免不同耦合按各自的编译期常量抢占同一槽位。
            dynamics::ChannelRegistry channel_registry;

            /// 本块在全局分解中的位置与通信元数据。串行运行时保持默认值，
            /// domain() 会按本地尺寸与全局周期标志合成一个无 halo 的块。
            communication::MpiBlockInfo info;
            bool distributed = false;
            /// True when `info.block` carries an explicit block geometry even
            /// in a serial run (hierarchical refinement); domain() then returns
            /// info.block instead of synthesizing a level-0 block.
            bool has_block_info = false;

            /// 本块的材质编号，与本地节点索引一一对应。
            std::vector<int16_t> material_ids;

            /// 本块的局部固体掩码（含 halo 内存布局，1 = 壁面类节点或
            /// 全局域外包络），供 moment 的 cut-link 与边界校验按块读取。
            std::vector<std::uint8_t> solid;

            /// 全局材质表（块之间共享），材质编号是这张表的下标。
            const MaterialTable *material_table = nullptr;

            /// 全局物性表（块之间共享），按材质编号解析热路径物性。
            const dynamics::MaterialPropertyTable *material_properties = nullptr;

            /// 本块模型声明的分布名 → 分布指针。冷路径钩子按块取用，避免
            /// 只能看到第一块的分布。
            std::unordered_map<std::string, Distribution *> model_blocks;

            core::Index block_id() const
            {
                return has_block_info || distributed ? info.block_id() : 0;
            }

            /// 分类与索引计算需要的块拓扑。
            domain::BlockDomain domain() const
            {
                if (has_block_info || distributed)
                    return info.block;
                return domain::BlockDomain(0, nx, ny, nz, /*hx=*/0, /*hy=*/0, /*hz=*/0,
                                           /*off_x=*/0, /*off_y=*/0, /*off_z=*/0,
                                           /*level=*/0, per_x, per_y, per_z);
            }

            /// 节点是否属于给定材质区。材质编号已指向共享材质表下标，按名称
            /// 比对才能与 zone 对应。
            bool node_in_material_zone(core::Index node_index,
                                       const preprocessing::ZoneDescriptor &zone) const;

            // Mixture velocity — allocated lazily when >= 2 has_macro_fields
            // distributions
            std::shared_ptr<domain::FieldStorage> mixture_velocity_storage;
            std::optional<opencal::representation::pdf::MacroView> mixture_velocity;

            core::Index num_nodes() const
            {
                return nx * ny * nz;
            }

            BlockState() = default;
            BlockState(BlockState &&) = default;
            BlockState &operator=(BlockState &&) = default;
            BlockState(const BlockState &) = delete;
            BlockState &operator=(const BlockState &) = delete;

#ifdef OPENCAL_ENABLE_CUDA
            /// 本块标志场的设备副本：边界内核与外侧 gather 都按块读取。
            std::shared_ptr<uint8_t> d_flags_guard;
            /// 本块内点掩码的设备副本：两阶段流式按边端点是否均为内点分流。
            std::shared_ptr<uint8_t> d_inner_mask_guard;
#endif

            /// Count of distributions with has_macro_fields == true.
            int fluid_count() const
            {
                int n = 0;
                for (auto &d : distributions)
                    if (d.has_macro_fields)
                        ++n;
                return n;
            }

            Distribution *find(std::string_view name)
            {
                for (auto &d : distributions)
                    if (d.name == name)
                        return &d;
                return nullptr;
            }

            const Distribution *find(std::string_view name) const
            {
                for (auto &d : distributions)
                    if (d.name == name)
                        return &d;
                return nullptr;
            }

            // =========================================================================
            //  Factory methods (driven by the pipeline's StateFactory)
            // =========================================================================

            Distribution &add_fluid_distribution(const std::string &name, LatticeTag lattice,
                                                 bool has_force, bool has_macro)
            {
                core::Index num_nodes = nx * ny * nz;
                auto &d = distributions.emplace_back();
                d.name = name;
                d.lattice_tag = lattice;
                d.has_macro_fields = has_macro;
                d.has_force_field = has_force;

                d.state = std::make_unique<opencal::representation::pdf::PdfStateStorage>(
                    lattice, num_nodes, nx, ny, nz, per_x, per_y, per_z);

                if (has_macro)
                {
                    d.macro_storage = std::make_shared<domain::FieldStorage>(num_nodes, 4);
                    d.macro_view.emplace(*d.macro_storage, nx, ny, nz, per_x, per_y, per_z);
                }
                if (has_force)
                {
                    d.force_storage = std::make_shared<domain::FieldStorage>(num_nodes, 3);
                    d.force_view.emplace(*d.force_storage, nx, ny, nz, per_x, per_y, per_z);
                }
                return d;
            }

            Distribution &add_state(RepresentationKind kind, const std::string &name,
                                    LatticeTag lattice, bool has_force, bool has_macro)
            {
                if (kind == RepresentationKind::Moment)
                    return add_moment_distribution(name, lattice, has_force);
                ASSERT_ENSURE(kind == RepresentationKind::Pdf, InvalidArgument, "representation",
                              "add_state: unsupported representation");
                return add_fluid_distribution(name, lattice, has_force, has_macro);
            }

            /// Allocate moment storage for a block.  Moments carry density,
            /// velocity and the deviatoric second moment in one buffer, so no PDF
            /// or separate macro field is created here.
            Distribution &add_moment_distribution(const std::string &name, LatticeTag lattice,
                                                  bool has_force = false)
            {
                const core::Index num_nodes = nx * ny * nz;
                auto &d = distributions.emplace_back();
                d.name = name;
                d.lattice_tag = lattice;
                d.representation = RepresentationKind::Moment;
                d.has_macro_fields = true;
                d.has_force_field = has_force;

                switch (lattice_d(lattice))
                {
                case 2:
                    d.moment_storage
                        .emplace<opencal::representation::moment::MomentStateStorage<2>>(num_nodes);
                    break;
                case 3:
                    d.moment_storage
                        .emplace<opencal::representation::moment::MomentStateStorage<3>>(num_nodes);
                    break;
                default:
                    ASSERT_ENSURE(false, InvalidArgument, "lattice",
                                  "moment storage needs a 2D or 3D lattice");
                }
                if (has_force)
                {
                    d.force_storage = std::make_shared<domain::FieldStorage>(num_nodes, 3);
                    d.force_view.emplace(*d.force_storage, nx, ny, nz, per_x, per_y, per_z);
                }
                return d;
            }

            Distribution &add_scalar_distribution(const std::string &name, LatticeTag lattice,
                                                  const std::vector<std::string> &scalar_fields,
                                                  bool has_force, bool has_macro)
            {
                auto &d = add_fluid_distribution(name, lattice, has_force, has_macro);
                core::Index num_nodes = nx * ny * nz;
                for (auto &sf : scalar_fields)
                {
                    auto st = std::make_shared<domain::FieldStorage>(num_nodes, 1);
                    d.scalar_views.emplace(sf, opencal::representation::pdf::ScalarView(
                                                   *st, nx, ny, nz, per_x, per_y, per_z));
                    d.scalar_storages.push_back(std::move(st));
                }
                return d;
            }
        };

        // =========================================================================
        //  Blocks — one entry per locally owned block
        // =========================================================================

        std::vector<BlockState> blocks;

        /// 单块运行的唯一块入口。每 rank 多块时，已按块参数化的调用点通过
        /// blocks 迭代；仍走这条入口的调用点在这里硬失败，而不是只推进第一
        /// 块、把其余块静默留在初值上。
        BlockState &block()
        {
            ASSERT_ENSURE(!blocks.empty(), InvalidArgument, "Assembly.blocks",
                          "assembly has no local block");
            ASSERT_ENSURE(blocks.size() == 1, ConfigValidationFailed, "Assembly.blocks",
                          "this code path is not parameterized per block, but the "
                          "rank owns " +
                              std::to_string(blocks.size()) + " blocks");
            return blocks.front();
        }

        const BlockState &block() const
        {
            ASSERT_ENSURE(!blocks.empty(), InvalidArgument, "Assembly.blocks",
                          "assembly has no local block");
            ASSERT_ENSURE(blocks.size() == 1, ConfigValidationFailed, "Assembly.blocks",
                          "this code path is not parameterized per block, but the "
                          "rank owns " +
                              std::to_string(blocks.size()) + " blocks");
            return blocks.front();
        }

        // ── GPU device assemblies (one per GPU, each owns device-side fields) ──
        // Populated during compile() when BackendKind::Cuda is selected.
        // Each DeviceAssembly holds DeviceDistributions that mirror the host
        // Distribution vector above.
#ifdef OPENCAL_ENABLE_CUDA
        std::vector<backend::DeviceAssembly> device_assemblies;
#endif

        Distribution *find(std::string_view name)
        {
            return blocks.empty() ? nullptr : blocks.front().find(name);
        }

        const Distribution *find(std::string_view name) const
        {
            return blocks.empty() ? nullptr : blocks.front().find(name);
        }

        // =========================================================================
        //  Shared infrastructure
        // =========================================================================

        /// 后台写盘队列：观测器只提交已经拷出的数据，运行结束由
        /// Simulation::finalize() 统一 drain。为空表示没有队列（测试或未装配
        /// 的调用方），此时观察器同步写。声明在 driver 之前，保证析构时队列
        /// 比持有它的观察器活得久。
        std::shared_ptr<io::AsyncExportQueue> io_queue;

        /// 生产者面向的交付入口：观察器只通过它发布整文件产物，不直接接触
        /// 执行器（通道与失败策略由产物类别决定）。
        io::ExportSink export_sink() const
        {
            return io::ExportSink(io_queue.get());
        }

        /// Representation-agnostic run loop: observers, time and step driving.
        std::unique_ptr<pipeline::Driver> driver;

        /// The update scheme the driver executes.  Both representations set it;
        /// the driver never inspects which one it is.
        std::shared_ptr<core::IStepScheme> scheme;

        /// Representation capabilities consumed by observers.  Declared after
        /// `scheme` so it is destroyed first: moment services borrow the engine
        /// owned by the scheme.
        std::shared_ptr<observers::IObservationServices> observation_services;

        // Material system
        MaterialTable material_table;
        dynamics::MaterialPropertyTable material_properties;

        // ── MPI Parallel I/O Metadata ──
        bool use_mpi = false;
        /// Immutable global domain — single source of truth for VTI/PVTI extent
        /// computation and other MPI-aware consumers.  Filled from the configured
        /// grid before decomposition (both representations) and copied from
        /// CompileContext::global_domain during compile_mpi_local_data.
        GridSpec global_domain{};
        std::vector<communication::MpiBlockInfo> mpi_blocks;

        // ── Static two-level refinement ────────────────────────────────────
        /// Fine-level assembly for a static hierarchy (null for uniform runs).
        std::shared_ptr<SimulationAssembly> fine_level;
        /// Fine-level scheme kept alive while the driver holds its raw pointer.
        std::shared_ptr<core::IStepScheme> auxiliary_scheme;
        /// Refinement level represented by this assembly (0 = base, 1 = fine).
        int refinement_level = 0;
        /// True for the fine-level assembly of a hierarchy: it initializes and
        /// advances its own state but does not install observers or driver
        /// callbacks (the coarse level owns the run's observation surface).
        bool auxiliary = false;
        /// Relaxation-rate override for a refined level: same physical
        /// viscosity at half the spacing gives tau_f = 0.5 + 2*(tau_c - 0.5).
        std::optional<core::real_t> omega_override;
        /// Relaxation time the builder resolved for this level (0 = not
        /// recorded; PDF falls back to the distribution's configured tau).
        double resolved_tau = 0.0;
        /// Refinement ratio of the static hierarchy (1 for uniform runs).
        int refinement_ratio = 1;
        /// Root forest of the configured hierarchy (null for uniform cases).
        std::shared_ptr<domain::BlockForest> hierarchy_forest;
    };

} // namespace opencal
