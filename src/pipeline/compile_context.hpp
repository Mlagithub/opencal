#pragma once
// ============================================================================
//  compile_context.hpp — cold-path state shared by compile phases
// ============================================================================

#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block_forest.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/grid_classifier.hpp>
#include <OpenCAL/pipeline/local_domain.hpp>
#include <OpenCAL/pipeline/material_spec.hpp>
#include <OpenCAL/pipeline/state_factory.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/representation/pdf/streaming.hpp>

#include <configweave/config.h>

#include <optional>
#include <vector>

#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/cuda_device_buffer.hpp>
#include <OpenCAL/backend/gpu_collision.cuh>
#include <OpenCAL/backend/gpu_pdf_mirror.hpp>
#include <OpenCAL/backend/gpu_sweep_boundary.hpp>
#include <OpenCAL/pipeline/pdf/gpu_halo_codec.hpp>
#endif

namespace opencal
{

    struct SimulationAssembly;
    class IPhysicsModel;
    class ISweepHost;

#ifdef OPENCAL_ENABLE_CUDA
    namespace
    {
        struct GpuBoundaryDispatch
        {
            LatticeTag lattice_tag = LatticeTag::D2Q9;
            core::real_t *d_pdf = nullptr;
            std::shared_ptr<backend::GpuPdfMirror> pdf_mirror;
            core::real_t *d_macro = nullptr;
            const uint8_t *d_flags_ptr = nullptr;
            core::Index N_total = 0;
            /// 拥有这份设备分布的本地块序号：边界索引是块内索引，不能跨块套用。
            std::size_t block = 0;
        };
    } // namespace
#endif

    struct CompileContext
    {
        // Thin common configuration (typed values + the raw YAML root view)
        const Config &spec;
        IPhysicsModel &model;
        cfg::View root;
        /// Case output directory (cold path: observer file naming).
        std::string output_dir;

        // Preprocessing result (optional — FlagField has no default ctor)
        std::optional<preprocessing::PreprocessingResult> prep;

        // 全局网格（分解前）。分解后各块的本地尺寸存在 BlockState 上，这里只
        // 保留全局 scope，供分类器与观测的全局索引使用。
        core::Index global_Nx = 0, global_Ny = 0, global_Nz = 0;

        // MPI state
        bool use_mpi = false;
        /// Immutable global domain description — filled from the configured grid
        /// before decomposition, consumed by compile_classify_and_build
        /// (classify_points), BlockForest::set_global_grid and observers of both
        /// representations.
        GridSpec global_domain{};
        pipeline::LocalDomain local_domain;
        std::vector<communication::MpiBlockInfo> all_mpi_blocks;

        /// Static two-level refinement state (null/false for uniform runs).
        bool refinement_enabled = false;
        /// True when local_domain.blocks carries explicit block geometries even
        /// without MPI (serial hierarchical refinement).
        bool use_explicit_blocks = false;
        std::shared_ptr<domain::BlockForest> hierarchy_forest;
        GridSpec fine_global_domain{};
        std::vector<communication::MpiBlockInfo> fine_mpi_blocks;
        std::vector<communication::MpiBlockInfo> fine_local_blocks;
        /// Relaxation rate of the refined level.
        core::real_t fine_omega = 0;
        /// Refinement ratio of the static hierarchy (1 for uniform runs).
        int refinement_ratio = 1;

        // Material data owned by the compile transaction, moved into the assembly
        // when compilation finishes.  Per-block nodes resolve their zone through
        // zone_material_ids, so no global per-node material array is kept.
        std::vector<int16_t> zone_material_ids;
        MaterialTable material_table;

        // The assembly being built (reference to compile() local — avoids
        // dangling pointer when MpiHaloExchange stores &sim)
        SimulationAssembly &sim;

        // Sweep assembly surface of the scheme, set once the scheme exists.
        // Compile phases register phase sweeps through it instead of downcasting.
        ISweepHost *sweep_host = nullptr;

        /// 当前编译中的块序号。逐块阶段开始前由 select_block() 切换，阶段内
        /// 一律通过 block() 取这一块，避免误用上一块的尺寸。
        std::size_t block_index = 0;

        SimulationAssembly::BlockState &block()
        {
            return sim.blocks[block_index];
        }
        const SimulationAssembly::BlockState &block() const
        {
            return sim.blocks[block_index];
        }

        /// 把编译游标切到第 i 块。
        void select_block(std::size_t i)
        {
            block_index = i;
        }

        /// 逐块的 PDF 两阶段流式节点划分，与 sim.blocks 同序。
        std::vector<std::shared_ptr<representation::pdf::PdfStreamPartition>> pdf_stream_partitions;

#ifdef OPENCAL_ENABLE_CUDA
        // GPU state shared between compile_gpu_setup() and compile_boundaries()
        std::vector<std::shared_ptr<backend::GpuBoundarySweep>> gpu_boundary_sweeps;
        std::vector<GpuBoundaryDispatch> gpu_boundary_dispatches;
        std::vector<std::shared_ptr<backend::GpuCollisionSweep>> gpu_collision_sweeps;
        // 设备侧 halo 交换的绑定，索引与分布无关，靠分布地址匹配；只在
        // MPI + GPU 下被 compile_mpi_halo 消费。
        std::vector<pipeline::pdf::GpuHaloBinding> gpu_halo_bindings;
#endif
    };

} // namespace opencal
