#pragma once
// ============================================================================
//  compile_context.hpp — cold-path state shared by compile phases
// ============================================================================

#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/grid_classifier.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/pipeline/local_domain.hpp>
#include <OpenCAL/pipeline/material_spec.hpp>
#include <OpenCAL/pipeline/state_factory.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <configweave/config.h>

#include <optional>
#include <vector>

#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/cuda_device_buffer.hpp>
#include <OpenCAL/backend/gpu_collision.cuh>
#include <OpenCAL/backend/gpu_sweep_boundary.hpp>
#include <OpenCAL/communication/gpu_halo_codec.hpp>
#endif

namespace opencal
{

struct SimulationAssembly;
class IPhysicsModel;
class ISweepHost;

#ifdef OPENCAL_ENABLE_CUDA
namespace
{
struct GpuBoundaryDispatch {
    LatticeTag lattice_tag = LatticeTag::D2Q9;
    core::real_t *d_pdf = nullptr;
    core::real_t *d_macro = nullptr;
    const uint8_t *d_flags_ptr = nullptr;
    core::Index N_total = 0;
};
} // namespace
#endif

struct CompileContext {
    // Thin common configuration (typed values + the raw YAML root view)
    const Config &spec;
    IPhysicsModel &model;
    cfg::View root;
    /// Case output directory (cold path: observer file naming).
    std::string output_dir;

    // Preprocessing result (optional — FlagField has no default ctor)
    std::optional<preprocessing::PreprocessingResult> prep;

    // Grid (may be modified by MPI decomposition)
    core::Index Nx = 0, Ny = 0, Nz = 0, num_nodes = 0;

    // MPI state
    bool use_mpi = false;
    /// Immutable global domain description — constructed once during
    /// compile_mpi_decomposition, consumed by compile_classify_and_build
    /// (classify_points) and BlockForest::set_global_grid.
    GridSpec global_domain{};
    communication::MpiBlockInfo my_block_info;
    pipeline::LocalDomain local_domain;
    std::vector<communication::MpiBlockInfo> all_mpi_blocks;
    // Physical FlagField (built from global FlagField + MPI decomposition).
    // Consumed by compile_classify_and_build().
    domain::FlagField physical_flag_field{0};

    // GridClassifier outputs (consumed by later compilation phases)
    std::vector<core::Index> ghost_sync_map;
    std::vector<PointClass> point_classes;

    std::vector<core::Index> mpi_physical_boundaries;

    // Material data owned by the compile transaction, moved into the assembly
    // when compilation finishes.
    std::vector<int16_t> material_ids;
    MaterialTable material_table;

    // The assembly being built (reference to compile() local — avoids
    // dangling pointer when MpiHaloExchange stores &sim)
    SimulationAssembly &sim;

    // Blocks allocated from the model definition; retained for cold-path
    // scheme configuration.
    pipeline::BlockMap model_blocks;

    // Sweep assembly surface of the scheme, set once the scheme exists.
    // Compile phases register phase sweeps through it instead of downcasting.
    ISweepHost* sweep_host = nullptr;

#ifdef OPENCAL_ENABLE_CUDA
    // GPU state shared between compile_gpu_setup() and compile_boundaries()
    std::vector<std::shared_ptr<backend::GpuBoundarySweep>> gpu_boundary_sweeps;
    std::vector<GpuBoundaryDispatch> gpu_boundary_dispatches;
    std::vector<std::shared_ptr<backend::GpuCollisionSweep>> gpu_collision_sweeps;
    // 设备侧 halo 交换的绑定，索引与分布无关，靠分布地址匹配；只在
    // MPI + GPU 下被 compile_mpi_halo 消费。
    std::vector<communication::GpuHaloBinding> gpu_halo_bindings;
#endif
};

} // namespace opencal
