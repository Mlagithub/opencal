#pragma once
// ============================================================================
//  config.hpp — the thin common configuration shared by every stage
// ============================================================================
//
//  Design: "thin common + self-processing".
//
//  Only the values that every stage needs in a typed form live here.  The
//  raw `cfg::View root` is carried verbatim so models, initial conditions,
//  observers and boundaries can read their own extension parameters directly
//  from YAML.  There is intentionally no per-component `xxxSpec` mirror of the
//  configuration tree.

#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/unit_system.hpp>
#include <OpenCAL/core/math/vector.hpp>

#include <configweave/config.h>

#include <cstdint>
#include <string>
#include <variant>

namespace opencal
{
    struct GridSpec
    {
        core::Index Nx = 0, Ny = 0, Nz = 1;
        core::Vector<core::real_t, 3> domain_min{0, 0, 0};
        core::Vector<core::real_t, 3> dx{1, 1, 1};
        bool per_x = false, per_y = false, per_z = false;

        /// Number of physical nodes.
        core::Index num_nodes() const { return Nx * Ny * Nz; }

        // ── Extended (allocated) dimensions — include physical ghost layers ──
        // Currently return physical dimensions; will add +2 per periodic
        // direction when ghost layers are enabled.

        core::Index alloc_Nx() const { return Nx; }
        core::Index alloc_Ny() const { return Ny; }
        core::Index alloc_Nz() const { return Nz; }
        core::Index alloc_num_nodes() const { return num_nodes(); }

        /// Ghost-layer offset: physical coord → memory coord translation.
        int ghost_offset_x() const { return 0; }
        int ghost_offset_y() const { return 0; }
        int ghost_offset_z() const { return 0; }

        /// True when mem_idx belongs to a physical ghost layer.
        bool is_ghost(core::Index /*mem_idx*/) const { return false; }
    };

    // ============================================================================
    //  Convergence config types (variant — no string-typed union)
    // ============================================================================

    struct AbsoluteConvergence
    {
        core::real_t tolerance = 1e-6;
    };

    struct TrendConvergence
    {
        core::real_t factor = 0.1;
        core::Index warmup = 200;
    };

    struct StatisticsConvergence
    {
        core::Index window_size = 20;
        core::real_t tolerance = 1e-5;
    };

    struct ConvergenceSpec
    {
        core::Index interval = 100;
        std::variant<
            std::monostate,
            AbsoluteConvergence,
            TrendConvergence,
            StatisticsConvergence>
            config;
    };

    /// Periodic restart snapshots of the run state.
    ///
    /// A snapshot is complete only when it carries every evolving buffer; the
    /// scalar accumulators inside observers are not part of it, so a resumed
    /// run starts its own output series at the restart step.
    struct CheckpointSpec
    {
        bool enabled = false;
        /// Restore the newest snapshot in `directory` before the first step.
        bool restart = false;
        core::Index interval = 1000;
        /// Snapshots kept on disk; 0 keeps every snapshot.  Older published
        /// snapshots are removed on the main thread as new ones arrive.
        int keep = 3;
        /// Relative paths resolve under the run's output directory.
        std::string directory = "checkpoints";
    };

    struct Config
    {
        std::string name;
        BackendKind backend = BackendKind::CpuSerial;
        /// OpenMP thread count for CpuOmp.  0 = OpenMP default
        /// (OMP_NUM_THREADS or every available core).  Ignored elsewhere.
        int threads = 0;
        /// 后台写盘线程数：0 表示所有输出在观察器内同步写，1 表示单个后台
        /// 线程按提交顺序写，N>1 时追加型输出仍走那个保序线程。
        int io_threads = 1;
        RepresentationKind representation = RepresentationKind::Pdf;
        GridSpec grid;
        /// Physical ⇄ lattice scaling, resolved once from Physics.* and the
        /// grid.  Both representations read the same numbers from here.
        core::UnitSystem units;
        ConvergenceSpec convergence;
        CheckpointSpec checkpoint;
        /// Full YAML tree.  Extension points (physics models, initial
        /// conditions, observers, boundaries) read their own parameters from
        /// it instead of a mirrored struct.
        cfg::View root{nullptr};
        int64_t max_steps = 10000;
        /// MPI: perform a global Allreduce(BOR) on the stability error mask
        /// every N steps.  1 = every step (safest), higher values reduce
        /// the synchronisation overhead at the cost of delayed cross-rank
        /// divergence detection.
        int64_t stability_check_interval = 1;

        static Config setup(cfg::View root, const std::string &name);
    };

} // namespace opencal
