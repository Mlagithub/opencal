#pragma once
// ============================================================================
//  simulation_assembly.hpp — SimulationAssembly (all distributions equal)
// ============================================================================
//
//  Replacement for the old SimulationAssembly<Lattice>.  All distributions are
//  equal peers; there is no "primary" vs "additional" asymmetry.
//
//  Distribution stores:
//    - pdf_view_any (std::any) — the ONLY type-erased field (PdfView<L>)
//    - macro_view, force_view, scalar_views — direct storage (not templated)
//    - dynamics (shared_ptr<IDynamics>)

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_assembly.hpp>
#else
namespace opencal::backend {
    struct DeviceAssembly;
}
#endif
#include <OpenCAL/pipeline/grid_spec.hpp>
#include <OpenCAL/pipeline/scheduler.hpp>
#include <OpenCAL/pipeline/convergence_monitor.hpp>
#include <OpenCAL/pipeline/statistics_convergence_monitor.hpp>
#include <OpenCAL/pipeline/simulation_timer.hpp>
#include <OpenCAL/pipeline/material_spec.hpp>
#include <OpenCAL/dynamics/channel.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config_utils.hpp>

#include <any>
#include <memory>
#include <optional>
#include <OpenCAL/communication/mpi_block_info.hpp>
#include <configweave/config.h>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace opencal
{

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

            // ── Capabilities ──────────────────────────────────────────────
            bool has_macro_fields;
            bool has_force_field;

            // ── Derived properties (not stored independently) ─────────────
            int q() const { return lattice_q(lattice_tag); }
            int d() const { return lattice_d(lattice_tag); }

            // ── Physical parameters ──────────────────────────────────────
            core::real_t tau = 0.8;
            core::real_t omega() const { return 1.0 / tau; }
            core::real_t rho_init = 1.0;
            std::string collision_type = "BGK";  // for pipeline default dynamics creation

            // ── Precision policy (per field) ─────────────────────────────
            // Element type used by the storage views; the default keeps
            // fields in compute precision.
            core::StorageKind pdf_storage_kind = core::StorageKind::F64;
            core::StorageKind macro_storage_kind = core::StorageKind::F64;

            // ── PDF: the ONLY type-erased field ───────────────────────────
            std::shared_ptr<domain::FieldStorage> pdf_storage;
            std::any pdf_view_any; // PdfView<L>

            /// Recover typed PdfView with lattice-tag guard.
            template <typename L>
            domain::PdfView<L> &pdf_view()
            {
                ASSERT_ENSURE(lattice_tag == lattice_tag_of<L>,
                              InvalidArgument, "lattice",
                              "Distribution '" + name + "': lattice mismatch");
                return std::any_cast<domain::PdfView<L> &>(pdf_view_any);
            }

            // ── Macro fields (direct storage, not templated) ─────────────
            std::shared_ptr<domain::FieldStorage> macro_storage;
            std::optional<domain::MacroView> macro_view;

            // ── Force field (direct storage) ──────────────────────────────
            std::shared_ptr<domain::FieldStorage> force_storage;
            std::optional<domain::ForceView> force_view;

            // ── Scalar fields (keys are the field names — single source of truth)
            std::unordered_map<std::string, domain::ScalarView> scalar_views;
            /// Owning storage for scalar fields (kept alive for the lifetime of this distribution).
            std::vector<std::shared_ptr<domain::FieldStorage>> scalar_storages;

            // ── Collision ─────────────────────────────────────────────────
            std::shared_ptr<core::IDynamics> dynamics;

            // ── Extra data bus (per-node scalar/vector/macro for collision) ──
            dynamics::ChannelStorage channels;
        };

        // =========================================================================
        //  Factory methods (called by physics models in init_fields)
        // =========================================================================

        Distribution& add_fluid_distribution(
            const std::string& name, LatticeTag lattice,
            bool has_force, bool has_macro)
        {
            core::Index num_nodes = nx * ny * nz;
            auto& d = distributions.emplace_back();
            d.name = name;
            d.lattice_tag = lattice;
            d.has_macro_fields = has_macro;
            d.has_force_field = has_force;

            d.pdf_storage = std::make_shared<domain::FieldStorage>(num_nodes, 2 * d.q());
            d.pdf_view_any = core::LatticeFactory::create_pdf_view(
                lattice, *d.pdf_storage, nx, ny, nz, per_x, per_y, per_z);

            if (has_macro) {
                d.macro_storage = std::make_shared<domain::FieldStorage>(num_nodes, 4);
                d.macro_view.emplace(*d.macro_storage, nx, ny, nz, per_x, per_y, per_z);
            }
            if (has_force) {
                d.force_storage = std::make_shared<domain::FieldStorage>(num_nodes, 3);
                d.force_view.emplace(*d.force_storage, nx, ny, nz, per_x, per_y, per_z);
            }
            return d;
        }

        Distribution& add_scalar_distribution(
            const std::string& name, LatticeTag lattice,
            const std::vector<std::string>& scalar_fields,
            bool has_force, bool has_macro)
        {
            auto& d = add_fluid_distribution(name, lattice, has_force, has_macro);
            core::Index num_nodes = nx * ny * nz;
            for (auto& sf : scalar_fields) {
                auto st = std::make_shared<domain::FieldStorage>(num_nodes, 1);
                d.scalar_views.emplace(sf, domain::ScalarView(*st, nx, ny, nz, per_x, per_y, per_z));
                d.scalar_storages.push_back(std::move(st));
            }
            return d;
        }

        // =========================================================================
        //  Distributions — all equal peers
        // =========================================================================

        std::vector<Distribution> distributions;

        // ── GPU device assemblies (one per GPU, each owns device-side fields) ──
        // Populated during compile() when Backend::Cuda is selected.
        // Each DeviceAssembly holds DeviceDistributions that mirror the host
        // Distribution vector above.
#ifdef OPENCAL_ENABLE_CUDA
        std::vector<backend::DeviceAssembly> device_assemblies;

        /// Device-side flag field (owned shared_ptr — keeps memory alive across
        /// the simulation lifetime).  Used by GPU boundary kernels.
        std::shared_ptr<uint8_t> d_flags_guard;
#endif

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
        //  Grid context (set by pipeline before init_fields)
        // =========================================================================

        core::Index nx = 0, ny = 0, nz = 1;
        bool per_x = false, per_y = false, per_z = false;

        // =========================================================================
        //  Shared infrastructure
        // =========================================================================

        std::shared_ptr<domain::FlagField> flag_field;
        std::shared_ptr<domain::IndexLists> index_lists;
        std::unique_ptr<pipeline::Scheduler> scheduler;

        // Mixture velocity — allocated lazily when >= 2 has_macro_fields distributions
        std::shared_ptr<domain::FieldStorage> mixture_velocity_storage;
        std::optional<domain::MacroView> mixture_velocity;

        // Material system
        std::vector<int16_t> material_ids;
        MaterialTable material_table;

        // Timer, convergence
        pipeline::SimulationTimer timer;
        std::shared_ptr<pipeline::ConvergenceMonitor> conv_monitor_;
        std::shared_ptr<pipeline::StatisticsConvergenceMonitor> stats_conv_monitor_;

        // ── Convenience queries ───────────────────────────────────────────

        bool has_converged() const
        {
            return (conv_monitor_ && conv_monitor_->has_converged()) ||
                   (stats_conv_monitor_ && stats_conv_monitor_->has_converged());
        }

        bool has_diverged() const
        {
            return conv_monitor_ && conv_monitor_->has_diverged();
        }

        core::real_t residual() const
        {
            return conv_monitor_ ? conv_monitor_->residual() : core::real_t(-1.0);
        }

        core::real_t stats_relative_std() const
        {
            return stats_conv_monitor_
                       ? stats_conv_monitor_->relative_std()
                       : core::real_t(-1.0);
        }

        // ── MPI Parallel I/O Metadata ──
        bool use_mpi = false;
        /// Immutable global domain — single source of truth for VTI/PVTI extent
        /// computation and other MPI-aware consumers.  Populated from
        /// CompileContext::global_domain during compile_mpi_local_data.
        GridSpec global_domain{};
        std::vector<communication::MpiBlockInfo> mpi_blocks;

        /// Count of distributions with has_macro_fields == true.
        int fluid_count() const
        {
            int n = 0;
            for (auto &d : distributions)
                if (d.has_macro_fields)
                    ++n;
            return n;
        }
    };

} // namespace opencal
