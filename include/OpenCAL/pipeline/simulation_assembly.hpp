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
#include <OpenCAL/interfaces/IPdfEngine.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/representation/pdf/state.hpp>
#include <OpenCAL/representation/moment/state.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_assembly.hpp>
#else
namespace opencal::backend {
    struct DeviceAssembly;
}
#endif
#include <OpenCAL/pipeline/grid_spec.hpp>
#include <OpenCAL/pipeline/driver.hpp>
#include <OpenCAL/pipeline/convergence_monitor.hpp>
#include <OpenCAL/pipeline/statistics_convergence_monitor.hpp>
#include <OpenCAL/pipeline/simulation_timer.hpp>
#include <OpenCAL/pipeline/material_spec.hpp>
#include <OpenCAL/dynamics/channel.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config_utils.hpp>

#include <any>
#include <functional>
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
            /// Storage representation this block was allocated for.
            core::RepresentationKind representation = core::RepresentationKind::Pdf;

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



            // ── PDF state: one owning StateStorage (buffer + typed view) ──
            // The storage is created through PdfStateStorage so the buffer
            // size and the lattice view cannot drift apart.
            std::unique_ptr<opencal::representation::pdf::PdfStateStorage> state;

            /// Recover typed PdfView with lattice-tag guard.
            template <typename L>
            opencal::representation::pdf::PdfView<L> &pdf_view()
            {
                ASSERT_ENSURE(lattice_tag == lattice_tag_of<L>,
                              InvalidArgument, "lattice",
                              "Distribution '" + name + "': lattice mismatch");
                return state->view<L>();
            }

            const std::any &pdf_view_any() const { return state->view_any(); }
            std::any &pdf_view_any() { return state->view_any(); }

            const std::shared_ptr<domain::FieldStorage> &pdf_storage() const
            {
                return state->storage();
            }
            std::shared_ptr<domain::FieldStorage> &pdf_storage()
            {
                return state->storage();
            }

            /// Read-only cold-path view over this distribution's stored state.
            template <typename L>
            opencal::representation::pdf::PdfStateView pdf_state()
            {
                auto& view = pdf_view<L>();
                return opencal::representation::pdf::PdfStateView(
                    domain::AnyFieldView(view),
                    view.num_nodes(), view.num_components());
            }

            /// Representation-neutral macroscopic view over rho/u.
            std::optional<domain::MacroFieldView> macro_field() const
            {
                if (!macro_view)
                    return std::nullopt;
                return domain::MacroFieldView(domain::AnyFieldView(*macro_view),
                                              macro_view->nx(),
                                              macro_view->ny(),
                                              macro_view->nz());
            }

            // ── Moment state (only set when representation == Moment) ────
            // The concrete storage is dimension- and precision-typed, so it is
            // type-erased here and recovered by a caller that knows the block's
            // lattice dimension.
            std::any moment_state_any;

            template <int D, class MacroT = core::real_t,
                      class PiT = core::real_t>
            opencal::representation::moment::MomentStateStorage<D, MacroT, PiT> &moment_state()
            {
                return std::any_cast<
                    opencal::representation::moment::MomentStateStorage<D, MacroT, PiT> &>(
                    moment_state_any);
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
        };

        // =========================================================================
        //  Factory methods (driven by the pipeline's StateFactory)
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

            d.state = std::make_unique<opencal::representation::pdf::PdfStateStorage>(
                lattice, num_nodes, nx, ny, nz, per_x, per_y, per_z);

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

        Distribution& add_state(
            core::RepresentationKind kind,
            const std::string& name, LatticeTag lattice,
            bool has_force, bool has_macro)
        {
            if (kind == core::RepresentationKind::Moment)
                return add_moment_distribution(name, lattice);
            ASSERT_ENSURE(kind == core::RepresentationKind::Pdf,
                          InvalidArgument, "representation",
                          "add_state: unsupported representation");
            return add_fluid_distribution(name, lattice, has_force, has_macro);
        }

        /// Allocate moment storage for a block.  Moments carry density,
        /// velocity and the deviatoric second moment in one buffer, so no PDF
        /// or separate macro field is created here.
        Distribution& add_moment_distribution(const std::string& name,
                                              LatticeTag lattice)
        {
            const core::Index num_nodes = nx * ny * nz;
            auto& d = distributions.emplace_back();
            d.name = name;
            d.lattice_tag = lattice;
            d.representation = core::RepresentationKind::Moment;
            d.has_macro_fields = true;
            d.has_force_field = false;

            switch (lattice_d(lattice))
            {
            case 2:
                d.moment_state_any =
                    opencal::representation::moment::MomentStateStorage<2>(
                        num_nodes);
                break;
            case 3:
                d.moment_state_any =
                    opencal::representation::moment::MomentStateStorage<3>(
                        num_nodes);
                break;
            default:
                ASSERT_ENSURE(false, InvalidArgument, "lattice",
                              "moment storage needs a 2D or 3D lattice");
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
                d.scalar_views.emplace(sf, opencal::representation::pdf::ScalarView(*st, nx, ny, nz, per_x, per_y, per_z));
                d.scalar_storages.push_back(std::move(st));
            }
            return d;
        }

        // =========================================================================
        //  Capabilities — declared by the builder, validated by compile()
        // =========================================================================

        struct AssemblyCapabilities
        {
            core::RepresentationKind representation = core::RepresentationKind::Pdf;
            bool mpi = false;
            bool gpu = false;
        };

        AssemblyCapabilities capabilities;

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

        /// Representation-neutral access to the first block's macroscopic
        /// state.  `fn` is invoked with a view that is only valid for the
        /// duration of the call: a moment block builds it around the current
        /// layer, so it must not outlive the callback.
        template <class Fn>
        bool visit_macro_field(Fn &&fn)
        {
            if (distributions.empty())
                return false;

            auto &d = distributions.front();
            if (d.representation == core::RepresentationKind::Moment)
            {
                switch (d.d())
                {
                case 2:
                {
                    auto &st = d.moment_state<2>();
                    representation::moment::MomentView<2> view(
                        st.storage().current(),
                        st.storage().macro_params(),
                        st.storage().pi_params());
                    domain::MacroFieldView macro(
                        domain::AnyFieldView(view), nx, ny, nz);
                    fn(macro);
                    return true;
                }
                case 3:
                {
                    auto &st = d.moment_state<3>();
                    representation::moment::MomentView<3> view(
                        st.storage().current(),
                        st.storage().macro_params(),
                        st.storage().pi_params());
                    domain::MacroFieldView macro(
                        domain::AnyFieldView(view), nx, ny, nz);
                    fn(macro);
                    return true;
                }
                default:
                    return false;
                }
            }

            auto macro = d.macro_field();
            if (!macro)
                return false;
            fn(*macro);
            return true;
        }

        // =========================================================================
        //  Grid context (set by pipeline before allocating distributions)
        // =========================================================================

        core::Index nx = 0, ny = 0, nz = 1;
        bool per_x = false, per_y = false, per_z = false;

        // =========================================================================
        //  Shared infrastructure
        // =========================================================================

        std::shared_ptr<domain::FlagField> flag_field;
        std::shared_ptr<domain::IndexLists> index_lists;

        /// Representation-agnostic run loop: observers, time and step driving.
        std::unique_ptr<pipeline::Driver> driver;

        /// The update scheme the driver executes.  Both representations set it;
        /// the driver never inspects which one it is.
        std::shared_ptr<core::IStepScheme> scheme;

        // Mixture velocity — allocated lazily when >= 2 has_macro_fields distributions
        std::shared_ptr<domain::FieldStorage> mixture_velocity_storage;
        std::optional<opencal::representation::pdf::MacroView> mixture_velocity;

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

        /// Strategy that decides whether the assembly has diverged.  A
        /// representation without a convergence monitor installs a policy
        /// (for example a finite-state probe) so the run loop has one contract.
        struct IDivergencePolicy
        {
            virtual ~IDivergencePolicy() = default;
            virtual bool diverged() const = 0;
        };

        /// Convenience policy for builders that only have a predicate.
        struct CallbackDivergencePolicy final : IDivergencePolicy
        {
            explicit CallbackDivergencePolicy(std::function<bool()> probe)
                : probe_(std::move(probe)) {}
            bool diverged() const override { return probe_ && probe_(); }
        private:
            std::function<bool()> probe_;
        };

        std::shared_ptr<IDivergencePolicy> divergence_policy;

        bool diverged() const
        {
            return has_diverged() ||
                   (divergence_policy && divergence_policy->diverged());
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
