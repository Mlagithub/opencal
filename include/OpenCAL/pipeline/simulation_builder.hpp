#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/pipeline/scheduler.hpp>
#include <OpenCAL/pipeline/sweeps.hpp>
#include <OpenCAL/backend/cpu_serial.hpp>
#include <memory>

#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>
#include <OpenCAL/boundaries/wall/bounce_back.hpp>
#include <OpenCAL/boundaries/wall/moving_wall.hpp>
#include <OpenCAL/boundaries/inlet_outlet/velocity_inlet/nee.hpp>
#include <OpenCAL/boundaries/inlet_outlet/outflow/convective_outflow.hpp>
#include <OpenCAL/boundaries/inlet_outlet/outflow/zero_gradient.hpp>

namespace opencal::lbm::pipeline {

template <typename Lattice>
struct SimulationAssembly {
    std::shared_ptr<domain::PdfField<Lattice>> pdfs;
    std::shared_ptr<domain::MacroField> macro;
    std::shared_ptr<domain::FlagField> flag_field;
    std::shared_ptr<domain::IndexLists> index_lists;
    std::shared_ptr<domain::ForceField> force_field;
    std::unique_ptr<Scheduler> scheduler;
};

template <typename Lattice, typename Backend = backend::CpuSerial>
class SimulationBuilder {
public:
    explicit SimulationBuilder(core::Index num_nodes)
        : num_nodes_(num_nodes)
    {
        pdfs_ = std::make_shared<domain::PdfField<Lattice>>(num_nodes);
        macro_ = std::make_shared<domain::MacroField>(num_nodes);
        index_lists_ = std::make_shared<domain::IndexLists>();
        scheduler_ = std::make_unique<Scheduler>();
    }

    SimulationBuilder& with_omega(core::real_t omega) { omega_ = omega; return *this; }

    SimulationBuilder& with_grid(core::Index Nx, core::Index Ny, core::Index Nz = 1) {
        Nx_ = Nx; Ny_ = Ny; Nz_ = Nz; return *this;
    }

    SimulationBuilder& with_flag_field(std::shared_ptr<domain::FlagField> ff) {
        flag_field_ = std::move(ff); return *this;
    }

    SimulationBuilder& with_index_lists(std::shared_ptr<domain::IndexLists> il) {
        index_lists_ = std::move(il); return *this;
    }

    SimulationBuilder& with_force_field(bool needed = true) {
        need_force_field_ = needed; return *this;
    }

    SimulationBuilder& with_dynamics(std::shared_ptr<core::IDynamics> dyn) {
        dynamics_ = std::move(dyn); return *this;
    }

    template <typename SgsDecoratorType>
    SimulationBuilder& with_sgs_decorator(std::shared_ptr<SgsDecoratorType> decorated) {
        dynamics_ = std::move(decorated); return *this;
    }

    template <typename BoundaryT>
    SimulationBuilder& with_boundary(core::NodeFlag flag,
                                     std::shared_ptr<core::IBoundaryProcessor> bc) {
        boundary_processors_.push_back({flag, std::move(bc)}); return *this;
    }

    SimulationBuilder& with_boundary_processor(
        std::shared_ptr<core::IBoundaryProcessor> bc) {
        extra_boundaries_.push_back(std::move(bc)); return *this;
    }

    SimulationBuilder& with_observer(std::shared_ptr<core::IObserver> obs) {
        observers_.push_back(std::move(obs)); return *this;
    }

    SimulationBuilder& with_periodic_observer(
        std::shared_ptr<core::IObserver> obs, core::Index interval) {
        periodic_observers_.push_back({std::move(obs), interval}); return *this;
    }

    SimulationBuilder& with_zones(
        const std::vector<preprocessing::ZoneDescriptor>& zones) {
        for (const auto& zd : zones) {
            auto bc = make_boundary(zd);
            if (bc) {
                with_boundary(zd.flag_type, std::move(bc));
            }
        }
        return *this;
    }

    SimulationBuilder& with_preprocessing_result(
        const preprocessing::PreprocessingResult& result) {
        flag_field_ = std::make_shared<domain::FlagField>(result.flag_field);
        index_lists_ = std::make_shared<domain::IndexLists>(result.index_lists);
        return with_zones(result.zones);
    }

    SimulationAssembly<Lattice> build() {
        if (need_force_field_) {
            force_field_ = std::make_shared<domain::ForceField>();
            force_field_->allocate(num_nodes_);
            scheduler_->set_force_field(force_field_.get());
        }

        if (Nx_ > 0 && Ny_ > 0) {
            index_lists_->template build_inner_outer_lattice<Lattice>(Nx_, Ny_, Nz_);
        }

        if (dynamics_) {
            auto inner_span = index_lists_->inner_nodes();
            if (!inner_span.empty()) {
                auto inner_sweep = std::make_shared<BackendDynamicsSweep<Backend>>(
                    *dynamics_, inner_span);
                scheduler_->add_inner_collision(inner_sweep);
            }

            auto outer_span = index_lists_->outer_nodes();
            if (!outer_span.empty()) {
                auto outer_sweep = std::make_shared<BackendDynamicsSweep<Backend>>(
                    *dynamics_, outer_span);
                scheduler_->add_outer_collision(outer_sweep);
            }

            if (dynamics_->needs_pre_collision_hook()) {
                auto fluid = index_lists_->fluid();
                if (!fluid.empty()) {
                    scheduler_->add_pre_collision_sweep(
                        std::make_shared<PreCollisionSweep>(*dynamics_, fluid));
                }
            }
            if (dynamics_->needs_post_collision_hook()) {
                auto fluid = index_lists_->fluid();
                if (!fluid.empty()) {
                    scheduler_->add_post_collision_sweep(
                        std::make_shared<PostCollisionSweep>(*dynamics_, fluid));
                }
            }
        }

        for (auto& [flag, bc] : boundary_processors_) {
            (void)flag;
            scheduler_->add_boundary_sweep(
                std::make_shared<BoundarySweep>(std::move(bc)));
        }
        for (auto& bc : extra_boundaries_) {
            scheduler_->add_boundary_sweep(
                std::make_shared<BoundarySweep>(std::move(bc)));
        }

        for (auto& obs : observers_)
            scheduler_->add_observer(std::move(obs));
        for (auto& [obs, interval] : periodic_observers_)
            scheduler_->add_periodic_observer(std::move(obs), interval);

        SimulationAssembly<Lattice> assembly;
        assembly.pdfs = pdfs_;
        assembly.macro = macro_;
        assembly.flag_field = flag_field_;
        assembly.index_lists = index_lists_;
        assembly.force_field = force_field_;
        assembly.scheduler = std::move(scheduler_);
        return assembly;
    }

private:
    core::Index num_nodes_;
    core::Index Nx_ = 0, Ny_ = 0, Nz_ = 1;
    core::real_t omega_ = 0.0;
    bool need_force_field_ = false;

    std::shared_ptr<domain::PdfField<Lattice>> pdfs_;
    std::shared_ptr<domain::MacroField> macro_;
    std::shared_ptr<domain::FlagField> flag_field_;
    std::shared_ptr<domain::IndexLists> index_lists_;
    std::shared_ptr<domain::ForceField> force_field_;
    std::unique_ptr<Scheduler> scheduler_;
    std::shared_ptr<core::IDynamics> dynamics_;

    struct FlaggedBoundary {
        core::NodeFlag flag;
        std::shared_ptr<core::IBoundaryProcessor> processor;
    };
    std::vector<FlaggedBoundary> boundary_processors_;
    std::vector<std::shared_ptr<core::IBoundaryProcessor>> extra_boundaries_;

    struct PeriodicObserverEntry {
        std::shared_ptr<core::IObserver> observer;
        core::Index interval;
    };
    std::vector<std::shared_ptr<core::IObserver>> observers_;
    std::vector<PeriodicObserverEntry> periodic_observers_;

    /// Factory: creates an IBoundaryProcessor from a ZoneDescriptor.
    std::shared_ptr<core::IBoundaryProcessor> make_boundary(
        const preprocessing::ZoneDescriptor& zd) {
        auto indices = index_lists_->get_nodes(zd.flag_type);
        if (indices.empty()) return nullptr;

        const auto& bk = zd.boundary_kind;

        if (bk == "BounceBack") {
            return std::make_shared<boundaries::wall::BounceBack<Lattice>>(
                *pdfs_, *flag_field_, indices, Nx_, Ny_, Nz_);
        }

        core::Vector<core::real_t, Lattice::D> bc_vel{};
        for (int d = 0; d < Lattice::D && d < 3; ++d) {
            bc_vel[d] = static_cast<core::real_t>(zd.velocity[d]);
        }

        if (bk == "MovingWall") {
            return std::make_shared<boundaries::wall::MovingWall<Lattice>>(
                *pdfs_, *macro_, *flag_field_, indices, bc_vel, Nx_, Ny_, Nz_);
        }

        // Default: wall_dir=1 (toward interior), wall_axis=0 (x-axis)
        if (bk == "VelocityInlet") {
            return std::make_shared<
                boundaries::inlet_outlet::velocity_inlet::NeeVelocityInlet<Lattice>>(
                *pdfs_, *macro_, *flag_field_, indices, bc_vel,
                Nx_, Ny_, Nz_, /*wall_dir=*/1, /*wall_axis=*/0);
        }

        // Default: wall_dir=-1 (toward interior from outlet), wall_axis=0
        if (bk == "ConvectiveOutflow" || bk == "Outflow") {
            return std::make_shared<
                boundaries::inlet_outlet::outflow::ConvectiveOutflow<Lattice>>(
                *pdfs_, *macro_, *flag_field_, indices,
                Nx_, Ny_, Nz_, /*wall_dir=*/-1, /*wall_axis=*/0);
        }

        // Default normal: (-1, 0, 0)
        if (bk == "ZeroGradient" || bk == "ZeroGradientOutlet") {
            return std::make_shared<
                boundaries::inlet_outlet::outflow::ZeroGradientOutlet<Lattice>>(
                *pdfs_, indices, /*dir_x=*/-1, /*dir_y=*/0, /*dir_z=*/0,
                Nx_, Ny_, Nz_);
        }

        return nullptr;
    }
};

} // namespace opencal::lbm::pipeline
