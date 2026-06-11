#ifndef OPENCAL_CPP_OPENCAL_HPP
#define OPENCAL_CPP_OPENCAL_HPP

// Core — types, constants, safety guards, interfaces, lattice, unit conversion
#include "core/types.hpp"
#include "core/constants.hpp"
#include "core/safety_guards.hpp"
#include "core/math/vector.hpp"
#include "core/lattice/D2Q9.hpp"
#include "core/lattice/D3Q19.hpp"
#include "core/lattice/D2Q5.hpp"
#include "core/lattice/D3Q7.hpp"
#include "core/lattice/D3Q27.hpp"
#include "core/unit_conversion.hpp"
#include "core/geometry_data/node_flags.hpp"
#include "core/geometry_data/surface_data.hpp"
#include "core/interfaces/ISweep.hpp"
#include "core/interfaces/IDynamics.hpp"
#include "core/interfaces/IBoundaryProcessor.hpp"
#include "core/interfaces/IObserver.hpp"
#include "core/interfaces/ContextTypes.hpp"

// Domain — field containers, grid topology, index lists
#include "domain/field_view.hpp"
#include "domain/flag_field.hpp"
#include "domain/force_field.hpp"
#include "domain/block.hpp"
#include "domain/block_forest.hpp"
#include "domain/indexing.hpp"
#include "domain/neighbor_index.hpp"
#include "domain/neighbor_offsets.hpp"
#include "domain/index_lists.hpp"
#include "domain/cache_blocking.hpp"

// Dynamics — collision operators, equilibrium, macroscopic
#include "dynamics/equilibrium.hpp"
#include "dynamics/macroscopic.hpp"
#include "dynamics/moment_transform.hpp"
#include "dynamics/relaxation/relaxation_kernel.hpp"
#include "dynamics/relaxation/bgk.hpp"
#include "dynamics/relaxation/trt.hpp"
#include "dynamics/relaxation/mrt.hpp"
#include "dynamics/relaxation/regularized.hpp"
#include "dynamics/relaxation/central_moment.hpp"
#include "dynamics/relaxation/cumulant.hpp"

// Dynamics — SGS turbulence models
#include "dynamics/sgs/smagorinsky.hpp"
#include "dynamics/sgs/smagorinsky_dynamics.hpp"
#include "dynamics/sgs/wale.hpp"
#include "dynamics/sgs/wale_dynamics.hpp"
#include "dynamics/sgs/sgs_decorator.hpp"

// Dynamics — thermal ADE-LBM
#include "dynamics/multi_distribution/thermal/thermal_equilibrium.hpp"
#include "dynamics/multi_distribution/thermal/thermal_macroscopic.hpp"
#include "dynamics/multi_distribution/thermal/thermal_bgk.hpp"
#include "dynamics/multi_distribution/thermal/thermal_boundary.hpp"

// Dynamics — multiphase (Shan-Chen)
#include "dynamics/multiphase/shan_chen/pseudopotential.hpp"
#include "dynamics/multiphase/shan_chen/interaction_force.hpp"

// Dynamics — force schemes
#include "dynamics/force/guo.hpp"
#include "dynamics/force/edm.hpp"
#include "dynamics/force/velocity_shift.hpp"
#include "dynamics/force/boussinesq.hpp"

// Boundaries — boundary conditions
#include "boundaries/wall/bounce_back.hpp"
#include "boundaries/wall/moving_wall.hpp"
#include "boundaries/wall/interpolated_bb.hpp"
#include "boundaries/wall/specular_reflection.hpp"
#include "boundaries/wall/partial_bb.hpp"
#include "boundaries/periodic/periodic.hpp"
#include "boundaries/inlet_outlet/velocity_inlet/nee.hpp"
#include "boundaries/inlet_outlet/pressure_bc/zou_he.hpp"
#include "boundaries/inlet_outlet/pressure_bc/anti_bounce_back.hpp"
#include "boundaries/inlet_outlet/outflow/convective_outflow.hpp"
#include "boundaries/inlet_outlet/outflow/zero_gradient.hpp"
#include "boundaries/inlet_outlet/velocity_inlet/equilibrium_bc.hpp"
#include "boundaries/inlet_outlet/velocity_inlet/zou_he.hpp"
#include "boundaries/inlet_outlet/velocity_inlet/regularized.hpp"
#include "boundaries/inlet_outlet/pressure_bc/nee.hpp"
#include "boundaries/ibm/ibm_lbm.hpp"
#include "boundaries/boundary_registry.hpp"

// Pipeline — scheduler, sweeps, builder, convergence
#include "pipeline/time_step_manager.hpp"
#include "pipeline/scheduler.hpp"
#include "pipeline/sweeps.hpp"
#include "physics/IPhysicsModel.hpp"
#include "physics/isothermal_flow.hpp"
#include "physics/boussinesq_thermal.hpp"
#include "physics/shan_chen_multiphase.hpp"
#include "pipeline/simulation.hpp"
#include "pipeline/convergence_monitor.hpp"
#include "pipeline/statistics_convergence_monitor.hpp"

// Force instantiation of class-template self-registrations for common
// lattice types.  inline static members of class templates are only
// initialised when the enclosing class is ODR-used; the following
// references ensure every ComponentFactory registry is populated
// before any Simulation::from_yaml() call.
namespace opencal::detail {

using L2 = core::lattice::D2Q9;
using L3 = core::lattice::D3Q19;

// ── Dynamics ──────────────────────────────────────────────────────
inline const bool _reg_dyn_bgk_l2  = dynamics::relaxation::BgkDynamics<L2>::_registered;
inline const bool _reg_dyn_bgk_l3  = dynamics::relaxation::BgkDynamics<L3>::_registered;
inline const bool _reg_dyn_mrt_l2  = dynamics::relaxation::MrtDynamics<L2>::_registered;
inline const bool _reg_dyn_trt_l2  = dynamics::relaxation::TrtDynamics<L2>::_registered;
inline const bool _reg_dyn_reg_l2  = dynamics::relaxation::RegularizedDynamics<L2>::_registered;
inline const bool _reg_dyn_reg_l3  = dynamics::relaxation::RegularizedDynamics<L3>::_registered;
inline const bool _reg_dyn_smg_l2  = dynamics::sgs::SmagorinskyDynamics<L2>::_registered;
inline const bool _reg_dyn_smg_l3  = dynamics::sgs::SmagorinskyDynamics<L3>::_registered;
inline const bool _reg_dyn_wle_l2  = dynamics::sgs::WaleDynamics<L2>::_registered;
inline const bool _reg_dyn_wle_l3  = dynamics::sgs::WaleDynamics<L3>::_registered;
inline const bool _reg_dyn_cum_l2  = dynamics::relaxation::CumulantDynamics<L2>::_registered;
inline const bool _reg_dyn_cum_l3  = dynamics::relaxation::CumulantDynamics<L3>::_registered;
inline const bool _reg_dyn_cmm_l2  = dynamics::relaxation::CentralMomentDynamics<L2>::_registered;
inline const bool _reg_dyn_cmm_l3  = dynamics::relaxation::CentralMomentDynamics<L3>::_registered;

// ── Boundary processors ───────────────────────────────────────────
inline const bool _reg_bnd_bb_l2   = boundaries::wall::BounceBack<L2>::_registered;
inline const bool _reg_bnd_bb_l3   = boundaries::wall::BounceBack<L3>::_registered;
inline const bool _reg_bnd_mw_l2   = boundaries::wall::MovingWall<L2>::_registered;
inline const bool _reg_bnd_vi_l2   = boundaries::inlet_outlet::velocity_inlet::NeeVelocityInlet<L2>::_registered;
inline const bool _reg_bnd_vi_l3   = boundaries::inlet_outlet::velocity_inlet::NeeVelocityInlet<L3>::_registered;
inline const bool _reg_bnd_co_l2   = boundaries::inlet_outlet::outflow::ConvectiveOutflow<L2>::_registered;
inline const bool _reg_bnd_co_l3   = boundaries::inlet_outlet::outflow::ConvectiveOutflow<L3>::_registered;

// ── Physics models ────────────────────────────────────────────────
inline const bool _reg_mod_iso_l2  = IsothermalFlowModel<L2>::_registered;
inline const bool _reg_mod_iso_l3  = IsothermalFlowModel<L3>::_registered;
inline const bool _reg_mod_bth_l2  = BoussinesqThermalModel<L2, core::lattice::D2Q5>::_registered;
inline const bool _reg_mod_sc_l2   = ShanChenMultiphaseModel<L2>::_registered;

} // namespace opencal::detail

// ParamWeave — schema-driven configuration
#include <paramweave/parameter.h>
#include <OpenCAL/config/lbm_keys.hpp>

// Backend — parallel execution policies
#include "backend/policy.hpp"
#include "backend/cpu_serial.hpp"
#include "backend/cpu_omp.hpp"
// #include "backend/gpu_cuda.hpp"   // uncomment when implemented
// #include "backend/gpu_hip.hpp"    // uncomment when implemented

// Communication — MPI domain decomposition & halo exchange
#include "communication/decomposition.hpp"
#include "communication/halo_exchange.hpp"

// Observers — in-situ analysis
#include "observers/observer_base.hpp"
#include "observers/point_probe.hpp"
#include "observers/kinetic_energy.hpp"
#include "observers/enstrophy.hpp"
#include "observers/mass_flow_rate.hpp"
#include "observers/flow_rate.hpp"
#include "observers/line_probe.hpp"
#include "observers/force_coefficients.hpp"
#include "observers/strouhal_number.hpp"
#include "observers/momentum_exchange_force.hpp"
#include "observers/time_averaged_field.hpp"
#include "observers/cutting_plane.hpp"
#include "observers/observer_output.hpp"
#include "observers/performance_observer.hpp"

// Performance monitoring infrastructure
#include "pipeline/performance_timer.hpp"

// Preprocessing — geometry processing pipelines
#include "preprocessing/stl_parser.hpp"
#include "preprocessing/indicators.hpp"
#include "preprocessing/link_detector.hpp"
#include "preprocessing/bvh.hpp"
#include "preprocessing/distance_field.hpp"
#include "preprocessing/indicator_factory.hpp"
#include "preprocessing/voxelizer.hpp"
#include "preprocessing/preprocessing_pipeline.hpp"

// I/O — export, config, logging, cli, checkpoint, crash dump
#include "io/exporter.hpp"
#include "io/vtk_xml.hpp"
#include "io/cli_args.hpp"
#include "io/logger.hpp"
#include "io/checkpoint.hpp"
#include "io/crash_dump.hpp"
#include "io/async_export.hpp"

namespace OpenCAL {
    // Convenience typedefs and wrappers can be added here in future sprints.
}

#endif // OPENCAL_CPP_OPENCAL_HPP
