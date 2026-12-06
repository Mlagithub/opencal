#ifndef OPENCAL_CPP_OPENCAL_HPP
#define OPENCAL_CPP_OPENCAL_HPP

// Core — types, constants, safety guards, interfaces, lattice, unit conversion
#include "core/types.hpp"
#include "core/constants.hpp"
#include "core/safety_guards.hpp"
#include "core/math/vector.hpp"
#include "core/unit_conversion.hpp"
#include "core/geometry_data/node_flags.hpp"
#include "core/geometry_data/surface_data.hpp"
#include "core/interfaces/ISweep.hpp"
#include "core/interfaces/IDynamics.hpp"
#include "core/interfaces/IBoundaryProcessor.hpp"
#include "core/interfaces/IObserver.hpp"
#include "core/interfaces/ContextTypes.hpp"

// Core — lattice system (X-macro + LatticeFactory)
#include "core/lattice_defs.hpp"

// Core — model registry (runtime physics model factory)
#include "core/model_registry.hpp"

// Domain — field containers, grid topology, index lists
#include "domain/field_view.hpp"
#include "domain/field_storage.hpp"
#include "domain/storage_codec.hpp"
#include "domain/storage_view.hpp"
#include "domain/flag_field.hpp"
#include "domain/force_field.hpp"
#include "domain/block.hpp"
#include "domain/block_forest.hpp"
#include "domain/neighbor_offsets.hpp"
#include "domain/index_lists.hpp"
#include "domain/cache_blocking.hpp"

// Dynamics — collision operators, equilibrium, macroscopic
#include "dynamics/equilibrium.hpp"
#include "dynamics/macroscopic.hpp"
#include "dynamics/transform/moment_transform.hpp"
#include "dynamics/relaxation/relaxation_kernel.hpp"

// Dynamics — collision operators + SGS + multiphase (combinator architecture)
#include "dynamics/collision_concepts.hpp"
#include "dynamics/collision/bgk_collision.hpp"
#include "dynamics/collision/regularized_collision.hpp"
#include "dynamics/force/guo_force.hpp"
#include "dynamics/force/edm_force.hpp"
#include "dynamics/force/velocity_shift.hpp"
#include "dynamics/combinator/add_force.hpp"
#include "dynamics/combinator/add_sgs.hpp"
#include "dynamics/combinator/lift_to_moment_space.hpp"
#include "dynamics/sgs/smagorinsky_sgs.hpp"
#include "dynamics/sgs/wale_sgs.hpp"
#include "dynamics/transform/mrt_transform.hpp"
#include "dynamics/transform/trt_transform.hpp"
#include "dynamics/transform/cumulant_transform.hpp"
#include "dynamics/transform/central_moment_transform.hpp"
#include "dynamics/multiphase/multiphase_concept.hpp"
#include "dynamics/multiphase/no_multiphase.hpp"
// 按需启用: #include "dynamics/multiphase/shan_chen_interaction.hpp"
// 按需启用: #include "dynamics/multiphase/free_energy_interaction.hpp"
#include "dynamics/composed_dynamics.hpp"
#include "dynamics/registered_models.hpp"

// Dynamics — thermal ADE-LBM
#include "dynamics/multi_distribution/thermal/thermal_equilibrium.hpp"
#include "dynamics/multi_distribution/thermal/thermal_macroscopic.hpp"
#include "dynamics/multi_distribution/thermal/thermal_bgk.hpp"
#include "dynamics/multi_distribution/thermal/thermal_boundary.hpp"

// Dynamics — multiphase (Shan-Chen)
#include "dynamics/multiphase/shan_chen/eos.hpp"
#include "dynamics/multiphase/shan_chen/pseudopotential_dynamics.hpp"

// Dynamics — multi-distribution thermal
#include "dynamics/multi_distribution/thermal/boussinesq_coupling.hpp"

// Boundaries — boundary conditions
#include "boundaries/wall/bounce_back.hpp"
#include "boundaries/wall/moving_wall.hpp"
#include "boundaries/wall/interpolated_bb.hpp"
#include "boundaries/wall/curved_wall.hpp"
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

// Pipeline — scheduler, sweeps, simulation, convergence
#include "pipeline/time_step_manager.hpp"
#include "pipeline/scheduler.hpp"
#include "pipeline/sweeps.hpp"
#include "pipeline/distribution_spec.hpp"
#include "pipeline/simulation_assembly.hpp"
#include "pipeline/interaction_registry.hpp"
#include "pipeline/simulation.hpp"
#include "pipeline/convergence_monitor.hpp"
#include "pipeline/statistics_convergence_monitor.hpp"

// Physics models
#include "physics/IPhysicsModel.hpp"
#include "physics/isothermal_flow.hpp"
#include "physics/thermal_convection.hpp"
#include "physics/pseudopotential.hpp"
#include "physics/phasefield.hpp"

// ParamWeave — schema-driven configuration
#include <paramweave/parameter.h>
#include <OpenCAL/config/lbm_keys.hpp>

// Backend — parallel execution policies
#include "backend/policy.hpp"
#include "backend/cpu_serial.hpp"
#include "backend/cpu_omp.hpp"
#include "backend/gpu_memory.hpp"     // DeviceFieldStorage + __constant__ offsets
#include "backend/gpu_dynamics.hpp"   // IDeviceSyncable + DeviceXxxParams
#include "backend/gpu_sweep.hpp"      // GpuCollisionSweep
#include "backend/gpu_collision.cuh"   // GPU collision kernel declarations
#include "backend/gpu_cuda.hpp"       // CUDA backend placeholder
#include "backend/gpu_hip.hpp"        // HIP  backend placeholder (future)

// Communication — MPI domain decomposition & halo exchange
#include "communication/distributed_topology.hpp"
#include "communication/halo_pack.hpp"
#include "communication/halo_exchange.hpp"
#include "communication/mpi_environment.hpp"

// Observers — in-situ analysis
#include "observers/csv_time_series.hpp"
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
