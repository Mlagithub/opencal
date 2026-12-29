#ifndef OPENCAL_CPP_OPENCAL_HPP
#define OPENCAL_CPP_OPENCAL_HPP

// Core — types, constants, safety guards, interfaces, lattice, unit conversion
#include "core/constants.hpp"
#include "core/enums.hpp"
#include "core/geometry_data/node_flags.hpp"
#include "core/geometry_data/surface_data.hpp"
#include "core/math/vector.hpp"
#include "core/run_status.hpp"
#include "core/safety_guards.hpp"
#include "core/types.hpp"
#include "core/unit_conversion.hpp"
#include "interfaces/IBoundaryCondition.hpp"
#include "interfaces/ICollisionOperator.hpp"
#include "interfaces/IObserver.hpp"
#include "interfaces/IStateStorage.hpp"
#include "interfaces/IStepScheme.hpp"
#include "interfaces/ISweep.hpp"

// Core — lattice system (X-macro + LatticeFactory)
#include "core/lattice_defs.hpp"

// Core — model registry (runtime physics model factory)

// Domain — shared storage primitives, grid topology, index lists
#include "domain/block.hpp"
#include "domain/block_forest.hpp"
#include "domain/cache_blocking.hpp"
#include "domain/field_storage.hpp"
#include "domain/flag_field.hpp"
#include "domain/force_accumulator.hpp"
#include "domain/force_field.hpp"
#include "domain/index_lists.hpp"
#include "domain/neighbor_offsets.hpp"
#include "domain/storage_codec.hpp"

// Dynamics — collision operators, equilibrium, macroscopic
#include "dynamics/equilibrium.hpp"
#include "dynamics/macroscopic.hpp"
#include "dynamics/relaxation/relaxation_kernel.hpp"
#include "dynamics/transform/moment_transform.hpp"

// Dynamics — collision operators + SGS + multiphase (combinator architecture)
#include "dynamics/collision/pdf/bgk_collision.hpp"
#include "dynamics/collision/pdf/regularized_collision.hpp"
#include "dynamics/collision_concepts.hpp"
#include "dynamics/combinator/add_sgs.hpp"
#include "dynamics/combinator/add_source.hpp"
#include "dynamics/combinator/lift_to_moment_space.hpp"
#include "dynamics/composed_collision.hpp"
#include "dynamics/force/guo_force.hpp"
#include "dynamics/force/velocity_shift.hpp"
#include "dynamics/pdf_collision_operator.hpp"
#include "dynamics/registered_models.hpp"
#include "dynamics/sgs/smagorinsky_sgs.hpp"
#include "dynamics/sgs/wale_sgs.hpp"
#include "dynamics/transform/central_moment_transform.hpp"
#include "dynamics/transform/cumulant_transform.hpp"
#include "dynamics/transform/mrt_transform.hpp"
#include "dynamics/transform/trt_transform.hpp"
#include "scheme/pdf_scheme.hpp"

// Dynamics — thermal ADE-LBM
#include "dynamics/multi_distribution/thermal/thermal_bgk.hpp"
#include "dynamics/multi_distribution/thermal/thermal_boundary.hpp"
#include "dynamics/multi_distribution/thermal/thermal_equilibrium.hpp"
#include "dynamics/multi_distribution/thermal/thermal_macroscopic.hpp"

// Dynamics — multiphase (Shan-Chen)
#include "dynamics/multiphase/shan_chen/eos.hpp"
#include "dynamics/multiphase/shan_chen/shan_chen_force_sweep.hpp"

// Dynamics — multi-distribution thermal
#include "dynamics/multi_distribution/thermal/boussinesq_coupling.hpp"

// Boundaries — boundary conditions
#include "boundaries/boundary_spec.hpp"
#include "boundaries/moment/moment_boundary_condition.hpp"
#include "boundaries/pdf/ibm/ibm_lbm.hpp"
#include "boundaries/pdf/inlet_outlet/outflow/convective_outflow.hpp"
#include "boundaries/pdf/inlet_outlet/outflow/zero_gradient.hpp"
#include "boundaries/pdf/inlet_outlet/pressure_bc/nee.hpp"
#include "boundaries/pdf/inlet_outlet/pressure_bc/pressure_outlet.hpp"
#include "boundaries/pdf/inlet_outlet/pressure_bc/zou_he.hpp"
#include "boundaries/pdf/inlet_outlet/velocity_inlet/equilibrium_bc.hpp"
#include "boundaries/pdf/inlet_outlet/velocity_inlet/nee.hpp"
#include "boundaries/pdf/inlet_outlet/velocity_inlet/regularized.hpp"
#include "boundaries/pdf/inlet_outlet/velocity_inlet/zou_he.hpp"
#include "boundaries/pdf/periodic/periodic.hpp"
#include "boundaries/pdf/wall/bounce_back.hpp"
#include "boundaries/pdf/wall/curved_wall.hpp"
#include "boundaries/pdf/wall/interpolated_bb.hpp"
#include "boundaries/pdf/wall/moving_wall.hpp"
#include "boundaries/pdf/wall/partial_bb.hpp"
#include "boundaries/pdf/wall/specular_reflection.hpp"
#include "boundaries/zone_boundary.hpp"

// Pipeline — driver, schemes, sweeps, simulation, convergence
#include "observers/convergence_monitor.hpp"
#include "observers/statistics_convergence_monitor.hpp"
#include "pipeline/distribution_spec.hpp"
#include "pipeline/driver.hpp"
#include "pipeline/interaction_registry.hpp"
#include "pipeline/scheme_registry.hpp"
#include "pipeline/simulation.hpp"
#include "pipeline/simulation_assembly.hpp"
#include "pipeline/state_factory.hpp"
#include "pipeline/sweeps.hpp"
#include "pipeline/time_step_manager.hpp"
#include "representation/moment/state.hpp"
#include "representation/moment/storage.hpp"
#include "representation/moment/view.hpp"
#include "representation/pdf/state.hpp"
#include "representation/pdf/view.hpp"
#include "scheme/moment_scheme.hpp"

// Physics models
#include "physics/IPhysicsModel.hpp"
#include "physics/isothermal_flow.hpp"
#include "physics/model_definition.hpp"
#include "physics/phasefield.hpp"
#include "physics/pseudopotential.hpp"
#include "physics/thermal_convection.hpp"

// ParamWeave — schema-driven configuration
#include <OpenCAL/config/lbm_keys.hpp>

#include <paramweave/parameter.h>

// Backend — parallel execution policies
#include "backend/cpu_omp.hpp"
#include "backend/cpu_serial.hpp"
#include "backend/gpu_collision.cuh" // GPU collision kernel declarations
#include "backend/gpu_cuda.hpp"      // CUDA backend placeholder
#include "backend/gpu_dynamics.hpp"  // IDeviceSyncable + DeviceXxxParams
#include "backend/gpu_hip.hpp"       // HIP  backend placeholder (future)
#include "backend/gpu_memory.hpp"    // DeviceFieldStorage
#include "backend/gpu_sweep.hpp"     // GpuCollisionSweep
#include "backend/policy.hpp"

// Communication — MPI domain decomposition & halo exchange
#include "communication/halo_pack.hpp"
#include "communication/mpi_environment.hpp"
#include "pipeline/moment/halo_pack_moment.hpp"
#include "pipeline/pdf/halo_pack_pdf.hpp"

// Observers — in-situ analysis
#include "observers/csv_time_series.hpp"
#include "observers/cutting_plane.hpp"
#include "observers/enstrophy.hpp"
#include "observers/flow_rate.hpp"
#include "observers/force_coefficients.hpp"
#include "observers/kinetic_energy.hpp"
#include "observers/line_probe.hpp"
#include "observers/mass_flow_rate.hpp"
#include "observers/momentum_exchange_force.hpp"
#include "observers/observer_output.hpp"
#include "observers/performance_observer.hpp"
#include "observers/point_probe.hpp"
#include "observers/strouhal_number.hpp"
#include "observers/time_averaged_field.hpp"

// Performance monitoring infrastructure
#include "pipeline/performance_timer.hpp"

// Preprocessing — geometry processing pipelines
#include "preprocessing/bvh.hpp"
#include "preprocessing/distance_field.hpp"
#include "preprocessing/indicator_factory.hpp"
#include "preprocessing/indicators.hpp"
#include "preprocessing/link_detector.hpp"
#include "preprocessing/preprocessing_pipeline.hpp"
#include "preprocessing/stl_parser.hpp"
#include "preprocessing/voxelizer.hpp"

// I/O — export, config, logging, cli, checkpoint, crash dump
#include "io/ICheckpointCodec.hpp"
#include "io/async_export.hpp"
#include "io/checkpoint.hpp"
#include "io/checkpoint_codec_moment.hpp"
#include "io/checkpoint_codec_pdf.hpp"
#include "io/checksum.hpp"
#include "io/cli_args.hpp"
#include "io/crash_dump.hpp"
#include "io/exporter.hpp"
#include "io/logger.hpp"
#include "io/state_codec.hpp"
#include "io/state_codec_moment.hpp"
#include "io/state_codec_pdf.hpp"
#include "io/vtk_xml.hpp"

namespace OpenCAL
{
    // Convenience typedefs and wrappers can be added here in future sprints.
}

#endif // OPENCAL_CPP_OPENCAL_HPP
