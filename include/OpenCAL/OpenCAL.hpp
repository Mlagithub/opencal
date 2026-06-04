#ifndef OPENCAL_CPP_OPENCAL_HPP
#define OPENCAL_CPP_OPENCAL_HPP

// Core — types, constants, interfaces, lattice descriptors, unit conversion
#include "core/types.hpp"
#include "core/math/vector.hpp"
#include "core/lattice/D2Q9.hpp"
#include "core/lattice/D3Q19.hpp"
#include "core/lattice/D3Q27.hpp"
#include "core/unit_conversion.hpp"
#include "core/geometry_data/node_flags.hpp"
#include "core/geometry_data/surface_data.hpp"
#include "core/interfaces/ISweep.hpp"
#include "core/interfaces/IDynamics.hpp"
#include "core/interfaces/IBoundaryProcessor.hpp"
#include "core/interfaces/ContextTypes.hpp"

// Domain — field containers, grid topology, index lists
#include "domain/field.hpp"
#include "domain/flag_field.hpp"
#include "domain/block.hpp"
#include "domain/block_forest.hpp"
#include "domain/index_lists.hpp"

// Dynamics — collision operators, equilibrium, macroscopic
#include "dynamics/equilibrium.hpp"
#include "dynamics/macroscopic.hpp"
#include "dynamics/collision/bgk.hpp"

// Boundaries — boundary conditions
#include "boundaries/bounce_back.hpp"
#include "boundaries/equilibrium_bc.hpp"
#include "boundaries/zou_he.hpp"

// Pipeline — scheduler, sweeps, builder, convergence
#include "pipeline/scheduler.hpp"
#include "pipeline/sweeps.hpp"
#include "pipeline/simulation_builder.hpp"
#include "pipeline/convergence_monitor.hpp"

// Backend — parallel execution policies
#include "backend/policy.hpp"
#include "backend/cpu_serial.hpp"
#include "backend/cpu_omp.hpp"

// Observers — in-situ analysis
#include "observers/interface.hpp"
#include "observers/point_probe.hpp"
#include "observers/drag_force.hpp"

// Preprocessing — geometry processing pipelines
#include "preprocessing/stl_parser.hpp"
#include "preprocessing/indicators.hpp"
#include "preprocessing/voxelizer.hpp"
#include "preprocessing/box_builder.hpp"

// I/O — export, config, logging, checkpoint
#include "io/exporter.hpp"
#include "io/config.hpp"
#include "io/logger.hpp"

// Utilities
#include "utils/io.hpp"

namespace OpenCAL {
    // Optionally put convenience typedefs or wrappers here
}

#endif // OPENCAL_CPP_OPENCAL_HPP
