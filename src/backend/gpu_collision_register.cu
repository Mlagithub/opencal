// ============================================================================
//  gpu_collision_register.cu — GPU collision model registration (nvcc only)
// ============================================================================
//
//  This file is compiled by nvcc ONLY.  The static-init-time lambdas call
//  OPENCAL_REGISTER_GPU_COLLISION, populating GpuCollisionRegistry before main().
//
//  ⚠ This file CANNOT be compiled by MSVC because it contains
//    <<<...>>> kernel launch syntax (via launch_composed_collision_entry).
//
//  All collision models (BGK, MRT, TRT, Cumulant, Regularized, Smagorinsky,
//  Wale, CentralMoment) are registered here with their combinator types.
// ============================================================================

#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_collision_launcher.hpp>
#include <OpenCAL/core/lattice/D2Q5.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/lattice/D3Q7.hpp>
#include <OpenCAL/dynamics/collision/pdf/bgk_collision.hpp>
#include <OpenCAL/dynamics/collision/pdf/regularized_collision.hpp>
#include <OpenCAL/dynamics/collision_rules.hpp>
#include <OpenCAL/dynamics/combinator/add_sgs.hpp>
#include <OpenCAL/dynamics/combinator/add_source.hpp>
#include <OpenCAL/dynamics/combinator/lift_to_moment_space.hpp>
#include <OpenCAL/dynamics/force/guo_force.hpp>
#include <OpenCAL/dynamics/sgs/smagorinsky_sgs.hpp>
#include <OpenCAL/dynamics/sgs/wale_sgs.hpp>
#include <OpenCAL/dynamics/transform/central_moment_transform.hpp>
#include <OpenCAL/dynamics/transform/cumulant_transform.hpp>
#include <OpenCAL/dynamics/transform/mrt_transform.hpp>
#include <OpenCAL/dynamics/transform/trt_transform.hpp>

namespace OL = opencal::core::lattice;
namespace OC = opencal::dynamics;
namespace OB = opencal::backend;

// NOLINTBEGIN(cert-err58-cpp)

// ═══════════════════════════════════════════════════════════════════════
//  GPU collision model registrations
// ═══════════════════════════════════════════════════════════════════════

#define OPENCAL_REGISTER_GPU_COLLISION_ITEM(rule_name, lattice_tag, unique_id, param_type, ...)    \
    OPENCAL_REGISTER_GPU_COLLISION(                                                                \
        rule_name, lattice_tag, unique_id,                                                         \
        (OB::launch_composed_collision_entry<OL::lattice_tag, __VA_ARGS__>), param_type);

OPENCAL_GPU_COLLISION_REGISTRATIONS(OPENCAL_REGISTER_GPU_COLLISION_ITEM)

#undef OPENCAL_REGISTER_GPU_COLLISION_ITEM
// NOLINTEND(cert-err58-cpp)

#endif // OPENCAL_ENABLE_CUDA
