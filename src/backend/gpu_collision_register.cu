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

// "BGK" — D2Q5/D3Q7: bare BgkCollision (thermal/scalar transport, no force)
//         D2Q9/D3Q19/D3Q27: AddSource<BgkCollision, GuoForce> (backward compat)
OPENCAL_REGISTER_GPU_COLLISION(
    "BGK", D2Q5, bgk_d2q5_c,
    (OB::launch_composed_collision_entry<OL::D2Q5, OC::BgkCollision<OL::D2Q5>>), Bgk);
OPENCAL_REGISTER_GPU_COLLISION(
    "BGK", D3Q7, bgk_d3q7_c,
    (OB::launch_composed_collision_entry<OL::D3Q7, OC::BgkCollision<OL::D3Q7>>), Bgk);
OPENCAL_REGISTER_GPU_COLLISION(
    "BGK", D2Q9, bgk_d2q9_c,
    (OB::launch_composed_collision_entry<
        OL::D2Q9, OC::AddSource<OC::BgkCollision<OL::D2Q9>, OC::GuoForce<OL::D2Q9>, OL::D2Q9>>),
    Bgk);
OPENCAL_REGISTER_GPU_COLLISION(
    "BGK", D3Q19, bgk_d3q19_c,
    (OB::launch_composed_collision_entry<
        OL::D3Q19, OC::AddSource<OC::BgkCollision<OL::D3Q19>, OC::GuoForce<OL::D3Q19>, OL::D3Q19>>),
    Bgk);
OPENCAL_REGISTER_GPU_COLLISION(
    "BGK", D3Q27, bgk_d3q27_c,
    (OB::launch_composed_collision_entry<
        OL::D3Q27, OC::AddSource<OC::BgkCollision<OL::D3Q27>, OC::GuoForce<OL::D3Q27>, OL::D3Q27>>),
    Bgk);

OPENCAL_REGISTER_GPU_COLLISION(
    "MRT", D2Q9, mrt_d2q9_c,
    (OB::launch_composed_collision_entry<
        OL::D2Q9, OC::LiftToMomentSpace<OC::BgkCollision<OL::D2Q9>, OC::MrtTransform<OL::D2Q9>>>),
    Mrt);
OPENCAL_REGISTER_GPU_COLLISION(
    "MRT", D3Q19, mrt_d3q19_c,
    (OB::launch_composed_collision_entry<
        OL::D3Q19,
        OC::LiftToMomentSpace<OC::BgkCollision<OL::D3Q19>, OC::MrtTransform<OL::D3Q19>>>),
    Mrt);
OPENCAL_REGISTER_GPU_COLLISION(
    "MRT", D3Q27, mrt_d3q27_c,
    (OB::launch_composed_collision_entry<
        OL::D3Q27,
        OC::LiftToMomentSpace<OC::BgkCollision<OL::D3Q27>, OC::MrtTransform<OL::D3Q27>>>),
    Mrt);

OPENCAL_REGISTER_GPU_COLLISION(
    "TRT", D2Q9, trt_d2q9_c,
    (OB::launch_composed_collision_entry<
        OL::D2Q9, OC::LiftToMomentSpace<OC::BgkCollision<OL::D2Q9>, OC::TrtTransform<OL::D2Q9>>>),
    Trt);
OPENCAL_REGISTER_GPU_COLLISION(
    "TRT", D3Q19, trt_d3q19_c,
    (OB::launch_composed_collision_entry<
        OL::D3Q19,
        OC::LiftToMomentSpace<OC::BgkCollision<OL::D3Q19>, OC::TrtTransform<OL::D3Q19>>>),
    Trt);
OPENCAL_REGISTER_GPU_COLLISION(
    "TRT", D3Q27, trt_d3q27_c,
    (OB::launch_composed_collision_entry<
        OL::D3Q27,
        OC::LiftToMomentSpace<OC::BgkCollision<OL::D3Q27>, OC::TrtTransform<OL::D3Q27>>>),
    Trt);

OPENCAL_REGISTER_GPU_COLLISION(
    "Regularized", D2Q9, regularized_d2q9_c,
    (OB::launch_composed_collision_entry<OL::D2Q9, OC::RegularizedCollision<OL::D2Q9>>), Bgk);
OPENCAL_REGISTER_GPU_COLLISION(
    "Regularized", D3Q19, regularized_d3q19_c,
    (OB::launch_composed_collision_entry<OL::D3Q19, OC::RegularizedCollision<OL::D3Q19>>), Bgk);
OPENCAL_REGISTER_GPU_COLLISION(
    "Regularized", D3Q27, regularized_d3q27_c,
    (OB::launch_composed_collision_entry<OL::D3Q27, OC::RegularizedCollision<OL::D3Q27>>), Bgk);

OPENCAL_REGISTER_GPU_COLLISION(
    "Smagorinsky", D2Q9, smag_d2q9_c,
    (OB::launch_composed_collision_entry<
        OL::D2Q9, OC::AddSGS<OC::BgkCollision<OL::D2Q9>, OC::SmagorinskySgs, OL::D2Q9>>),
    Bgk);
OPENCAL_REGISTER_GPU_COLLISION(
    "Smagorinsky", D3Q19, smag_d3q19_c,
    (OB::launch_composed_collision_entry<
        OL::D3Q19, OC::AddSGS<OC::BgkCollision<OL::D3Q19>, OC::SmagorinskySgs, OL::D3Q19>>),
    Bgk);
OPENCAL_REGISTER_GPU_COLLISION(
    "Smagorinsky", D3Q27, smag_d3q27_c,
    (OB::launch_composed_collision_entry<
        OL::D3Q27, OC::AddSGS<OC::BgkCollision<OL::D3Q27>, OC::SmagorinskySgs, OL::D3Q27>>),
    Bgk);

OPENCAL_REGISTER_GPU_COLLISION(
    "Wale", D2Q9, wale_d2q9_c,
    (OB::launch_composed_collision_entry<
        OL::D2Q9, OC::AddSGS<OC::BgkCollision<OL::D2Q9>, OC::WaleSgs, OL::D2Q9>>),
    Bgk);
OPENCAL_REGISTER_GPU_COLLISION(
    "Wale", D3Q19, wale_d3q19_c,
    (OB::launch_composed_collision_entry<
        OL::D3Q19, OC::AddSGS<OC::BgkCollision<OL::D3Q19>, OC::WaleSgs, OL::D3Q19>>),
    Bgk);
OPENCAL_REGISTER_GPU_COLLISION(
    "Wale", D3Q27, wale_d3q27_c,
    (OB::launch_composed_collision_entry<
        OL::D3Q27, OC::AddSGS<OC::BgkCollision<OL::D3Q27>, OC::WaleSgs, OL::D3Q27>>),
    Bgk);

// ── Cumulant (LiftToMomentSpace + CumulantTransform) ──
OPENCAL_REGISTER_GPU_COLLISION(
    "Cumulant", D2Q9, cumulant_d2q9_c,
    (OB::launch_composed_collision_entry<
        OL::D2Q9,
        OC::LiftToMomentSpace<OC::BgkCollision<OL::D2Q9>, OC::CumulantTransform<OL::D2Q9>>>),
    Cumulant);
OPENCAL_REGISTER_GPU_COLLISION(
    "Cumulant", D3Q19, cumulant_d3q19_c,
    (OB::launch_composed_collision_entry<
        OL::D3Q19,
        OC::LiftToMomentSpace<OC::BgkCollision<OL::D3Q19>, OC::CumulantTransform<OL::D3Q19>>>),
    Cumulant);
OPENCAL_REGISTER_GPU_COLLISION(
    "Cumulant", D3Q27, cumulant_d3q27_c,
    (OB::launch_composed_collision_entry<
        OL::D3Q27,
        OC::LiftToMomentSpace<OC::BgkCollision<OL::D3Q27>, OC::CumulantTransform<OL::D3Q27>>>),
    Cumulant);

OPENCAL_REGISTER_GPU_COLLISION(
    "CentralMoment", D2Q9, cm_d2q9_c,
    (OB::launch_composed_collision_entry<
        OL::D2Q9,
        OC::LiftToMomentSpace<OC::BgkCollision<OL::D2Q9>, OC::CentralMomentTransform<OL::D2Q9>>>),
    Bgk);
OPENCAL_REGISTER_GPU_COLLISION(
    "CentralMoment", D3Q19, cm_d3q19_c,
    (OB::launch_composed_collision_entry<
        OL::D3Q19,
        OC::LiftToMomentSpace<OC::BgkCollision<OL::D3Q19>, OC::CentralMomentTransform<OL::D3Q19>>>),
    Bgk);
OPENCAL_REGISTER_GPU_COLLISION(
    "CentralMoment", D3Q27, cm_d3q27_c,
    (OB::launch_composed_collision_entry<
        OL::D3Q27,
        OC::LiftToMomentSpace<OC::BgkCollision<OL::D3Q27>, OC::CentralMomentTransform<OL::D3Q27>>>),
    Bgk);
// NOLINTEND(cert-err58-cpp)

#endif // OPENCAL_ENABLE_CUDA
