#pragma once
// ============================================================================
//  gpu_bgk_collision.hpp — GPU BGK collision registration (Phase 2)
// ============================================================================
#ifdef OPENCAL_ENABLE_CUDA

#include <OpenCAL/backend/gpu_collision_registry.hpp>
#include <OpenCAL/dynamics/relaxation/bgk_relax_op.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>

namespace OL = opencal::core::lattice;
namespace OR = opencal::dynamics::relaxation;
namespace OB = opencal::backend;

// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER_GPU_COLLISION("BGK", D2Q9,  bgk_d2q9,
    (OB::launch_gpu_collision_entry<OL::D2Q9,  OR::BgkRelaxOp<OL::D2Q9> >));
OPENCAL_REGISTER_GPU_COLLISION("BGK", D3Q19, bgk_d3q19,
    (OB::launch_gpu_collision_entry<OL::D3Q19, OR::BgkRelaxOp<OL::D3Q19> >));
OPENCAL_REGISTER_GPU_COLLISION("BGK", D3Q27, bgk_d3q27,
    (OB::launch_gpu_collision_entry<OL::D3Q27, OR::BgkRelaxOp<OL::D3Q27> >));
// NOLINTEND(cert-err58-cpp)

#endif
