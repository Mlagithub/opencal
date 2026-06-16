#pragma once
#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_collision_registry.hpp>
#include <OpenCAL/dynamics/relaxation/cumulant_relax_op.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
namespace OL = opencal::core::lattice; namespace OR = opencal::dynamics::relaxation; namespace OB = opencal::backend;
OPENCAL_REGISTER_GPU_COLLISION("Cumulant", D2Q9,  cumulant_d2q9,  (OB::launch_gpu_collision_entry<OL::D2Q9,  OR::CumulantRelaxOp<OL::D2Q9> >));
OPENCAL_REGISTER_GPU_COLLISION("Cumulant", D3Q19, cumulant_d3q19, (OB::launch_gpu_collision_entry<OL::D3Q19, OR::CumulantRelaxOp<OL::D3Q19> >));
OPENCAL_REGISTER_GPU_COLLISION("Cumulant", D3Q27, cumulant_d3q27, (OB::launch_gpu_collision_entry<OL::D3Q27, OR::CumulantRelaxOp<OL::D3Q27> >));
#endif
