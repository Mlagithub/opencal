#pragma once
#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_collision_registry.hpp>
#include <OpenCAL/dynamics/relaxation/regularized_relax_op.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
namespace OL = opencal::core::lattice; namespace OR = opencal::dynamics::relaxation; namespace OB = opencal::backend;
OPENCAL_REGISTER_GPU_COLLISION("Regularized", D2Q9,  reg_d2q9,  (OB::launch_gpu_collision_entry<OL::D2Q9,  OR::RegularizedRelaxOp<OL::D2Q9> >));
OPENCAL_REGISTER_GPU_COLLISION("Regularized", D3Q19, reg_d3q19, (OB::launch_gpu_collision_entry<OL::D3Q19, OR::RegularizedRelaxOp<OL::D3Q19> >));
OPENCAL_REGISTER_GPU_COLLISION("Regularized", D3Q27, reg_d3q27, (OB::launch_gpu_collision_entry<OL::D3Q27, OR::RegularizedRelaxOp<OL::D3Q27> >));
#endif
