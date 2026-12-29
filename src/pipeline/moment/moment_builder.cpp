// ============================================================================
//  moment_builder.cpp — orchestration of the moment representation factories
// ============================================================================
//
//  The shared compile phases run in compile_case.  This file owns only the
//  per-assembly orchestration and explicit instantiations; the geometry, block,
//  transport, boundary and observer factories live in their own implementation
//  units under this directory.

#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/physics_config.hpp>
#include <OpenCAL/dynamics/sgs/smagorinsky_sgs.hpp>
#include <OpenCAL/dynamics/sgs/wale_sgs.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include "moment_assembler.hpp"
#include "moment_assembler_blocks_impl.hpp"
#include "moment_assembler_boundaries_impl.hpp"
#include "moment_assembler_geometry_impl.hpp"
#include "moment_assembler_observers_impl.hpp"
#include "moment_assembler_transport_impl.hpp"

namespace opencal::pipeline
{
    template <class Lattice, class SgsModel>
    MomentAssembler<Lattice, SgsModel>::MomentAssembler(
        const Config &spec_in, cfg::View root_in, const IPhysicsModel &model_in,
        const preprocessing::PreprocessingResult &prep_in, SimulationAssembly &assembly_in,
        const std::string &output_dir_in, Observation &observations_in,
        const dynamics::NormalizedPhysics &physics_in,
        const core::Vector<core::real_t, 3> &body_force_in, SgsModel sgs_in)
        : spec(spec_in), root(root_in), model(model_in), prep(prep_in), assembly(assembly_in),
          output_dir(output_dir_in), observations(observations_in), physics(physics_in),
          body_force(body_force_in), sgs(sgs_in)
    {
    }

    template <class Lattice, class SgsModel>
    void MomentAssembler<Lattice, SgsModel>::prepare_geometry(BuildState &state)
    {
        validate_configuration(state);
        collect_local_block_domains(state);
        build_local_cut_link_plans(state);
        build_topology_and_projector(state);
    }

    template <class Lattice, class SgsModel>
    std::shared_ptr<core::IStepScheme> MomentAssembler<Lattice, SgsModel>::build()
    {
        BuildState state;
        prepare_geometry(state);
        build_blocks(state);
        build_classification(state);
        configure_forcing_and_collision(state);
        validate_couplings(state);
        attach_gpu(state);
        build_scalar_transport(state);
        apply_couplings(state);
        project_boundaries(state);
        build_scalar_boundaries(state);
        setup_observers(state);
        return state.moment_scheme;
    }

    template class MomentAssembler<core::lattice::D2Q9, dynamics::relaxation::NoSgs>;
    template class MomentAssembler<core::lattice::D2Q9, dynamics::SmagorinskySgs>;
    template class MomentAssembler<core::lattice::D2Q9, dynamics::WaleSgs>;
    template class MomentAssembler<core::lattice::D3Q19, dynamics::relaxation::NoSgs>;
    template class MomentAssembler<core::lattice::D3Q19, dynamics::SmagorinskySgs>;
    template class MomentAssembler<core::lattice::D3Q19, dynamics::WaleSgs>;
    template class MomentAssembler<core::lattice::D3Q27, dynamics::relaxation::NoSgs>;
    template class MomentAssembler<core::lattice::D3Q27, dynamics::SmagorinskySgs>;
    template class MomentAssembler<core::lattice::D3Q27, dynamics::WaleSgs>;

} // namespace opencal::pipeline
