#pragma once
// ============================================================================
//  moment_assembler.hpp — construction of the moment engine
// ============================================================================
//
//  Owns the assembly inputs (configuration, preprocessing result, local block
//  assembly, physics parameters and subgrid model) for one concrete lattice
//  and exposes build() to lower them into a MomentScheme.

#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/physics_config.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <memory>
#include <string>

#include "moment_assembler_state.hpp"

namespace opencal::pipeline
{
    template <class Lattice, class SgsModel> class MomentAssembler
    {
      public:
        MomentAssembler(const Config &spec_in, cfg::View root_in, const IPhysicsModel &model_in,
                        const preprocessing::PreprocessingResult &prep_in,
                        SimulationAssembly &assembly_in, const std::string &output_dir_in,
                        Observation &observations_in, const dynamics::NormalizedPhysics &physics_in,
                        const core::Vector<core::real_t, 3> &body_force_in, SgsModel sgs_in);

        std::shared_ptr<core::IStepScheme> build();

      private:
        using BuildState = MomentAssemblerState<Lattice, SgsModel>;
        void prepare_geometry(BuildState &state);
        void validate_configuration(BuildState &state);
        void collect_local_block_domains(BuildState &state);
        void build_local_cut_link_plans(BuildState &state);
        void build_topology_and_projector(BuildState &state);
        void build_blocks(BuildState &state);
        void build_classification(BuildState &state);
        void configure_forcing_and_collision(BuildState &state);
        void attach_gpu(BuildState &state);
        void build_scalar_transport(BuildState &state);
        void validate_couplings(BuildState &state);
        void apply_couplings(BuildState &state);
        void project_boundaries(BuildState &state);
        void build_scalar_boundaries(BuildState &state);
        void setup_observers(BuildState &state);

        const Config &spec;
        cfg::View root;
        const IPhysicsModel &model;
        const preprocessing::PreprocessingResult &prep;
        SimulationAssembly &assembly;
        const std::string &output_dir;
        Observation &observations;
        const dynamics::NormalizedPhysics &physics;
        const core::Vector<core::real_t, 3> &body_force;
        SgsModel sgs;
    };

    extern template class MomentAssembler<core::lattice::D2Q9, dynamics::relaxation::NoSgs>;
    extern template class MomentAssembler<core::lattice::D2Q9, dynamics::SmagorinskySgs>;
    extern template class MomentAssembler<core::lattice::D2Q9, dynamics::WaleSgs>;
    extern template class MomentAssembler<core::lattice::D3Q19, dynamics::relaxation::NoSgs>;
    extern template class MomentAssembler<core::lattice::D3Q19, dynamics::SmagorinskySgs>;
    extern template class MomentAssembler<core::lattice::D3Q19, dynamics::WaleSgs>;
    extern template class MomentAssembler<core::lattice::D3Q27, dynamics::relaxation::NoSgs>;
    extern template class MomentAssembler<core::lattice::D3Q27, dynamics::SmagorinskySgs>;
    extern template class MomentAssembler<core::lattice::D3Q27, dynamics::WaleSgs>;
} // namespace opencal::pipeline
