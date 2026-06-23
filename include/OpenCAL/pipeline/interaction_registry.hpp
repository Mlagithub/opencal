#pragma once
// ============================================================================
//  interaction_registry.hpp — couples distributions per CouplingSpec
// ============================================================================

#include <OpenCAL/pipeline/distribution_spec.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/dynamics/multiphase/shan_chen/pseudopotential_dynamics.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/boussinesq_coupling.hpp>
#include <OpenCAL/pipeline/sweeps.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/core/assert_policy.hpp>

#include <memory>
#include <string>

namespace opencal
{

    class InteractionRegistry
    {
    public:
        void apply(SimulationAssembly &sim,
                   const std::vector<CouplingSpec> &couplings);

    private:
        void register_pseudopotential(SimulationAssembly &sim,
                                      const CouplingSpec &spec);

        void register_boussinesq(SimulationAssembly &sim,
                                 const CouplingSpec &spec);

        void register_phasefield(SimulationAssembly &sim,
                                 const CouplingSpec &spec);
    };

} // namespace opencal
