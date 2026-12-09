#include <OpenCAL/observers/observer_output.hpp>

#include <OpenCAL/pipeline/simulation_assembly.hpp>

namespace opencal::observers {

void write_run_manifest(const SimulationAssembly& sim,
                        const std::string& output_dir,
                        const std::string& channel)
{
    if (sim.distributions.empty() || !sim.distributions[0].macro_view)
        return;

    ObserverOutput out(output_dir);
    out.register_vti(channel);
    auto& mv = *sim.distributions[0].macro_view;
    out.write_manifest(mv.nx(), mv.ny(), mv.nz());
}

} // namespace opencal::observers
