#include <OpenCAL/observers/observer_output.hpp>

#include <OpenCAL/pipeline/simulation_assembly.hpp>

namespace opencal::observers {

void write_run_manifest(const SimulationAssembly& sim,
                        const std::string& output_dir,
                        const std::string& channel)
{
    if (sim.blocks.empty())
        return;
    const auto& blk = sim.blocks.front();
    if (blk.distributions.empty() || !blk.distributions[0].macro_view)
        return;

    ObserverOutput out(output_dir);
    out.register_vti(channel);
    auto& mv = *blk.distributions[0].macro_view;
    // 分解运行的 manifest 记录全局网格，本地块尺寸只对单块有意义。
    if (sim.use_mpi) {
        out.write_manifest(sim.global_domain.Nx, sim.global_domain.Ny,
                           sim.global_domain.Nz);
    } else {
        out.write_manifest(mv.nx(), mv.ny(), mv.nz());
    }
}

} // namespace opencal::observers
