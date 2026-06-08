#include <OpenCAL/OpenCAL.hpp>

int main(int argc, char* argv[]) {
    using namespace opencal;
    using Lattice = core::lattice::D2Q9;

    io::CliArgs args(argc, argv);
    if (args.help()) { args.print_help(); return 0; }

    try {
        // 1. Load config + build simulation
        paramweave::Parameter params;
        params.load(args.config_path());
        auto sim = Simulation<Lattice>::from_view(params.view(), "cavity_2d",
                                                   args.output_dir());

        // 2. Position-dependent observer
        auto& g = sim.spec().grid;
        sim.add_observer(ComponentSpec::point_probe(
            (g.Ny / 2) * g.Nx + (g.Nx / 2), 10, "center_probe.csv"));

        // 3. Run
        sim.run();
        return 0;
    } catch (const std::exception& e) {
        OPENCAL_ERROR(e.what());
        return 1;
    }
}
