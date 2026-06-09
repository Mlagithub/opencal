#include <OpenCAL/OpenCAL.hpp>

int main(int argc, char* argv[]) {
    using namespace opencal;
    using Lattice = core::lattice::D2Q9;

    io::CliArgs args(argc, argv);
    if (args.help()) { args.print_help(); return 0; }

    try {
        paramweave::Parameter params;
        params.load(args.config_path());
        auto sim = Simulation<Lattice>::from_yaml(params.view(), "taylor_green",
                                                   args.output_dir());
        // Override grid for fixed 128x128 periodic domain
        auto& s = sim.spec();
        s.grid.Nx = 128; s.grid.Ny = 128;
        s.grid.per_x = true; s.grid.per_y = true;
        sim.run();
        return 0;
    } catch (const std::exception& e) {
        OPENCAL_ERROR(e.what());
        return 1;
    }
}
