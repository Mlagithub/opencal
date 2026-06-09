#include <OpenCAL/OpenCAL.hpp>

int main(int argc, char* argv[]) {
    using namespace opencal;
    using Lattice = core::lattice::D3Q19;

    io::CliArgs args(argc, argv);
    if (args.help()) { args.print_help(); return 0; }

    try {
        paramweave::Parameter params;
        params.load(args.config_path());
        auto sim = Simulation<Lattice>::from_yaml(params.view(), "cylinder_3d_turb",
                                                   args.output_dir());
        sim.run();
        return 0;
    } catch (const std::exception& e) {
        OPENCAL_ERROR(e.what());
        return 1;
    }
}
