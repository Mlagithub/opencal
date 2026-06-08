#include <OpenCAL/OpenCAL.hpp>

#include <cmath>

int main(int argc, char* argv[]) {
    using namespace opencal;
    using Lattice = core::lattice::D2Q9;

    io::CliArgs args(argc, argv);
    if (args.help()) { args.print_help(); return 0; }

    try {
        paramweave::Parameter params;
        params.load(args.config_path());

        // Taylor-Green uses a fixed 128x128 periodic domain — set grid explicitly
        auto sim = Simulation<Lattice>::from_view(params.view(), "taylor_green",
                                                   args.output_dir());
        auto& s = sim.spec();
        s.grid.Nx = 128; s.grid.Ny = 128; s.grid.Nz = 1;
        s.grid.per_x = true; s.grid.per_y = true;

        double u0 = 0.05;
        double Re = params.get_or<paramweave::PhysicsReKey>(100.0);
        double k  = 2.0 * 3.141592653589793 / 128.0;
        double nu = u0 / (Re * k);
        s.physics.tau   = 3.0 * nu + 0.5;
        s.physics.omega = 1.0 / s.physics.tau;
        OPENCAL_INFO("Re=", Re, " tau=", s.physics.tau, " nu=", nu);

        // Choose collision model via CLI args
        int model = 0;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--trt") model = 1;
            if (a == "--mrt") model = 2;
        }

        // Observers
        sim.add_observer(ComponentSpec::kinetic_energy(50, "kinetic_energy.csv"));
        sim.add_observer(ComponentSpec::enstrophy(50, "enstrophy.csv"));

        // Taylor-Green initial condition
        sim.on_post_assemble([u0, Nx=s.grid.Nx, Ny=s.grid.Ny](auto& asm_) {
            for (core::Index y = 0; y < Ny; ++y)
                for (core::Index x = 0; x < Nx; ++x) {
                    core::Index idx = y * Nx + x;
                    core::real_t rx = 2.0 * 3.141592653589793 * static_cast<core::real_t>(x) / Nx;
                    core::real_t ry = 2.0 * 3.141592653589793 * static_cast<core::real_t>(y) / Ny;
                    core::real_t ux =  u0 * std::sin(rx) * std::cos(ry);
                    core::real_t uy = -u0 * std::cos(rx) * std::sin(ry);
                    core::Vector<core::real_t, 2> u{ux, uy};
                    for (int q = 0; q < Lattice::Q; ++q) {
                        auto feq = dynamics::compute_feq<Lattice>(q, 1.0, u);
                        asm_.pdfs.f(idx, q, 0) = feq;
                        asm_.pdfs.f(idx, q, 1) = feq;
                    }
                }
        });

        sim.run();
        return 0;
    } catch (const std::exception& e) {
        OPENCAL_ERROR(e.what());
        return 1;
    }
}
