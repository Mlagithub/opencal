#include <OpenCAL/OpenCAL.hpp>

int main(int argc, char* argv[]) {
    using namespace opencal;
    using Lattice = core::lattice::D2Q9;

    io::CliArgs args(argc, argv);
    if (args.help()) { args.print_help(); return 0; }

    try {
        paramweave::Parameter params;
        params.load(args.config_path());

        auto sim = Simulation<Lattice>::from_view(params.view(), "poiseuille_2d",
                                                   args.output_dir());
        auto& s = sim.spec();
        s.grid.per_x = true;

        double u_lbm = params.get_or<paramweave::PhysicsLatticevelocityKey>(0.01);
        double Re    = params.get<paramweave::PhysicsReKey>();
        double H     = static_cast<double>(s.grid.Ny - 2);
        s.physics.tau   = 3.0 * u_lbm * H / Re + 0.5;
        s.physics.omega = 1.0 / s.physics.tau;
        s.physics.need_force_field = true;

        OPENCAL_INFO("H=", H, " Re=", Re, " tau=", s.physics.tau);

        // Body-force BGK
        core::Vector<core::real_t, 2> body_force{1.0e-6, 0.0};
        sim.on_post_assemble([body_force](auto& asm_) {
            auto dyn = std::make_shared<dynamics::relaxation::BgkDynamics<Lattice>>(
                asm_.pdfs, asm_.macro, 1.0 / (3.0 * 0.05 * 98.0 / 100.0 + 0.5),
                body_force);
            asm_.dynamics = dyn;
        });

        // Line probe at domain center
        auto Nx = s.grid.Nx, Ny = s.grid.Ny;
        std::vector<core::Index> line;
        for (core::Index y = 1; y < Ny - 1; ++y) line.push_back(y * Nx + Nx / 2);

        sim.on_post_assemble([line](auto& asm_) {
            asm_.scheduler->add_periodic_observer(
                std::make_shared<observers::LineProbe>(asm_.macro, line, 2000,
                    "centerline_profile.csv"), 2000);
            asm_.scheduler->add_periodic_observer(
                std::make_shared<observers::MassFlowRate>(asm_.macro, *asm_.flag_field,
                    line, 0, 500, "mass_flow_rate.csv"), 500);
        });

        sim.run();
        return 0;
    } catch (const std::exception& e) {
        OPENCAL_ERROR(e.what());
        return 1;
    }
}
