#include <OpenCAL/OpenCAL.hpp>

int main(int argc, char* argv[]) {
    using namespace opencal;
    using Lattice = core::lattice::D3Q19;

    io::CliArgs args(argc, argv);
    if (args.help()) { args.print_help(); return 0; }

    try {
        paramweave::Parameter params;
        params.load(args.config_path());

        auto sim = Simulation<Lattice>::from_view(params.view(), "cylinder_2d",
                                                   args.output_dir());
        auto& s = sim.spec();
        s.grid.per_z = true;

        float dx_val = static_cast<float>(params.get_or<paramweave::DomainDxKey>(0.005));
        double u_lbm = params.get_or<paramweave::PhysicsLatticevelocityKey>(0.05);
        double Re    = params.get<paramweave::PhysicsReKey>();
        s.physics.tau   = 3.0 * (u_lbm * 0.1 / dx_val / Re) + 0.5;
        s.physics.omega = 1.0 / s.physics.tau;
        OPENCAL_INFO("Re=", Re, " tau=", s.physics.tau);

        sim.on_post_assemble([u_lbm](auto& asm_) {
            auto cyl = std::vector<core::Index>(
                asm_.index_lists->solid_bounce_back().begin(),
                asm_.index_lists->solid_bounce_back().end());
            if (!cyl.empty()) {
                core::Vector<core::real_t, 3> flow_dir{1, 0, 0};
                core::real_t D = 0.1f, A = D * 0.1f;
                asm_.scheduler->add_periodic_observer(
                    std::make_shared<observers::ForceCoefficients<Lattice>>(
                        asm_.pdfs, cyl, 10, "force_coeffs.csv",
                        flow_dir, A, static_cast<core::real_t>(u_lbm)), 10);
            }
        });

        sim.run();
        return 0;
    } catch (const std::exception& e) {
        OPENCAL_ERROR(e.what());
        return 1;
    }
}
