#include <OpenCAL/OpenCAL.hpp>

int main(int argc, char* argv[]) {
    using namespace opencal;
    using Lattice = core::lattice::D3Q19;

    io::CliArgs args(argc, argv);
    if (args.help()) { args.print_help(); return 0; }

    try {
        paramweave::Parameter params;
        params.load(args.config_path());

        auto sim = Simulation<Lattice>::from_view(params.view(), "cylinder_3d_turb",
                                                   args.output_dir());
        auto& s = sim.spec();
        s.grid.per_z = true;

        float dx_val = static_cast<float>(params.get_or<paramweave::DomainDxKey>(0.02));
        double u_lbm  = params.get_or<paramweave::PhysicsLatticevelocityKey>(0.05);
        double Re     = params.get<paramweave::PhysicsReKey>();
        double D_phys = params.get_or<paramweave::PhysicsL0Key>(0.1);
        double D_lb   = D_phys / dx_val;
        s.physics.tau   = 3.0 * (u_lbm * D_lb / Re) + 0.5;
        s.physics.omega = 1.0 / s.physics.tau;
        OPENCAL_INFO("Re=", Re, " D_lb=", D_lb, " tau=", s.physics.tau);

        sim.on_post_assemble([=, Nz=s.grid.Nz](auto& asm_) {
            auto& pdfs = asm_.pdfs; auto& macro = asm_.macro;
            dynamics::sgs::SmagorinskySgs smag(0.12);
            auto sgs_dyn = std::make_shared<dynamics::sgs::SgsDecorator<Lattice,
                dynamics::sgs::SmagorinskySgs>>(pdfs, macro, 3.0*(u_lbm*D_lb/Re)+0.5, smag);
            asm_.dynamics = sgs_dyn;
            auto cyl = std::vector<core::Index>(
                asm_.index_lists->solid_bounce_back().begin(),
                asm_.index_lists->solid_bounce_back().end());
            if (!cyl.empty()) {
                core::Vector<core::real_t, 3> fd{1,0,0};
                core::real_t A = static_cast<core::real_t>(D_phys * Nz * dx_val);
                asm_.scheduler->add_periodic_observer(
                    std::make_shared<observers::ForceCoefficients<Lattice>>(
                        pdfs, cyl, 10, "force_coeffs.csv", fd, A, static_cast<core::real_t>(u_lbm)), 10);
            }
            asm_.scheduler->add_periodic_observer(
                std::make_shared<observers::StrouhalNumber>(
                    static_cast<core::real_t>(D_lb), static_cast<core::real_t>(u_lbm),
                    10, "strouhal.csv", 500), 10);
            asm_.scheduler->add_periodic_observer(
                std::make_shared<observers::TimeAveragedField>(
                    macro, 100, 20000, "rans_stats.csv", ""), 100);
        });

        sim.run();
        return 0;
    } catch (const std::exception& e) {
        OPENCAL_ERROR(e.what());
        return 1;
    }
}
