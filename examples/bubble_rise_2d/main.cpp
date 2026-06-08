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

        auto sim = Simulation<Lattice>::from_view(params.view(), "bubble_rise_2d",
                                                   args.output_dir());
        auto& s = sim.spec();
        s.physics.tau     = 0.8;
        s.physics.omega   = 1.0 / 0.8;
        s.physics.need_force_field = true;

        double G = -5.0, gravity = -5e-6;
        double rho_liquid = 1.8, rho_vapor = 0.2;
        double T_ref = 0.5 * (rho_liquid + rho_vapor);

        OPENCAL_INFO("tau=0.8 G=", G, " g=", gravity);

        sim.on_post_assemble([=, Nx=s.grid.Nx, Ny=s.grid.Ny](auto& asm_) {
            auto& pdfs = asm_.pdfs; auto& macro = asm_.macro;
            auto bgk = std::make_shared<dynamics::relaxation::BgkDynamics<Lattice>>(
                pdfs, macro, 1.0 / 0.8);
            dynamics::multiphase::ShanChenEOS sc_eos(1.0);
            auto sc = std::make_shared<dynamics::multiphase::ShanChenDynamics<
                Lattice, dynamics::multiphase::ShanChenEOS>>(
                pdfs, macro, *asm_.flag_field, *bgk, sc_eos, G);
            sc->set_gravity(static_cast<core::real_t>(gravity), 1);
            core::real_t psi_l = sc_eos.psi(static_cast<core::real_t>(rho_liquid));
            core::real_t psi_v = sc_eos.psi(static_cast<core::real_t>(rho_vapor));
            sc->set_wall_psi(0.5 * (psi_l + psi_v));
            asm_.dynamics = sc;

            // Bubble initialization
            int bcx = Nx / 2, bcy = Ny / 5;
            double br = Ny / 10.0, W = 3.0;
            for (core::Index iy = 0; iy < Ny; ++iy)
                for (core::Index ix = 0; ix < Nx; ++ix) {
                    core::Index idx = iy * Nx + ix;
                    double dx_v = static_cast<double>(static_cast<int>(ix) - bcx);
                    double dy_v = static_cast<double>(static_cast<int>(iy) - bcy);
                    double dist = std::sqrt(dx_v*dx_v + dy_v*dy_v) - br;
                    double smooth = 0.5 * (1.0 + std::tanh(dist / W));
                    core::real_t rho_init = static_cast<core::real_t>(
                        rho_vapor + (rho_liquid - rho_vapor) * smooth);
                    for (int q = 0; q < Lattice::Q; ++q)
                        pdfs.f(idx, q, 0) = pdfs.f(idx, q, 1) =
                            dynamics::compute_feq<Lattice>(q, rho_init,
                                core::Vector<core::real_t, 2>{0,0});
                    macro.rho(idx) = rho_init;
                }
        });

        sim.on_step([=, Nx=s.grid.Nx, Ny=s.grid.Ny, num_nodes=s.grid.num_nodes()]
                    (auto step, auto& macro, auto&) {
            double cy_sum = 0, mass_sum = 0;
            for (core::Index iy = 0; iy < Ny; ++iy)
                for (core::Index ix = 0; ix < Nx; ++ix) {
                    core::Index idx = iy * Nx + ix;
                    if (macro.rho(idx) < T_ref) {
                        double md = T_ref - macro.rho(idx);
                        cy_sum += static_cast<double>(iy) * md;
                        mass_sum += md;
                    }
                }
            double bubble_y = mass_sum > 0 ? cy_sum / mass_sum : 0;
            double ek = 0;
            for (core::Index i = 0; i < num_nodes; ++i)
                ek += 0.5 * macro.rho(i) * (macro.ux(i)*macro.ux(i) + macro.uy(i)*macro.uy(i));
            OPENCAL_INFO("Step ", static_cast<long long>(step),
                         " KE=", ek, " bubble_y=", bubble_y);
        });

        sim.run();
        return 0;
    } catch (const std::exception& e) {
        OPENCAL_ERROR(e.what());
        return 1;
    }
}
