#include <OpenCAL/OpenCAL.hpp>

#include <random>
#include <cmath>

int main(int argc, char* argv[]) {
    using namespace opencal;
    using FL = core::lattice::D2Q9;
    using TL = core::lattice::D2Q5;

    io::CliArgs args(argc, argv);
    if (args.help()) { args.print_help(); return 0; }

    try {
        paramweave::Parameter params;
        params.load(args.config_path());

        auto sim = Simulation<FL>::from_view(params.view(), "rayleigh_benard",
                                              args.output_dir());
        auto& s = sim.spec();
        s.grid.per_x = true;
        s.physics.need_force_field = true;

        double Ra     = params.get<paramweave::PhysicsRaKey>();
        double Pr     = params.get<paramweave::PhysicsPrKey>();
        double T_hot  = params.get_or<paramweave::PhysicsTHotKey>(1.0);
        double T_cold = params.get_or<paramweave::PhysicsTColdKey>(0.0);
        double dT     = T_hot - T_cold;
        double H_lb   = static_cast<double>(s.grid.Ny);

        s.physics.tau   = 0.55;
        s.physics.omega = 1.0 / 0.55;
        double nu    = FL::cs_sq * (0.55 - 0.5);
        double tau_T = 0.5 + (0.55 - 0.5) / Pr;
        double alpha = TL::cs_sq * (tau_T - 0.5);
        double g_beta = Ra * nu * alpha / (dT * H_lb * H_lb * H_lb);
        double T_ref  = 0.5 * (T_hot + T_cold);

        OPENCAL_INFO("Ra=", Ra, " Pr=", Pr, " tau_T=", tau_T, " g_beta=", g_beta);

        sim.on_post_assemble([=, Nx=s.grid.Nx, Ny=s.grid.Ny, num=s.grid.num_nodes()](auto& asm_) {
            // Thermal lattice fields
            auto g_storage = std::make_shared<domain::FieldStorage>(num, 2 * TL::Q);
            auto g_pdfs = domain::PdfView<TL>(*g_storage, Nx, Ny, 1, true, false, false);
            auto t_storage = std::make_shared<domain::FieldStorage>(num, 1, T_ref);
            auto temperature = domain::ScalarView(*t_storage);

            // Fluid dynamics
            auto fluid_dyn = std::make_shared<dynamics::relaxation::BgkDynamics<FL>>(
                asm_.pdfs, asm_.macro, 1.0 / 0.55);
            asm_.dynamics = fluid_dyn;

            // Thermal dynamics
            auto therm_dyn = std::make_shared<dynamics::thermal::ThermalBgkDynamics<TL, FL>>(
                g_pdfs, temperature, asm_.macro, 1.0 / tau_T);

            // Thermal BCs: bottom (hot), top (cold)
            std::vector<core::Index> bottom, top;
            auto solid = asm_.index_lists->solid_bounce_back();
            for (core::Index idx : solid) {
                core::Index x, y;
                domain::index_to_coord(idx, Nx, x, y);
                if (y == 0) bottom.push_back(idx);
                else top.push_back(idx);
            }
            asm_.scheduler->add_boundary_sweep(
                std::make_shared<pipeline::BoundarySweep>(
                    std::make_shared<dynamics::thermal::ThermalDirichletBC<TL>>(
                        g_pdfs, temperature, *asm_.flag_field,
                        std::span<const core::Index>(bottom), T_hot)));
            asm_.scheduler->add_boundary_sweep(
                std::make_shared<pipeline::BoundarySweep>(
                    std::make_shared<dynamics::thermal::ThermalDirichletBC<TL>>(
                        g_pdfs, temperature, *asm_.flag_field,
                        std::span<const core::Index>(top), T_cold)));

            // Thermal collision on fluid nodes
            auto fluid_nodes = std::vector<core::Index>(
                asm_.index_lists->fluid().begin(), asm_.index_lists->fluid().end());
            asm_.scheduler->add_post_collision_sweep(
                std::make_shared<pipeline::DynamicsSweep>(
                    *therm_dyn, std::span<const core::Index>(fluid_nodes)));

            // Boussinesq force
            auto buoyancy = std::make_shared<dynamics::force::BoussinesqForce>(
                temperature, *asm_.force_field,
                std::span<const core::Index>(fluid_nodes),
                static_cast<core::real_t>(g_beta), static_cast<core::real_t>(T_ref), 1);
            asm_.scheduler->add_pre_collision_sweep(buoyancy);

            // Thermal initialization
            std::mt19937 rng(42);
            std::uniform_real_distribution<double> dist(-0.001, 0.001);
            for (core::Index iy = 0; iy < Ny; ++iy) {
                double y_frac = static_cast<double>(iy) / (Ny - 1.0);
                double T_init = T_cold + dT * (1.0 - y_frac);
                for (core::Index ix = 0; ix < Nx; ++ix) {
                    core::Index idx = iy * Nx + ix;
                    temperature.value(idx) = static_cast<core::real_t>(T_init + dist(rng));
                    for (int q = 0; q < TL::Q; ++q)
                        g_pdfs.f(idx, q, 0) = g_pdfs.f(idx, q, 1) =
                            dynamics::thermal::compute_geq<TL>(
                                q, static_cast<core::real_t>(T_init), {0,0});
                }
            }
        });

        sim.on_step([=, Nx=s.grid.Nx, Ny=s.grid.Ny, num=s.grid.num_nodes()]
                    (auto step, auto& macro, auto&) {
            double Nu = 1.0 + H_lb / (alpha * dT) * [&]{
                double conv_flux = 0, n = 0;
                for (core::Index iy = 1; iy < Ny - 1; ++iy)
                    for (core::Index ix = 0; ix < Nx; ++ix) {
                        core::Index idx = iy * Nx + ix;
                        double y_frac = static_cast<double>(iy) / (Ny - 1.0);
                        double T_mean = T_cold + dT * (1.0 - y_frac);
                        conv_flux += macro.uy(idx) * (/*T*/ 0.5*(T_hot+T_cold) - T_mean);
                        n += 1.0;
                    }
                return n > 0 ? conv_flux / n : 0.0;
            }();
            double ek = 0, max_u2 = 0;
            for (core::Index i = 0; i < num; ++i) {
                double u2 = macro.ux(i)*macro.ux(i) + macro.uy(i)*macro.uy(i);
                ek += 0.5 * macro.rho(i) * u2;
                if (u2 > max_u2) max_u2 = u2;
            }
            OPENCAL_INFO("Step ", static_cast<long long>(step),
                         " KE=", ek, " |u|max=", std::sqrt(max_u2), " Nu=", Nu);
        });

        sim.run();
        return 0;
    } catch (const std::exception& e) {
        OPENCAL_ERROR(e.what());
        return 1;
    }
}
