#include <OpenCAL/OpenCAL.hpp>

int main(int argc, char* argv[]) {
    using namespace opencal;
    using Lattice = core::lattice::D2Q9;

    io::CliArgs args(argc, argv);
    if (args.help()) { args.print_help(); return 0; }

    try {
        paramweave::Parameter params;
        params.load(args.config_path());

        auto sim = Simulation<Lattice>::from_view(params.view(), "cylinder_2d_ibb",
                                                   args.output_dir());
        auto& s = sim.spec();

        double u_lbm = params.get_or<paramweave::PhysicsLatticevelocityKey>(0.05);
        double Re    = params.get<paramweave::PhysicsReKey>();
        double D     = 40.0;
        s.physics.tau   = 3.0 * (u_lbm * D / Re) + 0.5;
        s.physics.omega = 1.0 / s.physics.tau;
        OPENCAL_INFO("Re=", Re, " D=", D, " tau=", s.physics.tau);

        sim.on_post_assemble([u_lbm, D, Nx=s.grid.Nx, Ny=s.grid.Ny, Nz=s.grid.Nz,
                              dx=s.grid.dx, dm=s.grid.domain_min](auto& asm_) {
            // Link detection for curved cylinder wall
            auto zone_view = asm_.flag_field ? nullptr : nullptr; // use flag field from assembly
            // Find cylinder indicator from stored zones
            std::shared_ptr<preprocessing::IGeometryIndicator> cyl_ind;
            // Manual: create CylinderIndicator for IBB
            cyl_ind = std::make_shared<preprocessing::CylinderIndicator>(
                core::Vector<float,3>{50.f, 50.f, 0.f}, 20.f, 2, 0.f);

            preprocessing::LinkDetector<Lattice> detector(
                *asm_.flag_field, *cyl_ind, Nx, Ny, Nz, dm, dx);
            auto cut_links = detector.detect();
            auto links_by_wall = preprocessing::LinkDetector<Lattice>::by_wall(cut_links);
            if (!links_by_wall.empty())
                asm_.scheduler->add_boundary_sweep(
                    std::make_shared<pipeline::BoundarySweep>(
                        std::make_shared<boundaries::wall::InterpolatedBB<Lattice>>(
                            asm_.pdfs, links_by_wall)));

            // Force coefficients
            auto cyl_nodes = std::vector<core::Index>(
                asm_.index_lists->get_nodes(core::NodeFlag::SOLID_CURVED).begin(),
                asm_.index_lists->get_nodes(core::NodeFlag::SOLID_CURVED).end());
            if (!cyl_nodes.empty()) {
                core::Vector<core::real_t, 2> fd{1,0};
                asm_.scheduler->add_periodic_observer(
                    std::make_shared<observers::ForceCoefficients<Lattice>>(
                        asm_.pdfs, cyl_nodes, 50, "force_coeffs_ibb.csv",
                        fd, static_cast<core::real_t>(D), static_cast<core::real_t>(u_lbm)), 50);
            }
        });

        sim.run();
        return 0;
    } catch (const std::exception& e) {
        OPENCAL_ERROR(e.what());
        return 1;
    }
}
