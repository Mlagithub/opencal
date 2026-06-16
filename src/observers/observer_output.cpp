#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

namespace opencal::observers {

ObserverOutput::ObserverOutput(const std::string& output_dir)
    : output_dir_(output_dir)
{
    std::filesystem::create_directories(output_dir_);
}

void ObserverOutput::register_csv(const std::string& name,
                  const std::vector<std::string>& columns)
{
    channels_[name] = {name, "csv", columns};
    // Create CSV file with header
    std::string fname = output_dir_ + "/" + name + ".csv";
    std::ofstream out(fname);
    if (out.is_open()) {
        out << "Step";
        for (auto& c : columns) out << "," << c;
        out << "\n";
    }
}

void ObserverOutput::register_vti(const std::string& name) {
    channels_[name] = {name, "vti", {}};
}

void ObserverOutput::write_csv_row(const std::string& channel,
                   core::Index step,
                   const std::vector<core::real_t>& values)
{
    std::string fname = output_dir_ + "/" + channel + ".csv";
    std::ofstream out(fname, std::ios::app);
    if (!out.is_open()) return;
    out << step;
    for (auto v : values) out << "," << v;
    out << "\n";
}

bool ObserverOutput::write_vti_snapshot(const std::string& channel,
                        const domain::MacroView& macro,
                        core::Index step,
                        double dx, double dy, double dz,
                        const std::vector<domain::AnyFieldView>& fields)
{
    std::ostringstream fname;
    fname << output_dir_ << "/" << channel << "_step_"
          << std::setw(8) << std::setfill('0') << step;
    // MPI: append rank suffix so ranks don't overwrite each other
    auto& mpi = communication::MpiGuard::instance();
    if (mpi.enabled())
        fname << "_" << mpi.rank();
    fname << ".vti";

    io::VtkXmlWriter vti(fname.str(), macro, dx, dy, dz);
    for (const auto& field : fields) {
        vti.add_field(field);
    }
    vti.set_field_data("Step", step);
    return vti.write();
}

bool ObserverOutput::write_vti_snapshot(const std::string& channel,
                        const domain::MacroView& macro,
                        core::Index step,
                        const domain::ScalarView* temperature)
{
    std::vector<domain::AnyFieldView> fields;
    fields.push_back(domain::AnyFieldView(macro));
    if (temperature) {
        fields.push_back(domain::AnyFieldView(*temperature));
    }
    return write_vti_snapshot(channel, macro, step,
                              1.0, 1.0, 1.0, fields);
}

void ObserverOutput::write_manifest(core::Index Nx, core::Index Ny, core::Index Nz,
                    double Re, double tau)
{
    std::string fname = output_dir_ + "/metadata.yaml";
    std::ofstream out(fname);
    if (!out.is_open()) return;

    out << "# OpenCAL Observer Output Manifest\n"
        << "output_dir: \"" << output_dir_ << "\"\n"
        << "grid: [" << Nx << ", " << Ny << ", " << Nz << "]\n"
        << "Re: " << Re << "\n"
        << "tau: " << tau << "\n"
        << "channels:\n";
    for (auto& [name, ch] : channels_) {
        out << "  - name: \"" << name << "\"\n"
            << "    format: \"" << ch.ext << "\"\n";
        if (!ch.columns.empty()) {
            out << "    columns: [";
            for (size_t i = 0; i < ch.columns.size(); ++i) {
                if (i > 0) out << ", ";
                out << "\"" << ch.columns[i] << "\"";
            }
            out << "]\n";
        }
    }
}

bool ObserverOutput::write_vti_snapshot(const std::string& channel,
                        const SimulationAssembly& sim,
                        core::Index step,
                        double dx, double dy, double dz)
{
    if (sim.distributions.empty() || !sim.distributions[0].macro_view) {
        return false;
    }

    // Gather fields from all distributions
    std::vector<domain::AnyFieldView> fields;
    for (const auto& d : sim.distributions) {
        if (d.macro_view) {
            fields.push_back(domain::AnyFieldView(*d.macro_view));
        }
        for (const auto& [name, view] : d.scalar_views) {
            fields.push_back(domain::AnyFieldView(view));
        }
    }

    const auto& macro = *sim.distributions[0].macro_view;

    // Construct local vti filename
    std::ostringstream fname;
    fname << output_dir_ << "/" << channel << "_step_"
          << std::setw(8) << std::setfill('0') << step;

    auto& mpi = communication::MpiGuard::instance();
    if (sim.use_mpi && mpi.enabled()) {
        fname << "_" << mpi.rank();
    }
    fname << ".vti";

    io::VtkXmlWriter vti(fname.str(), macro, dx, dy, dz);
    for (const auto& field : fields) {
        vti.add_field(field);
    }
    vti.set_field_data("Step", step);

    // If MPI is enabled, set the global extent
    if (sim.use_mpi && mpi.enabled()) {
        // Find my block info
        const communication::MpiBlockInfo* my_block = nullptr;
        for (const auto& block : sim.mpi_blocks) {
            if (block.owner_rank == mpi.rank()) {
                my_block = &block;
                break;
            }
        }
        if (my_block) {
            int hx = my_block->halo_x;
            int hy = my_block->halo_y;
            int hz = my_block->halo_z;
            
            int hx_domain = sim.mpi_blocks.empty() ? 0 : sim.mpi_blocks[0].halo_x;
            int hy_domain = sim.mpi_blocks.empty() ? 0 : sim.mpi_blocks[0].halo_y;
            int hz_domain = sim.mpi_blocks.empty() ? 0 : sim.mpi_blocks[0].halo_z;

            vti.set_global_extent(
                static_cast<int>(my_block->global_offset_x) - hx,
                static_cast<int>(my_block->global_offset_y) - hy,
                static_cast<int>(my_block->global_offset_z) - hz,
                -hx_domain, static_cast<int>(sim.global_Nx) + hx_domain - 1,
                -hy_domain, static_cast<int>(sim.global_Ny) + hy_domain - 1,
                -hz_domain, static_cast<int>(sim.global_Nz) + hz_domain - 1
            );
        }
    }

    bool ok = vti.write();
    if (!ok) return false;

    // On Rank 0, write the PVTI manifest
    if (sim.use_mpi && mpi.enabled() && mpi.rank() == 0) {
        std::ostringstream pvti_name;
        pvti_name << output_dir_ << "/" << channel << "_step_"
                  << std::setw(8) << std::setfill('0') << step << ".pvti";

        int hx_domain = sim.mpi_blocks.empty() ? 0 : sim.mpi_blocks[0].halo_x;
        int hy_domain = sim.mpi_blocks.empty() ? 0 : sim.mpi_blocks[0].halo_y;
        int hz_domain = sim.mpi_blocks.empty() ? 0 : sim.mpi_blocks[0].halo_z;

        io::VtkPvtiWriter pvti(pvti_name.str(), 
                               -hx_domain, static_cast<int>(sim.global_Nx) + hx_domain - 1,
                               -hy_domain, static_cast<int>(sim.global_Ny) + hy_domain - 1,
                               -hz_domain, static_cast<int>(sim.global_Nz) + hz_domain - 1,
                               dx, dy, dz);

        // Add fields to declare arrays in the PVTI
        for (const auto& field : fields) {
            std::vector<bool> grouped(field.num_components(), false);
            for (int g = 0; g < field.num_vec_groups(); ++g) {
                auto vg = field.vec_group(g);
                pvti.add_vector(vg.name);
                grouped[vg.x_idx] = true;
                grouped[vg.y_idx] = true;
                if (vg.z_idx >= 0) grouped[vg.z_idx] = true;
            }
            for (int c = 0; c < field.num_components(); ++c) {
                if (grouped[c]) continue;
                pvti.add_scalar(field.name(c));
            }
        }

        // Add pieces — include ghost/halo layers so that the union of all
        // pieces exactly covers WholeExtent (required by VTK ImageData).
        // Adjacent pieces overlap by their halo width; ParaView renders the
        // last-listed piece on top.  With correct halo exchange the overlap
        // is harmless because the ghost data equals the neighbour's inner data.
        for (const auto& block : sim.mpi_blocks) {
            std::ostringstream piece_name;
            piece_name << channel << "_step_"
                       << std::setw(8) << std::setfill('0') << step
                       << "_" << block.owner_rank << ".vti";

            int hx = block.halo_x;
            int hy = block.halo_y;
            int hz = block.halo_z;

            int x0 = static_cast<int>(block.global_offset_x) - hx;
            int x1 = x0 + static_cast<int>(block.local_Nx) - 1;
            int y0 = static_cast<int>(block.global_offset_y) - hy;
            int y1 = y0 + static_cast<int>(block.local_Ny) - 1;
            int z0 = static_cast<int>(block.global_offset_z) - hz;
            int z1 = z0 + static_cast<int>(block.local_Nz) - 1;

            pvti.add_piece(piece_name.str(), x0, x1, y0, y1, z0, z1);
        }

        pvti.write();
    }

    return true;
}

} // namespace opencal::observers
