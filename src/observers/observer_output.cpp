#include <OpenCAL/observers/observer_output.hpp>

#include <optional>
#include <unordered_map>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/domain/block.hpp>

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
                        const domain::MacroFieldView& macro,
                        core::Index step,
                        double dx, double dy, double dz,
                        const std::vector<domain::AnyFieldView>& fields,
                        int index_width)
{
    std::ostringstream fname;
    fname << output_dir_ << "/" << channel << "_step_"
          << std::setw(index_width) << std::setfill('0') << step;
    // MPI: append rank suffix so ranks don't overwrite each other
    auto& mpi = communication::MpiGuard::instance();
    if (mpi.enabled())
        fname << "_" << mpi.rank();
    fname << ".vti";

    io::VtkXmlWriter vti(fname.str(), macro.field(),
                         macro.nx(), macro.ny(), macro.nz(),
                         dx, dy, dz);
    for (const auto& field : fields) {
        vti.add_field(field);
    }
    vti.set_field_data("Step", step);
    return vti.write();
}

bool ObserverOutput::write_vti_snapshot(const std::string& channel,
                        const domain::MacroFieldView& macro,
                        core::Index step,
                        const domain::AnyFieldView* extra)
{
    std::vector<domain::AnyFieldView> fields;
    fields.push_back(macro.field());
    if (extra) {
        fields.push_back(*extra);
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

namespace {

/// 一个块的一组待写字段。
struct FieldEntry {
    domain::AnyFieldView view;
    std::string prefix;
};

/// 一个 rank 持有多个块时，piece 文件名必须带块号，否则同 rank 的块互相覆盖。
bool multi_block_output(const SimulationAssembly& sim)
{
    std::unordered_map<int, int> per_rank;
    for (const auto& b : sim.mpi_blocks)
        ++per_rank[b.owner_rank];
    for (const auto& [rank, count] : per_rank)
        if (count > 1)
            return true;
    return false;
}

std::string piece_file_name(const std::string& channel, core::Index step,
                            int index_width, int rank, core::Index block_id,
                            bool multi)
{
    std::ostringstream name;
    name << channel << "_step_" << std::setw(index_width) << std::setfill('0')
         << step << "_" << rank;
    if (multi)
        name << "_b" << block_id;
    name << ".vti";
    return name.str();
}

} // namespace

bool ObserverOutput::write_vti_snapshot(const std::string& channel,
                        const SimulationAssembly& sim,
                        core::Index step,
                        double dx, double dy, double dz,
                        int index_width)
{
    auto& mpi = communication::MpiGuard::instance();
    const bool distributed = sim.use_mpi && mpi.enabled();
    const bool multi = distributed && multi_block_output(sim);

    std::vector<FieldEntry> first_fields;
    bool wrote_any = false;

    // 每块写一个 piece：本地数组只属于一块，合成一份会在块边界上把不同块的
    // 数据混在一起。
    for (std::size_t bi = 0; bi < sim.blocks.size(); ++bi)
    {
        const auto& blk = sim.blocks[bi];
        auto macro = blk.distributions.empty()
                         ? std::nullopt
                         : blk.distributions[0].macro_field();
        if (!macro)
            continue;

        // Gather fields from all distributions of this block
        std::vector<FieldEntry> fields;
        bool is_first = true;
        for (const auto& d : blk.distributions) {
            if (auto mf = d.macro_field()) {
                std::string prefix = is_first ? "" : (d.name + "_");
                fields.push_back({mf->field(), prefix});
                is_first = false;
            }
            for (const auto& [name, view] : d.scalar_views) {
                fields.push_back({domain::AnyFieldView(view), ""});
            }
        }
        if (first_fields.empty())
            first_fields = fields;

        // Construct local vti filename
        std::ostringstream fname;
        fname << output_dir_ << "/" << channel << "_step_"
              << std::setw(index_width) << std::setfill('0') << step;
        if (distributed)
            fname << "_" << mpi.rank();
        if (multi)
            fname << "_b" << blk.block_id();
        fname << ".vti";

        io::VtkXmlWriter vti(fname.str(), macro->field(),
                             macro->nx(), macro->ny(), macro->nz(),
                             dx, dy, dz);
        for (const auto& f : fields) {
            vti.add_field(f.view, f.prefix);
        }
        vti.set_field_data("Step", step);

        // If MPI is enabled, set the global extent of this block
        if (distributed && blk.distributed) {
            auto b = blk.info.block.global_bounds();
            const auto& g0 = sim.mpi_blocks.empty() ? blk.info.block : sim.mpi_blocks[0].block;
            int hx_d = g0.halo_x(), hy_d = g0.halo_y(), hz_d = g0.halo_z();
            vti.set_global_extent(
                b.x0, b.y0, b.z0,
                -hx_d, static_cast<int>(sim.global_domain.Nx) + hx_d - 1,
                -hy_d, static_cast<int>(sim.global_domain.Ny) + hy_d - 1,
                -hz_d, static_cast<int>(sim.global_domain.Nz) + hz_d - 1
            );
        }

        if (!vti.write())
            return false;
        wrote_any = true;
    }

    // On Rank 0, write the PVTI manifest
    if (distributed && mpi.rank() == 0 && wrote_any) {
        std::ostringstream pvti_name;
        pvti_name << output_dir_ << "/" << channel << "_step_"
                  << std::setw(index_width) << std::setfill('0') << step << ".pvti";

        const auto& bd0 = sim.mpi_blocks.empty() ? sim.blocks.front().info.block
                                                 : sim.mpi_blocks[0].block;
        int hx_domain = bd0.halo_x();
        int hy_domain = bd0.halo_y();
        int hz_domain = bd0.halo_z();

        io::VtkPvtiWriter pvti(pvti_name.str(),
                               -hx_domain, static_cast<int>(sim.global_domain.Nx) + hx_domain - 1,
                               -hy_domain, static_cast<int>(sim.global_domain.Ny) + hy_domain - 1,
                               -hz_domain, static_cast<int>(sim.global_domain.Nz) + hz_domain - 1,
                               dx, dy, dz);

        // Add fields to declare arrays in the PVTI
        for (const auto& f : first_fields) {
            std::vector<bool> grouped(f.view.num_components(), false);
            for (int g = 0; g < f.view.num_vec_groups(); ++g) {
                auto vg = f.view.vec_group(g);
                pvti.add_vector(f.prefix + vg.name);
                grouped[vg.x_idx] = true;
                grouped[vg.y_idx] = true;
                if (vg.z_idx >= 0) grouped[vg.z_idx] = true;
            }
            for (int c = 0; c < f.view.num_components(); ++c) {
                if (grouped[c]) continue;
                pvti.add_scalar(f.prefix + f.view.name(c));
            }
        }

        // Add pieces — include ghost/halo layers so that the union of all
        // pieces exactly covers WholeExtent (required by VTK ImageData).
        // Adjacent pieces overlap by their halo width; ParaView renders the
        // last-listed piece on top.  With correct halo exchange the overlap
        // is harmless because the ghost data equals the neighbour's inner data.
        for (const auto& block : sim.mpi_blocks) {
            const auto name = piece_file_name(channel, step, index_width,
                                              block.owner_rank, block.block_id(),
                                              multi);
            auto b = block.block.global_bounds();
            pvti.add_piece(name, b.x0, b.x1, b.y0, b.y1, b.z0, b.z1);
        }

        pvti.write();
    }

    return wrote_any;
}

} // namespace opencal::observers
