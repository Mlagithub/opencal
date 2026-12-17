#include <OpenCAL/observers/observer_output.hpp>

#include <memory>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/domain/block.hpp>

namespace opencal::observers {

namespace {

/// 与 VtkXmlWriter::set_field_data 相同的数值格式，Step 元数据逐字节不变。
void set_step_field_data(io::VtkImageSnapshot& snapshot, core::Index step)
{
    std::ostringstream oss;
    oss << std::setprecision(12) << step;
    snapshot.field_data["Step"] = oss.str();
}

/// 把字段的分量拷进快照：向量组成为三分量数组，其余组件成为标量。
/// 分组规则与 VtkXmlWriter::add_field 相同，同步路径与后台路径因此产出
/// 同一组 DataArray。
void append_field_arrays(std::vector<io::VtkArrayData>& arrays,
                         const domain::AnyFieldView& field,
                         const std::string& prefix)
{
    const core::Index nodes = field.num_nodes();
    std::vector<bool> grouped(
        static_cast<std::size_t>(field.num_components()), false);

    for (int g = 0; g < field.num_vec_groups(); ++g) {
        const domain::VecGroupInfo vg = field.vec_group(g);
        io::VtkArrayData array;
        array.name = prefix + vg.name;
        array.components = 3;
        array.vector = true;
        array.values.resize(static_cast<std::size_t>(nodes) * 3);
        const core::real_t* ux = field.data(vg.x_idx);
        const core::real_t* uy = field.data(vg.y_idx);
        const core::real_t* uz = (vg.z_idx >= 0) ? field.data(vg.z_idx)
                                                 : nullptr;
        for (core::Index i = 0; i < nodes; ++i) {
            array.values[i * 3 + 0] = ux[i];
            array.values[i * 3 + 1] = uy[i];
            array.values[i * 3 + 2] = uz ? uz[i] : core::real_t(0);
        }
        grouped[static_cast<std::size_t>(vg.x_idx)] = true;
        grouped[static_cast<std::size_t>(vg.y_idx)] = true;
        if (vg.z_idx >= 0)
            grouped[static_cast<std::size_t>(vg.z_idx)] = true;
        arrays.push_back(std::move(array));
    }

    for (int c = 0; c < field.num_components(); ++c) {
        if (grouped[static_cast<std::size_t>(c)])
            continue;
        io::VtkArrayData array;
        array.name = prefix + field.name(c);
        array.components = 1;
        array.vector = false;
        const core::real_t* src = field.data(c);
        array.values.assign(src, src + nodes);
        arrays.push_back(std::move(array));
    }
}

/// 交付一份快照：有队列就交给队列（阈值与线程数由队列决定），否则就地写。
///
/// 快照是本次运行的正式输出，写失败一律按致命处理：同步路径直接抛出，异步
/// 路径的异常由队列记账、drain() 带步号报错并让运行失败。两条路径都不能把
/// write() 的返回值丢掉。
void deliver_snapshot(io::AsyncExportQueue* queue, core::Index step,
                      std::shared_ptr<io::VtkImageSnapshot> snapshot)
{
    if (queue == nullptr) {
        if (!snapshot->write())
            // write() 已经打印了带路径的 ERROR，这里只负责让运行失败。
            throw std::runtime_error("VTI snapshot write failed: " +
                                     snapshot->filepath);
        return;
    }
    queue->submit(step, snapshot->staged_bytes(), "snapshot",
                  [snapshot]() {
                      if (!snapshot->write())
                          // 抛给队列：drain() 会带步号报错并让运行失败。
                          throw std::runtime_error(
                              "VTI snapshot write failed: " +
                              snapshot->filepath);
                  });
}

} // namespace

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

    auto snapshot = std::make_shared<io::VtkImageSnapshot>();
    snapshot->filepath = fname.str();
    snapshot->nx = macro.nx();
    snapshot->ny = macro.ny();
    snapshot->nz = macro.nz();
    snapshot->dx = dx;
    snapshot->dy = dy;
    snapshot->dz = dz;
    snapshot->gnx_max = static_cast<int>(macro.nx()) - 1;
    snapshot->gny_max = static_cast<int>(macro.ny()) - 1;
    snapshot->gnz_max = static_cast<int>(macro.nz()) - 1;
    for (const auto& field : fields)
        append_field_arrays(snapshot->arrays, field, "");
    set_step_field_data(*snapshot, step);

    deliver_snapshot(queue_, step, std::move(snapshot));
    // 同步路径失败会在这里抛出，因此走到这行就表示已写成或已入队。
    return true;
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

        // 主线程只做 staging：字段拷进快照后，编码与落盘由队列线程完成。
        auto snapshot = std::make_shared<io::VtkImageSnapshot>();
        snapshot->filepath = fname.str();
        snapshot->nx = macro->nx();
        snapshot->ny = macro->ny();
        snapshot->nz = macro->nz();
        snapshot->dx = dx;
        snapshot->dy = dy;
        snapshot->dz = dz;
        snapshot->gnx_max = static_cast<int>(macro->nx()) - 1;
        snapshot->gny_max = static_cast<int>(macro->ny()) - 1;
        snapshot->gnz_max = static_cast<int>(macro->nz()) - 1;
        for (const auto& f : fields)
            append_field_arrays(snapshot->arrays, f.view, f.prefix);
        set_step_field_data(*snapshot, step);

        // If MPI is enabled, set the global extent of this block
        if (distributed && blk.distributed) {
            auto b = blk.info.block.global_bounds();
            const auto& g0 = sim.mpi_blocks.empty() ? blk.info.block : sim.mpi_blocks[0].block;
            int hx_d = g0.halo_x(), hy_d = g0.halo_y(), hz_d = g0.halo_z();
            snapshot->ox = b.x0;
            snapshot->oy = b.y0;
            snapshot->oz = b.z0;
            snapshot->gnx_min = -hx_d;
            snapshot->gnx_max = static_cast<int>(sim.global_domain.Nx) + hx_d - 1;
            snapshot->gny_min = -hy_d;
            snapshot->gny_max = static_cast<int>(sim.global_domain.Ny) + hy_d - 1;
            snapshot->gnz_min = -hz_d;
            snapshot->gnz_max = static_cast<int>(sim.global_domain.Nz) + hz_d - 1;
        }

        deliver_snapshot(queue_ != nullptr ? queue_ : sim.io_queue.get(), step,
                         std::move(snapshot));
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

        // 清单与 piece 走同一条交付路径：piece 在写盘队列里时，清单若在主线程
        // 直接写，就会先于本 rank 的数据可见。跨 rank 的可见性仍依赖最终的
        // drain，属于已知限制（barrier 不能替代队列顺序）。
        const std::string body = pvti.render();
        const std::string path = pvti_name.str();
        auto* queue = queue_ != nullptr ? queue_ : sim.io_queue.get();
        if (queue == nullptr) {
            if (!io::write_text_file(path, body))
                throw std::runtime_error("PVTI manifest write failed: " + path);
        } else {
            queue->submit_ordered(step, body.size(), "pvti",
                                  [path, body]() {
                                      if (!io::write_text_file(path, body))
                                          throw std::runtime_error(
                                              "PVTI manifest write failed: " +
                                              path);
                                  });
        }
    }

    return wrote_any;
}

} // namespace opencal::observers
