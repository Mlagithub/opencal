#include <OpenCAL/observers/observer_output.hpp>

#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/assert_policy.hpp>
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
                        int index_width,
                        const naming::PieceKey& key)
{
    // 名称由唯一的拼装点给出：清单与实际文件因此不会漂移。
    std::string fname = output_dir_ + "/" +
                        naming::piece_stem(channel, step, index_width, key) +
                        ".vti";

    auto snapshot = std::make_shared<io::VtkImageSnapshot>();
    snapshot->filepath = fname;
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
                        const domain::AnyFieldView* extra,
                        const naming::PieceKey& key)
{
    std::vector<domain::AnyFieldView> fields;
    fields.push_back(macro.field());
    if (extra) {
        fields.push_back(*extra);
    }
    return write_vti_snapshot(channel, macro, step,
                              1.0, 1.0, 1.0, fields, 8, key);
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
        // 文件名规则写进元数据：分解运行时后缀随拓扑变化，后处理不该靠猜。
        << "naming:\n"
        << "  piece: \"" << naming::kPiecePattern << "\"\n"
        << "  time_average: \"" << naming::kTimeAveragedPattern << "\"\n"
        << "  performance: \"" << naming::kPerformancePattern << "\"\n"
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

bool ObserverOutput::write_vti_snapshot(
                        const std::string& channel,
                        const std::vector<PieceSpec>& pieces,
                        core::Index step,
                        double dx, double dy, double dz,
                        const std::vector<std::vector<SnapshotField>>& extras,
                        const SnapshotLayout& layout,
                        int index_width)
{
    if (pieces.empty())
        return false;

    // extras 与 pieces 一一对应；长度不同说明调用方漏填或错位，继续写会把
    // 某一块的附加字段挂到别的块上。
    ASSERT_ENSURE(extras.size() == pieces.size(), SizeMismatch,
                  "ObserverOutput",
                  "extras must hold one entry per piece");

    auto& mpi = communication::MpiGuard::instance();
    std::vector<SnapshotField> first_fields;
    bool wrote_any = false;

    // 每块写一个 piece：本地数组只属于一块，合成一份会在块边界上把不同块的
    // 数据混在一起。文件名与清单引用都来自同一个 key。
    for (std::size_t pi = 0; pi < pieces.size(); ++pi)
    {
        const auto& macro = pieces[pi].view;
        const auto& key = pieces[pi].key;

        std::vector<SnapshotField> fields;
        fields.push_back({macro.field(), std::string{}});
        if (pi < extras.size())
            fields.insert(fields.end(), extras[pi].begin(), extras[pi].end());
        if (first_fields.empty())
            first_fields = fields;

        const std::string fname =
            output_dir_ + "/" +
            naming::piece_stem(channel, step, index_width, key) + ".vti";

        // 主线程只做 staging：字段拷进快照后，编码与落盘由队列线程完成。
        auto snapshot = std::make_shared<io::VtkImageSnapshot>();
        snapshot->filepath = fname;
        snapshot->nx = macro.nx();
        snapshot->ny = macro.ny();
        snapshot->nz = macro.nz();
        snapshot->dx = dx;
        snapshot->dy = dy;
        snapshot->dz = dz;
        snapshot->gnx_max = static_cast<int>(macro.nx()) - 1;
        snapshot->gny_max = static_cast<int>(macro.ny()) - 1;
        snapshot->gnz_max = static_cast<int>(macro.nz()) - 1;
        for (const auto& f : fields)
            append_field_arrays(snapshot->arrays, f.view, f.prefix);
        set_step_field_data(*snapshot, step);

        // 分解运行里每块的全局包络来自显式布局：块内数组仍是本块的局部数组，
        // 偏移与整体包络只决定 VTK 如何摆放它。
        if (key.distributed)
        {
            for (const auto& box : layout.pieces)
            {
                if (box.key.rank != key.rank ||
                    box.key.block_id != key.block_id)
                    continue;
                snapshot->ox = box.x0;
                snapshot->oy = box.y0;
                snapshot->oz = box.z0;
                snapshot->gnx_min = -layout.halo[0];
                snapshot->gny_min = -layout.halo[1];
                snapshot->gnz_min = -layout.halo[2];
                snapshot->gnx_max =
                    static_cast<int>(layout.global[0]) + layout.halo[0] - 1;
                snapshot->gny_max =
                    static_cast<int>(layout.global[1]) + layout.halo[1] - 1;
                snapshot->gnz_max =
                    static_cast<int>(layout.global[2]) + layout.halo[2] - 1;
                break;
            }
        }

        deliver_snapshot(queue_, step, std::move(snapshot));
        wrote_any = true;
    }

    // On Rank 0, write the PVTI manifest. 只有分解运行才有全局 piece 清单。
    if (wrote_any && !layout.pieces.empty() &&
        layout.pieces.front().key.distributed && mpi.rank() == 0)
    {
        std::ostringstream pvti_name;
        pvti_name << output_dir_ << "/" << channel << "_step_"
                  << std::setw(index_width) << std::setfill('0') << step << ".pvti";

        io::VtkPvtiWriter pvti(pvti_name.str(),
                               -layout.halo[0],
                               static_cast<int>(layout.global[0]) + layout.halo[0] - 1,
                               -layout.halo[1],
                               static_cast<int>(layout.global[1]) + layout.halo[1] - 1,
                               -layout.halo[2],
                               static_cast<int>(layout.global[2]) + layout.halo[2] - 1,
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
        for (const auto& box : layout.pieces) {
            const auto name =
                naming::piece_stem(channel, step, index_width, box.key) + ".vti";
            pvti.add_piece(name, box.x0, box.x1, box.y0, box.y1, box.z0, box.z1);
        }

        // 清单也交给导出队列（保序通道）：piece 在队列里时，清单若在主线程
        // 直接写，就会出现「清单已落盘、piece 还没有」的窗口。跨 rank 的可见性
        // 仍依赖最终的 drain，属于已知限制（barrier 不能替代队列顺序）。
        const std::string body = pvti.render();
        const std::string path = pvti_name.str();
        if (queue_ == nullptr) {
            if (!io::write_text_file(path, body))
                throw std::runtime_error("PVTI manifest write failed: " + path);
        } else {
            queue_->submit_ordered(step, body.size(), "pvti",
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
