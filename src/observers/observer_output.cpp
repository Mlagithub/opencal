#include <OpenCAL/observers/observer_output.hpp>

#include <OpenCAL/assembly/simulation_assembly.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/io/atomic_file.hpp>

#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace opencal::observers
{

    namespace
    {

        /// Quote a string as a YAML double-quoted scalar.  Windows paths carry
        /// backslashes, which are escape introducers inside double quotes: an
        /// unescaped `D:\work\out` is not a parseable YAML scalar, so the
        /// manifest of every Windows run used to be unreadable.
        std::string yaml_quote(std::string_view value)
        {
            std::string quoted;
            quoted.reserve(value.size() + 2);
            quoted.push_back('"');
            for (const char c : value)
            {
                switch (c)
                {
                case '\\':
                    quoted += "\\\\";
                    break;
                case '"':
                    quoted += "\\\"";
                    break;
                case '\n':
                    quoted += "\\n";
                    break;
                case '\r':
                    quoted += "\\r";
                    break;
                case '\t':
                    quoted += "\\t";
                    break;
                default:
                    quoted.push_back(c);
                    break;
                }
            }
            quoted.push_back('"');
            return quoted;
        }

        std::string yaml_number(double value)
        {
            if (value == 0.0)
                return "0";
            std::ostringstream out;
            out << std::setprecision(17) << value;
            return out.str();
        }

        std::string yaml_vector(const std::array<double, 3> &values)
        {
            return "[" + yaml_number(values[0]) + ", " + yaml_number(values[1]) + ", " +
                   yaml_number(values[2]) + "]";
        }

        /// 一块 VTI piece 的快照骨架：文件名、extent 与 Spacing 都由主线程定稿，
        /// 字段数组随后拷进来。几何构造与写入器共用 VtkImageSnapshot::piece，
        /// 单块与多块路径也只走这一个入口。
        std::shared_ptr<io::VtkImageSnapshot> make_snapshot(const std::string &filepath,
                                                            const domain::MacroFieldView &macro,
                                                            double spacing_x, double spacing_y,
                                                            double spacing_z)
        {
            return std::make_shared<io::VtkImageSnapshot>(io::VtkImageSnapshot::piece(
                filepath, macro.nx(), macro.ny(), macro.nz(), spacing_x, spacing_y, spacing_z));
        }

        /// 一份快拍的交付请求：路径已在主线程定稿，任务只负责写字节。
        io::StagedArtifact snapshot_artifact(core::Index step,
                                             std::shared_ptr<io::VtkImageSnapshot> snapshot)
        {
            return io::staged_artifact_with(io::ArtifactClass::SnapshotPiece, step,
                                            {snapshot->filepath}, snapshot->staged_bytes(),
                                            snapshot, [](const io::VtkImageSnapshot &staged)
                                            { return staged.write(); });
        }

    } // namespace

    ObserverOutput::ObserverOutput(const std::string &output_dir, io::ExportSink sink)
        : output_dir_(output_dir), sink_(sink)
    {
        std::filesystem::create_directories(output_dir_);
    }

    void ObserverOutput::register_vti(const std::string &name)
    {
        channels_[name] = {name, "vti", {}};
    }

    bool ObserverOutput::write_vti_snapshot(const std::string &channel,
                                            const domain::MacroFieldView &macro, core::Index step,
                                            double spacing_x, double spacing_y, double spacing_z,
                                            const std::vector<domain::AnyFieldView> &fields,
                                            int index_width, const naming::PieceKey &key)
    {
        // 名称由唯一的拼装点给出：清单与实际文件因此不会漂移。
        std::string fname =
            output_dir_ + "/" + naming::piece_stem(channel, step, index_width, key) + ".vti";

        auto snapshot = make_snapshot(fname, macro, spacing_x, spacing_y, spacing_z);
        for (const auto &field : fields)
            io::append_field_arrays(*snapshot, field);
        io::set_step_field_data(*snapshot, step);

        sink_.publish(snapshot_artifact(step, snapshot));
        // 立即模式的致命失败会在这里抛出，因此走到这行就表示已写成或已受理。
        return true;
    }

    bool ObserverOutput::write_vti_snapshot(const std::string &channel,
                                            const domain::MacroFieldView &macro, core::Index step,
                                            const domain::AnyFieldView *extra,
                                            const naming::PieceKey &key)
    {
        std::vector<domain::AnyFieldView> fields;
        fields.push_back(macro.field());
        if (extra)
        {
            fields.push_back(*extra);
        }
        return write_vti_snapshot(channel, macro, step, 1.0, 1.0, 1.0, fields, 8, key);
    }

    std::string ObserverOutput::render_manifest(const RunManifestInfo &info) const
    {
        std::ostringstream out;
        out << "# OpenCAL Observer Output Manifest\n"
            << "output_dir: " << yaml_quote(output_dir_) << "\n"
            << "grid: [" << info.nx << ", " << info.ny << ", " << info.nz << "]\n"
            << "Re: " << yaml_number(info.Re) << "\n"
            << "tau: " << yaml_number(info.tau) << "\n"
            << "omega: " << yaml_number(info.omega) << "\n"
            << "representation: " << yaml_quote(info.representation) << "\n"
            << "lattice: " << yaml_quote(info.lattice) << "\n"
            << "backend: " << yaml_quote(info.backend) << "\n"
            << "body_force: " << yaml_vector(info.body_force) << "\n"
            << "status: " << yaml_quote(info.status) << "\n"
            << "refinement:\n"
            << "  enabled: " << (info.refinement_enabled ? "true" : "false") << "\n"
            << "  levels: " << info.refinement_levels << "\n"
            << "  ratio: " << info.refinement_ratio << "\n"
            << "  min: " << yaml_vector(info.refinement_min) << "\n"
            << "  max: " << yaml_vector(info.refinement_max) << "\n"
            << "  tau: " << yaml_number(info.refinement_tau) << "\n"
            << "  coarse_min: [" << info.coarse_min[0] << ", " << info.coarse_min[1] << ", "
            << info.coarse_min[2] << "]\n"
            << "  coarse_max: [" << info.coarse_max[0] << ", " << info.coarse_max[1] << ", "
            << info.coarse_max[2] << "]\n"
            << "  fine_grid: [" << info.fine_nx << ", " << info.fine_ny << ", " << info.fine_nz
            << "]\n"
            // 文件名规则写进元数据：分解运行时后缀随拓扑变化，后处理不该靠猜。
            << "naming:\n"
            << "  piece: " << yaml_quote(naming::kPiecePattern) << "\n"
            << "  time_average: " << yaml_quote(naming::kTimeAveragedPattern) << "\n"
            << "  performance: " << yaml_quote(naming::kPerformancePattern) << "\n"
            << "  composite_block_suffix: " << (info.refinement_enabled ? "true" : "false") << "\n"
            << "channels:\n";
        for (auto &[name, ch] : channels_)
        {
            out << "  - name: " << yaml_quote(name) << "\n"
                << "    format: " << yaml_quote(ch.ext) << "\n";
            if (!ch.columns.empty())
            {
                out << "    columns: [";
                for (size_t i = 0; i < ch.columns.size(); ++i)
                {
                    if (i > 0)
                        out << ", ";
                    out << yaml_quote(ch.columns[i]);
                }
                out << "]\n";
            }
        }
        return out.str();
    }

    bool ObserverOutput::write_manifest(const RunManifestInfo &info)
    {
        const std::string fname = output_dir_ + "/metadata.yaml";
        const std::string body = render_manifest(info);

        // 元数据是后处理解析命名与网格的依据：缺文件后处理就无从开始，因此按
        // 正式输出处理——写失败让运行失败，不再静默返回。
        sink_.publish(io::staged_artifact(io::ArtifactClass::RunManifest, 0, {fname}, body.size(),
                                          [fname, body]()
                                          { return io::write_text_file_atomic(fname, body); }));
        return true;
    }

    bool ObserverOutput::write_manifest(core::Index Nx, core::Index Ny, core::Index Nz, double Re,
                                        double tau)
    {
        RunManifestInfo info;
        info.nx = Nx;
        info.ny = Ny;
        info.nz = Nz;
        info.Re = Re;
        info.tau = tau;
        info.omega = tau > 0.0 ? 1.0 / tau : 0.0;
        return write_manifest(info);
    }

    bool ObserverOutput::write_vti_snapshot(const std::string &channel,
                                            const std::vector<PieceSpec> &pieces, core::Index step,
                                            double spacing_x, double spacing_y, double spacing_z,
                                            const std::vector<std::vector<SnapshotField>> &extras,
                                            const SnapshotLayout &layout, int index_width)
    {
        const bool distributed_layout =
            !layout.pieces.empty() && layout.pieces.front().key.distributed;
        if (pieces.empty() && !distributed_layout)
            return false;

        // extras 与 pieces 一一对应；长度不同说明调用方漏填或错位，继续写会把
        // 某一块的附加字段挂到别的块上。
        ASSERT_ENSURE(extras.size() == pieces.size(), SizeMismatch, "ObserverOutput",
                      "extras must hold one entry per piece");

        auto &mpi = communication::MpiGuard::instance();
        std::vector<SnapshotField> first_fields;
        bool wrote_any = false;

        // 同一步同一通道的片与清单属于一组：执行器保证清单在本组片全部提交之后
        // 才发布，读方不会看到「清单先于数据」的中间状态。
        const auto group = sink_.open_group(step, channel);

        // 每块写一个 piece：本地数组只属于一块，合成一份会在块边界上把不同块的
        // 数据混在一起。文件名与清单引用都来自同一个 key。
        for (std::size_t pi = 0; pi < pieces.size(); ++pi)
        {
            const auto &macro = pieces[pi].view;
            const auto &key = pieces[pi].key;

            std::vector<SnapshotField> fields;
            fields.push_back({macro.field(), std::string{}});
            if (pi < extras.size())
                fields.insert(fields.end(), extras[pi].begin(), extras[pi].end());
            if (first_fields.empty())
                first_fields = fields;

            const std::string fname =
                output_dir_ + "/" + naming::piece_stem(channel, step, index_width, key) + ".vti";

            // 主线程只做 staging：字段拷进快照后，编码与落盘由队列线程完成。
            auto snapshot = make_snapshot(fname, macro, spacing_x, spacing_y, spacing_z);
            for (const auto &f : fields)
                io::append_field_arrays(*snapshot, f.view, f.prefix);
            io::set_step_field_data(*snapshot, step);

            // 分解运行里每块的全局包络来自显式布局：块内数组仍是本块的局部数组，
            // 偏移与整体包络只决定 VTK 如何摆放它。查不到布局项或尺寸不符时必须
            // 立即报错，不能静默回退到局部 extent 写出错误几何。
            if (key.distributed)
            {
                const SnapshotLayout::Piece *matched = nullptr;
                for (const auto &box : layout.pieces)
                {
                    if (box.key.rank == key.rank && box.key.block_id == key.block_id)
                    {
                        matched = &box;
                        break;
                    }
                }
                ASSERT_ENSURE(matched != nullptr, ConfigValidationFailed, "ObserverOutput",
                              "snapshot piece for rank " + std::to_string(key.rank) + " block " +
                                  std::to_string(key.block_id) +
                                  " is missing from the decomposition layout");
                const auto &box = *matched;
                ASSERT_ENSURE(
                    box.bounds.hi.x - box.bounds.lo.x == static_cast<int>(macro.nx()) &&
                        box.bounds.hi.y - box.bounds.lo.y == static_cast<int>(macro.ny()) &&
                        box.bounds.hi.z - box.bounds.lo.z == static_cast<int>(macro.nz()),
                    ConfigValidationFailed, "ObserverOutput",
                    "snapshot piece bounds disagree with the local macro extents for rank " +
                        std::to_string(key.rank) + " block " + std::to_string(key.block_id));
                snapshot->set_region(box.bounds, layout.global, layout.halo);
            }

            sink_.publish_member(group, snapshot_artifact(step, snapshot));
            wrote_any = true;
        }

        // On Rank 0, write the PVTI manifest. 只有分解运行才有全局 piece 清单；
        // rank 0 即使没有本地分片也必须写出全局清单，不能以本 rank 是否写入为条件。
        if (distributed_layout && mpi.rank() == 0)
        {
            std::ostringstream pvti_name;
            pvti_name << output_dir_ << "/" << channel << "_step_" << std::setw(index_width)
                      << std::setfill('0') << step << ".pvti";

            io::VtkPvtiWriter pvti(pvti_name.str(), layout.global, layout.halo, spacing_x,
                                   spacing_y, spacing_z);

            // Add fields to declare arrays in the PVTI
            for (const auto &f : first_fields)
            {
                std::vector<bool> grouped(f.view.num_components(), false);
                for (int g = 0; g < f.view.num_vec_groups(); ++g)
                {
                    auto vg = f.view.vec_group(g);
                    pvti.add_vector(f.prefix + vg.name);
                    grouped[vg.x_idx] = true;
                    grouped[vg.y_idx] = true;
                    if (vg.z_idx >= 0)
                        grouped[vg.z_idx] = true;
                }
                for (int c = 0; c < f.view.num_components(); ++c)
                {
                    if (grouped[c])
                        continue;
                    pvti.add_scalar(f.prefix + f.view.name(c));
                }
            }

            // Add pieces — include ghost/halo layers so that the union of all
            // pieces exactly covers WholeExtent (required by VTK ImageData).
            // Adjacent pieces overlap by their halo width; ParaView renders the
            // last-listed piece on top.  Whether the overlap carries valid
            // neighbour data depends on the snapshot provider: a provider that
            // leaves halo cells as placeholders (the moment adapter zeroes them
            // because halo is not part of a block's committed layer) overlaps with
            // placeholders instead of neighbour values.  Consumers must therefore
            // restrict analysis to each piece's owned/inner region rather than
            // trusting the overlap.
            for (const auto &box : layout.pieces)
            {
                const auto name = naming::piece_stem(channel, step, index_width, box.key) + ".vti";
                pvti.add_piece(name, box.bounds);
            }

            // 清单是本组的提交记录：它等待本组全部片提交后才写，成员有失败则
            // 整份清单不写——引用缺失分片的清单比没有清单更糟。跨 rank 的可见性
            // 仍依赖所有 rank 完成 drain，后处理必须结合退出码判断。
            const std::string body = pvti.render();
            const std::string path = pvti_name.str();

            sink_.publish_record(
                group, io::staged_artifact(io::ArtifactClass::SnapshotManifest, step, {path},
                                           body.size(), [path, body]()
                                           { return io::write_text_file_atomic(path, body); }));
        }

        sink_.close_group(group);
        return wrote_any;
    }

} // namespace opencal::observers
