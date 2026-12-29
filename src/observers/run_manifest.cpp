#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <paramweave/parameter.h>

#include <algorithm>
#include <array>
#include <limits>
#include <string>

namespace opencal::observers
{

    namespace
    {

        const char *backend_name(BackendKind backend)
        {
            switch (backend)
            {
            case BackendKind::CpuSerial:
                return "CpuSerial";
            case BackendKind::CpuOmp:
                return "CpuOmp";
            case BackendKind::Cuda:
                return "Cuda";
            }
            return "unknown";
        }

        const char *representation_name(RepresentationKind representation)
        {
            return representation == RepresentationKind::Moment ? "Moment" : "Pdf";
        }

        /// Relaxation time actually used by one level.  Builders record it on
        /// the assembly (Moment resolves it from the engine omega); PDF
        /// distributions carry the configured tau themselves.
        double level_tau(const SimulationAssembly &sim)
        {
            if (sim.resolved_tau > 0.0)
                return sim.resolved_tau;
            if (sim.blocks.empty() || sim.blocks.front().distributions.empty())
                return 0.0;
            return static_cast<double>(sim.blocks.front().distributions.front().tau);
        }

        void read_vector(const std::optional<std::vector<double>> &values,
                         std::array<double, 3> &target)
        {
            if (!values)
                return;
            for (std::size_t i = 0; i < target.size() && i < values->size(); ++i)
                target[i] = (*values)[i];
        }

    } // namespace

    void write_run_manifest(const SimulationAssembly &sim, const std::string &output_dir,
                            const std::string &channel, const Config *config,
                            const std::string &status)
    {
        if (sim.blocks.empty())
            return;

        // 元数据只有一份：多个 rank 同时打开同一个文件会互相截断，最终内容取决于
        // 谁最后写。只让 rank 0 写，其余 rank 不碰这个文件。
        auto &mpi = communication::MpiGuard::instance();
        if (mpi.enabled() && mpi.rank() != 0)
            return;

        // 元数据与快照走同一条交付路径：类别表把它定为正式产物，写失败会经
        // drain 上报（立即模式当场抛出），不再静默少写一个文件。
        ObserverOutput out(output_dir, sim.export_sink());
        out.register_vti(channel);
        const bool has_fine = sim.fine_level != nullptr && !sim.fine_level->blocks.empty();
        if (has_fine)
            out.register_vti(channel + "_fine");

        // 网格取全局域：它在预处理阶段就定稿，PDF 与力矩两种表示都会赋值，力矩
        // 表示没有常驻宏观视图也不影响这里。只有手工装配（库调用、单测）绕过预处理
        // 时 global_domain 才是空的，此时按本地块内区兜底。
        RunManifestInfo info;
        info.status = status;
        info.nx = sim.global_domain.Nx;
        info.ny = sim.global_domain.Ny;
        info.nz = sim.global_domain.Nz;
        if (info.nx == 0 || info.ny == 0)
        {
            const auto dom = sim.blocks.front().domain();
            info.nx = dom.inner_x_end() - dom.inner_x_begin();
            info.ny = dom.inner_y_end() - dom.inner_y_begin();
            info.nz = dom.inner_z_end() - dom.inner_z_begin();
        }

        // 物理量取运行真正使用的值：分布上的 tau 是松弛时间唯一来源，配置里的
        // 单位系统只补充 Re 与后端/体力等运行级参数。
        info.tau = level_tau(sim);
        if (info.tau > 0.0)
            info.omega = 1.0 / info.tau;
        if (config != nullptr)
        {
            if (config->units.has_re)
                info.Re = config->units.Re;
            if (info.tau <= 0.0 && config->units.has_re && config->units.tau() > 0.0)
            {
                info.tau = config->units.tau();
                info.omega = config->units.omega();
            }
            info.backend = backend_name(config->backend);
            info.representation = representation_name(config->representation);
            // A default-constructed Config has a null root view; `lookup`
            // reports an error on it instead of dereferencing, while
            // `get_if_present` must only be reached once the section exists.
            if (config->root.lookup(paramweave::PhysicsKey::path))
                read_vector(
                    paramweave::get_if_present<paramweave::PhysicsBodyforceKey>(config->root),
                    info.body_force);
            if (config->root.lookup(paramweave::DomainRefinementKey::path))
            {
                if (auto ratio = paramweave::get_if_present<paramweave::DomainRefinementRatioKey>(
                        config->root))
                    info.refinement_ratio = static_cast<int>(*ratio);
                read_vector(
                    paramweave::get_if_present<paramweave::DomainRefinementMinKey>(config->root),
                    info.refinement_min);
                read_vector(
                    paramweave::get_if_present<paramweave::DomainRefinementMaxKey>(config->root),
                    info.refinement_max);
            }
        }

        // The hierarchy level count follows the assembly that actually ran, not
        // the presence of a configuration section.
        info.refinement_enabled = has_fine;
        info.refinement_levels = has_fine ? 2 : 1;

        // 表示/格点/细层 tau 由装配体兜底：手工装配的库调用没有 Config 也能写全。
        if (info.representation.empty())
        {
            if (!sim.blocks.front().distributions.empty())
                info.representation =
                    representation_name(sim.blocks.front().distributions.front().representation);
            else
                info.representation = "unknown";
        }
        if (!sim.blocks.front().distributions.empty())
            info.lattice =
                std::string(lattice_name(sim.blocks.front().distributions.front().lattice_tag));
        else
            info.lattice = "unknown";
        if (info.backend.empty())
            info.backend = "unknown";

        if (sim.fine_level != nullptr)
        {
            const double fine_tau = level_tau(*sim.fine_level);
            if (fine_tau > 0.0)
                info.refinement_tau = fine_tau;
            else if (info.refinement_enabled && info.tau > 0.5)
                info.refinement_tau = 0.5 + 2.0 * (info.tau - 0.5);
        }

        if (has_fine)
        {
            const auto &fine = *sim.fine_level;
            info.fine_nx = fine.global_domain.Nx;
            info.fine_ny = fine.global_domain.Ny;
            info.fine_nz = fine.global_domain.Nz;
            // Resolve the refinement box back to coarse-grid indices from the
            // fine blocks' inner origins: the manifest must state what the
            // hierarchy actually covers, not the raw configuration box.
            const int ratio = info.refinement_ratio > 0 ? info.refinement_ratio : 2;
            core::Index fine_min[3] = {std::numeric_limits<core::Index>::max(),
                                       std::numeric_limits<core::Index>::max(),
                                       std::numeric_limits<core::Index>::max()};
            core::Index fine_max[3] = {0, 0, 0};
            for (const auto &blk : fine.blocks)
            {
                const auto &dom = blk.domain();
                const core::Index lower[3] = {dom.off_x(), dom.off_y(), dom.off_z()};
                const core::Index upper[3] = {
                    dom.off_x() + (dom.nx() - 2 * static_cast<core::Index>(dom.halo_x())),
                    dom.off_y() + (dom.ny() - 2 * static_cast<core::Index>(dom.halo_y())),
                    dom.off_z() + (dom.nz() - 2 * static_cast<core::Index>(dom.halo_z()))};
                for (int axis = 0; axis < 3; ++axis)
                {
                    fine_min[axis] = std::min(fine_min[axis], lower[axis]);
                    fine_max[axis] = std::max(fine_max[axis], upper[axis]);
                }
            }
            for (int axis = 0; axis < 3; ++axis)
            {
                info.coarse_min[axis] = static_cast<int>(fine_min[axis] / ratio);
                info.coarse_max[axis] = static_cast<int>(fine_max[axis] / ratio);
            }
        }

        // 文件名规则随这份元数据一起发布：分解运行时后缀由拓扑决定，后处理不该
        // 靠猜；力矩表示同样需要它。
        out.write_manifest(info);
    }

} // namespace opencal::observers
