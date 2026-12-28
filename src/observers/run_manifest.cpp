#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

namespace opencal::observers
{

    void write_run_manifest(const SimulationAssembly &sim, const std::string &output_dir,
                            const std::string &channel)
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

        // 网格取全局域：它在预处理阶段就定稿，PDF 与力矩两种表示都会赋值，力矩
        // 表示没有常驻宏观视图也不影响这里。只有手工装配（库调用、单测）绕过预处理
        // 时 global_domain 才是空的，此时按本地块内区兜底。
        core::Index nx = sim.global_domain.Nx;
        core::Index ny = sim.global_domain.Ny;
        core::Index nz = sim.global_domain.Nz;
        if (nx == 0 || ny == 0)
        {
            const auto dom = sim.blocks.front().domain();
            nx = dom.inner_x_end() - dom.inner_x_begin();
            ny = dom.inner_y_end() - dom.inner_y_begin();
            nz = dom.inner_z_end() - dom.inner_z_begin();
        }

        // 文件名规则随这份元数据一起发布：分解运行时后缀由拓扑决定，后处理不该
        // 靠猜；力矩表示同样需要它。
        out.write_manifest(nx, ny, nz);
    }

} // namespace opencal::observers
