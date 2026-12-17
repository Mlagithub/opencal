#include <OpenCAL/observers/observer_output.hpp>

#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

namespace opencal::observers {

void write_run_manifest(const SimulationAssembly& sim,
                        const std::string& output_dir,
                        const std::string& channel)
{
    if (sim.blocks.empty())
        return;

    // 元数据只有一份：多个 rank 同时打开同一个文件会互相截断，最终内容取决于
    // 谁最后写。只让 rank 0 写，其余 rank 不碰这个文件。
    auto& mpi = communication::MpiGuard::instance();
    if (mpi.enabled() && mpi.rank() != 0)
        return;

    ObserverOutput out(output_dir);
    out.register_vti(channel);

    // 网格取全局域：有分解时本地块尺寸只描述一块，串行时两者相同。力矩表示
    // 没有常驻宏观视图，`sim.global_domain` 也只在 PDF 分解阶段回填，因此这里
    // 按「全局域 → 本地块内区」的顺序兜底，而不依赖宏观视图是否存在。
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
