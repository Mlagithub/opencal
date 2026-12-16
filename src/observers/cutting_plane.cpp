#include <OpenCAL/observers/cutting_plane.hpp>
#include <OpenCAL/communication/global_reduce.hpp>

#include <algorithm>
#include <array>
#include <cmath>

namespace opencal::observers {

void CuttingPlane::configure_impl(const pipeline::ObserverFactoryArgs& args)
{
    configure_csv(std::string(args.output_path), args.interval, build_columns());

    services_ = &args.services;
    plane_axis_ = static_cast<int>(
        core::get_val_or<int64_t>(args.config, "plane_axis", int64_t(2)));
    plane_pos_ = static_cast<core::Index>(
        core::get_val_or<int64_t>(args.config, "plane_pos", int64_t(0)));

    targets_ = make_sample_targets(args.sim);
    build_indices();
}

core::Index CuttingPlane::num_plane_nodes() const
{
    core::Index n = 0;
    for (const auto& target : targets_)
        n += target.nodes.size();
    return n;
}

void CuttingPlane::build_indices()
{
    ASSERT_ENSURE(plane_axis_ >= 0 && plane_axis_ < 3, InvalidArgument,
                  "CuttingPlane", "plane_axis must be 0, 1 or 2");

    // 位置越界时钳到最后一层而不是越界访问。切面位置是全局下标，所以先按
    // 各块自有区推出这条轴的全局长度。
    int extent = 0;
    for (const auto& target : targets_) {
        if (target.block != nullptr) {
            const auto dom = target.block->domain();
            const int axis_begin =
                plane_axis_ == 0 ? static_cast<int>(dom.off_x())
                : plane_axis_ == 1 ? static_cast<int>(dom.off_y())
                                   : static_cast<int>(dom.off_z());
            const int axis_phys =
                plane_axis_ == 0 ? static_cast<int>(dom.Nx_phys())
                : plane_axis_ == 1 ? static_cast<int>(dom.Ny_phys())
                                   : static_cast<int>(dom.Nz_phys());
            extent = std::max(extent, axis_begin + axis_phys);
        } else if (target.view) {
            extent = std::max(extent, static_cast<int>(
                plane_axis_ == 0 ? target.view->nx()
                : plane_axis_ == 1 ? target.view->ny()
                                   : target.view->nz()));
        }
    }
    ASSERT_ENSURE(extent > 0, InvalidArgument, "CuttingPlane",
                  "plane axis has no extent");
    const core::Index pos = std::min(
        plane_pos_, static_cast<core::Index>(extent - 1));

    for (auto& target : targets_) {
        target.nodes = collect_nodes(target, [this, pos](int gx, int gy, int gz) {
            const std::array<int, 3> c{gx, gy, gz};
            return static_cast<core::Index>(c[static_cast<std::size_t>(plane_axis_)]) == pos;
        });
    }
}

std::vector<core::real_t> CuttingPlane::compute(core::Index /*step*/, int /*parity*/) const
{
    core::real_t rho_sum = 0.0;
    core::real_t node_count = 0.0;
    core::real_t max_speed = 0.0;

    for (const auto& target : targets_) {
        if (target.nodes.empty())
            continue;
        const auto view = live_macro(target, services_);
        if (!view)
            continue;
        core::real_t local_max = 0.0;
        for (auto idx : target.nodes) {
            rho_sum += view->rho(idx);
            const core::real_t u2 = view->ux(idx) * view->ux(idx) +
                                    view->uy(idx) * view->uy(idx) +
                                    view->uz(idx) * view->uz(idx);
            local_max = std::max(local_max, u2);
        }
        node_count += static_cast<core::real_t>(target.nodes.size());
        max_speed = std::max(max_speed, std::sqrt(local_max));
    }

    // 平均值与最大值都是全平面的量：各块先累加，求和量与最大量各一次归约。
    std::array<core::real_t, 2> sums{rho_sum, node_count};
    communication::global_sum_array(
        core::span<core::real_t>(sums.data(), sums.size()));
    communication::global_max_array(
        core::span<core::real_t>(&max_speed, 1));

    rho_sum = sums[0];
    node_count = sums[1];
    const core::real_t avg_rho =
        node_count > 0.0 ? rho_sum / node_count : core::real_t(0);
    return {avg_rho, max_speed};
}

void CuttingPlane::write_snapshot(const std::string& filepath,
                    core::Index /*step*/, int /*parity*/) const
{
    std::ofstream out(filepath);
    if (!out.is_open()) return;

    out << "x,y,z,rho,ux,uy,uz\n";
    for (const auto& target : targets_) {
        const auto view = live_macro(target, services_);
        if (!view)
            continue;
        for (auto idx : target.nodes) {
            int gx, gy, gz;
            target_global_coords(target, idx, gx, gy, gz);
            out << gx << "," << gy << "," << gz << ","
                << view->rho(idx) << ","
                << view->ux(idx) << "," << view->uy(idx) << ","
                << view->uz(idx) << "\n";
        }
    }
}

} // namespace opencal::observers
