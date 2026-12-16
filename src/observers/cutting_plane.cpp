#include <OpenCAL/observers/cutting_plane.hpp>

namespace opencal::observers {

void CuttingPlane::configure_impl(const pipeline::ObserverFactoryArgs& args)
{
    configure_csv(std::string(args.output_path), args.interval, build_columns(), false);

    services_ = &args.services;
    const auto& blk = args.sim.block();
    if (!blk.distributions.empty())
        macro_ = blk.distributions[0].macro_field();
    // 力矩表示下装配层没有宏观场，宏观能力由 services 提供。
    if (!macro_.has_value())
        macro_ = args.services.macro(0);

    plane_axis_ = static_cast<int>(
        core::get_val_or<int64_t>(args.config, "plane_axis", int64_t(2)));
    plane_pos_ = static_cast<core::Index>(
        core::get_val_or<int64_t>(args.config, "plane_pos", int64_t(0)));

    if (macro_)
        build_indices();
}

std::vector<core::real_t> CuttingPlane::compute(core::Index /*step*/, int /*parity*/) const
{
    refresh_macro_view(services_, macro_);
    core::real_t avg_rho = 0, max_u = 0;
    for (core::Index idx : plane_indices_) {
        avg_rho += macro_->rho(idx);
        core::real_t u2 = macro_->ux(idx)*macro_->ux(idx)
                        + macro_->uy(idx)*macro_->uy(idx)
                        + macro_->uz(idx)*macro_->uz(idx);
        if (u2 > max_u) max_u = u2;
    }
    avg_rho /= static_cast<core::real_t>(plane_indices_.size());
    return {avg_rho, std::sqrt(max_u)};
}

void CuttingPlane::build_indices() {
    // 重新配置（或单测里换轴）时必须重建，否则节点会累加。
    plane_indices_.clear();
    if (plane_axis_ == 0) {
        core::Index ix = std::min(plane_pos_, macro_->nx() - 1);
        for (core::Index iz = 0; iz < macro_->nz(); ++iz)
            for (core::Index iy = 0; iy < macro_->ny(); ++iy)
                plane_indices_.push_back(domain::BlockDomain::coord_to_index_static(
                    ix, iy, iz, macro_->nx(), macro_->ny()));
    } else if (plane_axis_ == 1) {
        core::Index iy = std::min(plane_pos_, macro_->ny() - 1);
        for (core::Index iz = 0; iz < macro_->nz(); ++iz)
            for (core::Index ix = 0; ix < macro_->nx(); ++ix)
                plane_indices_.push_back(domain::BlockDomain::coord_to_index_static(
                    ix, iy, iz, macro_->nx(), macro_->ny()));
    } else {
        core::Index iz = std::min(plane_pos_, macro_->nz() - 1);
        for (core::Index iy = 0; iy < macro_->ny(); ++iy)
            for (core::Index ix = 0; ix < macro_->nx(); ++ix)
                plane_indices_.push_back(domain::BlockDomain::coord_to_index_static(
                    ix, iy, iz, macro_->nx(), macro_->ny()));
    }
}

void CuttingPlane::write_snapshot(const std::string& filepath,
                    core::Index /*step*/, int /*parity*/) const
{
    std::ofstream out(filepath);
    if (!out.is_open()) return;

    out << "x,y,z,rho,ux,uy,uz\n";
    for (core::Index idx : plane_indices_) {
        core::Index ix, iy, iz;
        if (macro_->nz() > 1) {
            domain::BlockDomain::index_to_coord_static(idx, macro_->nx(), macro_->ny(), ix, iy, iz);
        } else {
            domain::BlockDomain::index_to_coord_static(idx, macro_->nx(), ix, iy);
            iz = 0;
        }
        out << ix << "," << iy << "," << iz << ","
            << macro_->rho(idx) << ","
            << macro_->ux(idx) << "," << macro_->uy(idx) << ","
            << macro_->uz(idx) << "\n";
    }
}

} // namespace opencal::observers
