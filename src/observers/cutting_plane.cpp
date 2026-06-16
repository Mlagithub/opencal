#include <OpenCAL/observers/cutting_plane.hpp>

namespace opencal::observers {

CuttingPlane::CuttingPlane(const domain::MacroView& macro,
             core::Index interval,
             const std::string& filepath,
             int plane_axis, core::Index plane_pos)
    : CsvTimeSeriesObserver(filepath, interval, build_columns(), false),
      macro_(macro),
      plane_axis_(plane_axis), plane_pos_(plane_pos)
{
    build_indices();
}

CuttingPlane::CuttingPlane(const core::CuttingPlaneConfig& cfg)
    : CsvTimeSeriesObserver(cfg.output_path, cfg.interval, build_columns(), false),
      macro_(*cfg.macro),
      plane_axis_(cfg.plane_axis), plane_pos_(cfg.plane_pos)
{
    build_indices();
}

std::vector<core::real_t> CuttingPlane::compute(core::Index /*step*/, int /*parity*/) const
{
    // Compute average and max values on the plane
    core::real_t avg_rho = 0, max_u = 0;
    for (core::Index idx : plane_indices_) {
        avg_rho += macro_.rho(idx);
        core::real_t u2 = macro_.ux(idx)*macro_.ux(idx)
                        + macro_.uy(idx)*macro_.uy(idx)
                        + macro_.uz(idx)*macro_.uz(idx);
        if (u2 > max_u) max_u = u2;
    }
    avg_rho /= static_cast<core::real_t>(plane_indices_.size());
    return {avg_rho, std::sqrt(max_u)};
}

void CuttingPlane::build_indices() {
    if (plane_axis_ == 0) {
        // Constant-x plane
        core::Index ix = std::min(plane_pos_, macro_.nx() - 1);
        for (core::Index iz = 0; iz < macro_.nz(); ++iz)
            for (core::Index iy = 0; iy < macro_.ny(); ++iy)
                plane_indices_.push_back(iz * macro_.nx() * macro_.ny() + iy * macro_.nx() + ix);
    } else if (plane_axis_ == 1) {
        // Constant-y plane
        core::Index iy = std::min(plane_pos_, macro_.ny() - 1);
        for (core::Index iz = 0; iz < macro_.nz(); ++iz)
            for (core::Index ix = 0; ix < macro_.nx(); ++ix)
                plane_indices_.push_back(iz * macro_.nx() * macro_.ny() + iy * macro_.nx() + ix);
    } else {
        // Constant-z plane
        core::Index iz = std::min(plane_pos_, macro_.nz() - 1);
        for (core::Index iy = 0; iy < macro_.ny(); ++iy)
            for (core::Index ix = 0; ix < macro_.nx(); ++ix)
                plane_indices_.push_back(iz * macro_.nx() * macro_.ny() + iy * macro_.nx() + ix);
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
        if (macro_.nz() > 1) {
            domain::index_to_coord(idx, macro_.nx(), macro_.ny(), ix, iy, iz);
        } else {
            domain::index_to_coord(idx, macro_.nx(), ix, iy);
            iz = 0;
        }
        out << ix << "," << iy << "," << iz << ","
            << macro_.rho(idx) << ","
            << macro_.ux(idx) << "," << macro_.uy(idx) << ","
            << macro_.uz(idx) << "\n";
    }
}

} // namespace opencal::observers
