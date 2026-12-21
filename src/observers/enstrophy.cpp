#include <OpenCAL/observers/enstrophy.hpp>
#include <OpenCAL/communication/global_reduce.hpp>

namespace opencal::observers {

namespace {

/// 一块的差分窗口：物理面各退一格，通信面保留最外一格（邻居在 halo 里）。
EnstrophyRange range_of(const SampleTarget& target)
{
    EnstrophyRange range;
    if (target.block == nullptr) {
        range.x0 = 1;
        range.x1 = target.shape[0] > 1 ? target.shape[0] - 1 : 0;
        range.y0 = 1;
        range.y1 = target.shape[1] > 1 ? target.shape[1] - 1 : 0;
        range.z0 = 1;
        range.z1 = target.shape[2] > 1 ? target.shape[2] - 1 : 0;
        return range;
    }

    const auto dom = target.block->domain();
    // 只有在“通信面且本轴确有 halo”时，最外一格才取得到邻居。未分解的
    // 周期轴虽然是通信面却没有 halo 层，读邻格会越界，仍要退一格。
    const auto usable = [&dom](int axis, int side, int halo) {
        return halo > 0 &&
               dom.face_role(axis, side) == domain::BlockDomain::FaceRole::Communication;
    };
    const auto lo = [&](int axis, core::Index inner_begin, int halo) {
        return inner_begin + (usable(axis, -1, halo) ? 0 : 1);
    };
    const auto hi = [&](int axis, core::Index inner_end, int halo) {
        return inner_end - (usable(axis, 1, halo) ? 0 : 1);
    };
    range.x0 = lo(0, dom.inner_x_begin(), dom.halo_x());
    range.x1 = hi(0, dom.inner_x_end(), dom.halo_x());
    range.y0 = lo(1, dom.inner_y_begin(), dom.halo_y());
    range.y1 = hi(1, dom.inner_y_end(), dom.halo_y());
    range.z0 = lo(2, dom.inner_z_begin(), dom.halo_z());
    range.z1 = hi(2, dom.inner_z_end(), dom.halo_z());
    return range;
}

} // namespace

std::vector<core::real_t> Enstrophy::compute(core::Index /*step*/, int /*parity*/) const {
    core::real_t ens = 0.0;
    for (const auto& target : targets_) {
        const auto view = live_macro(target);
        if (!view)
            continue;
        ens += enstrophy_sum(*view, range_of(target));
    }
    // 每块只贡献自己那部分，归约放在所有块之后做一次。
    return {communication::global_sum(ens)};
}

core::real_t enstrophy_of(const domain::MacroFieldView& macro) {
    return communication::global_sum(enstrophy_sum(macro));
}

core::real_t enstrophy_sum(const domain::MacroFieldView& macro) {
    EnstrophyRange range;
    range.x0 = 1;
    range.x1 = macro.nx() - 1;
    range.y0 = 1;
    range.y1 = macro.ny() - 1;
    range.z0 = 1;
    range.z1 = macro.nz() - 1;
    return enstrophy_sum(macro, range);
}

core::real_t enstrophy_sum(const domain::MacroFieldView& macro,
                           const EnstrophyRange& range) {
    const core::Index nx = macro.nx();
    const core::Index ny = macro.ny();
    const auto at = [nx, ny](core::Index x, core::Index y, core::Index z) {
        return x + nx * (y + ny * z);
    };

    // A single layer means the flow has no z dependence: the z derivatives are
    // zero rather than taken against a ghost layer.
    const bool two_d = macro.nz() == 1;
    const core::Index z_begin = two_d ? 0 : range.z0;
    const core::Index z_end = two_d ? 1 : range.z1;

    core::real_t ens = 0.0;
    for (core::Index z = z_begin; z < z_end; ++z) {
        for (core::Index y = range.y0; y < range.y1; ++y) {
            for (core::Index x = range.x0; x < range.x1; ++x) {
                const core::real_t dux_dy =
                    0.5 * (macro.ux(at(x, y + 1, z)) - macro.ux(at(x, y - 1, z)));
                const core::real_t duy_dx =
                    0.5 * (macro.uy(at(x + 1, y, z)) - macro.uy(at(x - 1, y, z)));

                core::real_t wx = 0.0, wy = 0.0;
                const core::real_t wz = duy_dx - dux_dy;
                if (!two_d) {
                    const core::real_t dux_dz =
                        0.5 * (macro.ux(at(x, y, z + 1)) - macro.ux(at(x, y, z - 1)));
                    const core::real_t duy_dz =
                        0.5 * (macro.uy(at(x, y, z + 1)) - macro.uy(at(x, y, z - 1)));
                    const core::real_t duz_dx =
                        0.5 * (macro.uz(at(x + 1, y, z)) - macro.uz(at(x - 1, y, z)));
                    const core::real_t duz_dy =
                        0.5 * (macro.uz(at(x, y + 1, z)) - macro.uz(at(x, y - 1, z)));
                    wx = duz_dy - duy_dz;
                    wy = dux_dz - duz_dx;
                }
                ens += 0.5 * (wx * wx + wy * wy + wz * wz);
            }
        }
    }
    return ens;
}

} // namespace opencal::observers
