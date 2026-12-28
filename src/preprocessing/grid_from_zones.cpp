#include <OpenCAL/preprocessing/grid_from_zones.hpp>

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/preprocessing/stl_parser.hpp>

#include <algorithm>
#include <cmath>

namespace opencal::preprocessing
{

    std::optional<double> detect_L0_from_zones(cfg::View zones_view)
    {
        auto arr = zones_view.array_view();
        if (!arr)
            return std::nullopt;

        for (size_t i = 0; i < arr->size(); ++i)
        {
            auto zv = zones_view.at(i);
            if (!zv)
                continue;
            auto geom = zv->subobj("geometry");
            if (!geom)
                continue;
            auto gt = core::get_opt<std::string>(geom.value(), "type");
            if (!gt)
                continue;

            if (*gt == "Cylinder" || *gt == "Sphere")
            {
                core::real_t r = core::get_val_or<core::real_t>(geom.value(), "radius", 0.0f);
                if (r > 0.0f)
                {
                    auto L0 = 2.0 * static_cast<double>(r);
                    OPENCAL_INFO("detect_L0_from_zones: L0 = 2 × radius = ", L0, " from zone ", i,
                                 " (", *gt, ")");
                    return L0;
                }
            }
        }
        OPENCAL_DEBUG("detect_L0_from_zones: no Cylinder/Sphere zone with radius > 0 found");
        return std::nullopt;
    }

    GridSpec compute_grid(cfg::View zones_view, int64_t resolution, double L0_phys)
    {
        GridSpec g;
        const double spacing_double = L0_phys / static_cast<double>(resolution);
        ASSERT_ENSURE(std::isfinite(spacing_double) && spacing_double > 0.0, ConfigValidationFailed,
                      "Physics.L0",
                      "Physics.L0 and Domain.Resolution must yield a positive finite cell width");
        core::real_t spacing_value = static_cast<core::real_t>(spacing_double);
        g.dx = {spacing_value, spacing_value, spacing_value};

        OPENCAL_INFO("compute_grid: Resolution=", resolution, " L0=", L0_phys,
                     " → Dx=", spacing_value);

        auto arr = zones_view.array_view();
        if (!arr)
            return g;

        core::Vector<core::real_t, 3> vmin{1e30f, 1e30f, 1e30f};
        core::Vector<core::real_t, 3> vmax{-1e30f, -1e30f, -1e30f};
        bool found = false;

        auto update_bounds =
            [&](const core::Vector<core::real_t, 3> &lo, const core::Vector<core::real_t, 3> &hi)
        {
            for (int j = 0; j < 3; ++j)
            {
                vmin[j] = std::min(vmin[j], lo[j]);
                vmax[j] = std::max(vmax[j], hi[j]);
            }
            found = true;
        };

        for (size_t i = 0; i < arr->size(); ++i)
        {
            auto zv = zones_view.at(i);
            if (!zv)
                continue;
            auto geom = zv->subobj("geometry");
            if (!geom)
                continue;
            auto gt = core::get_opt<std::string>(geom.value(), "type");
            if (!gt || *gt == "Plane")
                continue;

            if (*gt == "Box")
            {
                if (!geom->lookup("min") || !geom->lookup("max"))
                    continue;
                update_bounds(core::get_vec_or<core::real_t, 3>(geom.value(), "min"),
                              core::get_vec_or<core::real_t, 3>(geom.value(), "max"));
            }
            else if (*gt == "Cylinder")
            {
                auto c = core::get_vec_or<core::real_t, 3>(geom.value(), "center");
                core::real_t r = core::get_val_or<core::real_t>(geom.value(), "radius", 0.0f);
                core::real_t h = core::get_val_or<core::real_t>(geom.value(), "height", 0.0f);
                std::string s_ax = core::get_val_or<std::string>(geom.value(), "axis", "z");
                core::real_t hh = h * 0.5f;
                core::Vector<core::real_t, 3> ext{r, r, r};
                if (s_ax == "x")
                    ext[0] = hh;
                else if (s_ax == "y")
                    ext[1] = hh;
                else
                    ext[2] = hh;
                update_bounds({c[0] - ext[0], c[1] - ext[1], c[2] - ext[2]},
                              {c[0] + ext[0], c[1] + ext[1], c[2] + ext[2]});
            }
            else if (*gt == "Sphere")
            {
                auto c = core::get_vec_or<core::real_t, 3>(geom.value(), "center");
                core::real_t r = core::get_val_or<core::real_t>(geom.value(), "radius", 0.0f);
                update_bounds({c[0] - r, c[1] - r, c[2] - r}, {c[0] + r, c[1] + r, c[2] + r});
            }
            else if (*gt == "STL")
            {
                // 网格的包围盒就是该 zone 的几何范围；读一次文件即可，
                // 与编译阶段建立 BVH 的解析互不影响。
                const std::string file =
                    core::get_val_or<std::string>(geom.value(), "file", std::string{});
                if (file.empty())
                    continue;
                const auto stl = STLParser::parse_binary(file);
                if (stl.triangles.empty())
                    continue;
                auto placed = stl;
                const auto offset = core::get_vec_or<core::real_t, 3>(geom.value(), "translate");
                if (offset[0] != 0.0f || offset[1] != 0.0f || offset[2] != 0.0f)
                    translate(placed, offset);
                update_bounds(placed.min_bound, placed.max_bound);
            }
        }

        if (!found)
        {
            OPENCAL_DEBUG("compute_grid: no finite zones found in config");
            return g;
        }
        g.domain_min = vmin;

        auto round_up = [spacing_value](core::real_t lower, core::real_t upper) -> core::Index
        {
            // 先在 real_t 中求跨度，再在 double 中除以单元宽度并四舍五入后加 1，
            // 保持跨精度构建下的分辨率计算与整数边界语义一致。
            const core::real_t span = upper - lower;
            const double cell_count =
                static_cast<double>(span) / static_cast<double>(spacing_value);
            ASSERT_ENSURE(std::isfinite(cell_count) && cell_count >= 0.0, ConfigValidationFailed,
                          "Zones", "zone extent produces a non-finite or negative grid dimension");
            const double rounded_count = std::llround(cell_count) + 1.0;
            ASSERT_ENSURE(rounded_count >= 1.0 &&
                              rounded_count <= static_cast<double>(kMaxGridExtent),
                          ConfigValidationFailed, "Zones",
                          "zone extent produces a grid dimension outside the supported range");
            return std::max<core::Index>(1, static_cast<core::Index>(rounded_count));
        };
        g.Nx = round_up(vmin[0], vmax[0]);
        g.Ny = round_up(vmin[1], vmax[1]);
        g.Nz = round_up(vmin[2], vmax[2]);
        return g;
    }

} // namespace opencal::preprocessing
