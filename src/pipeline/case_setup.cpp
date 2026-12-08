#include <OpenCAL/pipeline/case_setup.hpp>

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/preprocessing/grid_from_zones.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <optional>
#include <variant>

namespace opencal {

void apply_case_setup(SimulationSpec &setup, cfg::View root_view)
{

    int64_t resolution = core::get_val_or<int64_t>(root_view, "Domain.Resolution", 0);
    ASSERT_ENSURE(resolution >= 2, ConfigValidationFailed, "Domain.Resolution",
                  "Domain.Resolution must be >= 2");

    double L0_phys = 0.0;
    bool has_L0 = false;

    // Priority 1: user-specified L0
    auto phys_view = root_view.subobj("Physics");
    if (phys_view)
    {
        auto L0_opt = core::get_opt<double>(phys_view.value(), "L0");
        if (L0_opt && *L0_opt > 0)
        {
            L0_phys = *L0_opt;
            has_L0 = true;
            OPENCAL_INFO("L0 from user config: ", L0_phys, " m");
        }
    }

    // Priority 2: auto-detect from zone geometry
    auto zones_obj = root_view.subobj("Zones");
    if (!has_L0 && zones_obj)
    {
        auto detected = preprocessing::detect_L0_from_zones(*zones_obj);
        if (detected)
        {
            L0_phys = *detected;
            has_L0 = true;
        }
    }

    // Compute grid from zones
    if (zones_obj)
    {
        auto zones_arr = zones_obj->array_view();
        if (zones_arr && zones_arr->size() > 0)
        {
            if (!has_L0)
            {
                core::Vector<core::real_t, 3> vmin{1e30f, 1e30f, 1e30f};
                core::Vector<core::real_t, 3> vmax{-1e30f, -1e30f, -1e30f};
                for (size_t i = 0; i < zones_arr->size(); ++i)
                {
                    auto zv = zones_obj->at(i);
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
                        auto lo = core::get_vec_or<core::real_t, 3>(geom.value(), "min");
                        auto hi = core::get_vec_or<core::real_t, 3>(geom.value(), "max");
                        for (int j = 0; j < 3; ++j)
                        {
                            vmin[j] = std::min(vmin[j], lo[j]);
                            vmax[j] = std::max(vmax[j], hi[j]);
                        }
                    }
                    else if (*gt == "Cylinder")
                    {
                        auto c = core::get_vec_or<core::real_t, 3>(geom.value(), "center");
                        core::real_t r = core::get_val_or<core::real_t>(geom.value(), "radius", 0.0f);
                        core::real_t h = core::get_val_or<core::real_t>(geom.value(), "height", 0.0f);
                        core::real_t hh = h * 0.5f;
                        core::Vector<core::real_t, 3> ext{r, r, r};
                        ext[core::axis_index(core::get_val_or<std::string>(geom.value(), "axis", "z"))] = hh;
                        for (int j = 0; j < 3; ++j)
                        {
                            vmin[j] = std::min(vmin[j], c[j] - ext[j]);
                            vmax[j] = std::max(vmax[j], c[j] + ext[j]);
                        }
                    }
                    else if (*gt == "Sphere")
                    {
                        auto c = core::get_vec_or<core::real_t, 3>(geom.value(), "center");
                        core::real_t r = core::get_val_or<core::real_t>(geom.value(), "radius", 0.0f);
                        for (int j = 0; j < 3; ++j)
                        {
                            vmin[j] = std::min(vmin[j], c[j] - r);
                            vmax[j] = std::max(vmax[j], c[j] + r);
                        }
                    }
                }
                if (vmin[0] < 1e29f)
                {
                    double ex = static_cast<double>(vmax[0] - vmin[0]);
                    double ey = static_cast<double>(vmax[1] - vmin[1]);
                    double ez = static_cast<double>(vmax[2] - vmin[2]);
                    L0_phys = ex;
                    if (ey > L0_phys)
                        L0_phys = ey;
                    if (ez > L0_phys)
                        L0_phys = ez;
                    has_L0 = true;
                    OPENCAL_INFO("L0 from domain extent: ", L0_phys, " m");
                }
            }
            ASSERT_ENSURE(has_L0, ConfigValidationFailed, "Physics.L0",
                          "All dimensions are periodic or no zones found — specify Physics.L0");

            setup.grid = preprocessing::compute_grid(*zones_obj, resolution, L0_phys);
        }
    }

    // Explicit domain extent for zone-less (e.g. fully periodic) cases
    if (setup.grid.num_nodes() == 0)
    {
        auto size = core::get_vec_or<core::real_t, 3>(
            root_view, "Domain.Size", core::Vector<core::real_t, 3>{});
        if (size[0] > 0 || size[1] > 0 || size[2] > 0)
        {
            ASSERT_ENSURE(has_L0, ConfigValidationFailed, "Domain.Size",
                          "Domain.Size requires Physics.L0");
            core::real_t dx_val =
                static_cast<core::real_t>(L0_phys / static_cast<double>(resolution));
            setup.grid.dx = {dx_val, dx_val, dx_val};
            setup.grid.domain_min = {0, 0, 0};
            auto cells = [dx_val](core::real_t len) {
                if (len <= 0)
                    return core::Index(1);
                return std::max<core::Index>(
                    1, static_cast<core::Index>(
                           std::llround(static_cast<double>(len / dx_val))));
            };
            setup.grid.Nx = cells(size[0]);
            setup.grid.Ny = cells(size[1]);
            setup.grid.Nz = cells(size[2]);
            OPENCAL_INFO("compute_grid: Domain.Size=[", size[0], ", ", size[1], ", ",
                         size[2], "] → ", setup.grid.Nx, "x", setup.grid.Ny,
                         "x", setup.grid.Nz);
        }
    }

    // Periodicity.  Read the frozen array directly: element-wise View::get on
    // later entries of a string sequence is not reliable.
    if (auto periodic = root_view.lookup("Domain.Periodic"))
    {
        if (auto per_arr = periodic->array_view())
        {
            for (std::size_t i = 0; i < per_arr->size(); ++i)
            {
                const auto &value = (*per_arr)[i];
                // YAML 1.1 resolves the scalar "y"/"Y" to a boolean.  In a
                // periodic-axis list that boolean can only mean the y axis, so
                // accept it and warn; new files should write "y-axis".
                if (const auto *flag = std::get_if<bool>(&value))
                {
                    if (*flag)
                    {
                        setup.grid.per_y = true;
                        OPENCAL_WARN("Domain.Periodic: 'y' is read as a YAML "
                                     "boolean; treating it as the y axis "
                                     "(prefer 'y-axis')");
                    }
                    continue;
                }
                const auto *ax = std::get_if<std::string>(&value);
                if (ax == nullptr)
                    continue;
                if (*ax == "x" || *ax == "X" || *ax == "x-axis" || *ax == "xaxis")
                    setup.grid.per_x = true;
                if (*ax == "y" || *ax == "Y" || *ax == "y-axis" || *ax == "yaxis")
                    setup.grid.per_y = true;
                if (*ax == "z" || *ax == "Z" || *ax == "z-axis" || *ax == "zaxis")
                    setup.grid.per_z = true;
            }
        }
    }

    // 4. Derive physics (models compute tau etc. internally in init_fields)

    // 5. Execution spec (includes Backend, Convergence, Observers)
    setup.execution = ExecutionSpec::from_view(root_view);

    // 6. InitialCondition — ordered list; default is ModelDefault (no-op).
    setup.init_conditions = parse_initial_conditions(root_view);
}

std::vector<InitialConditionSpec> parse_initial_conditions(cfg::View root_view)
{
    std::vector<InitialConditionSpec> result;

    auto parse_one = [](cfg::View view) {
        InitialConditionSpec spec;
        spec.type = core::get_val_or<std::string>(view, "type", "ModelDefault");
        spec.params = view;

        auto region =
            core::get_val_or<std::string>(view, "region", "all");
        std::transform(region.begin(), region.end(), region.begin(),
                       [](unsigned char c) { return std::tolower(c); });
        spec.region = (region == "fluid")
                          ? initialization::InitRegion::Fluid
                          : initialization::InitRegion::All;
        return spec;
    };

    auto init_view = root_view.subobj("InitialCondition");
    if (!init_view)
    {
        result.push_back(InitialConditionSpec{});
        return result;
    }

    auto conditions = init_view->subobj("conditions");
    if (conditions)
    {
        auto array = conditions->array_view();
        if (array && array->size() > 0)
        {
            for (size_t i = 0; i < array->size(); ++i)
            {
                auto item = conditions->at(i);
                if (item)
                    result.push_back(parse_one(item.value()));
            }
            if (result.empty())
                result.push_back(InitialConditionSpec{});
            return result;
        }
    }

    result.push_back(parse_one(init_view.value()));
    return result;
}

} // namespace opencal
