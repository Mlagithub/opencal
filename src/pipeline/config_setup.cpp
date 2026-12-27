#include <OpenCAL/core/config.hpp>

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/preprocessing/grid_from_zones.hpp>

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <variant>

namespace opencal
{
    namespace
    {
        void apply_setup(Config &config, cfg::View root_view)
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
                                auto lower = core::get_vec_or<core::real_t, 3>(geom.value(), "min");
                                auto upper = core::get_vec_or<core::real_t, 3>(geom.value(), "max");
                                for (int j = 0; j < 3; ++j)
                                {
                                    vmin[j] = std::min(vmin[j], lower[j]);
                                    vmax[j] = std::max(vmax[j], upper[j]);
                                }
                            }
                            else if (*gt == "Cylinder")
                            {
                                auto c = core::get_vec_or<core::real_t, 3>(geom.value(), "center");
                                core::real_t r =
                                    core::get_val_or<core::real_t>(geom.value(), "radius", 0.0f);
                                core::real_t h =
                                    core::get_val_or<core::real_t>(geom.value(), "height", 0.0f);
                                core::real_t hh = h * 0.5f;
                                core::Vector<core::real_t, 3> ext{r, r, r};
                                ext[core::axis_index(
                                    core::get_val_or<std::string>(geom.value(), "axis", "z"))] = hh;
                                for (int j = 0; j < 3; ++j)
                                {
                                    vmin[j] = std::min(vmin[j], c[j] - ext[j]);
                                    vmax[j] = std::max(vmax[j], c[j] + ext[j]);
                                }
                            }
                            else if (*gt == "Sphere")
                            {
                                auto c = core::get_vec_or<core::real_t, 3>(geom.value(), "center");
                                core::real_t r =
                                    core::get_val_or<core::real_t>(geom.value(), "radius", 0.0f);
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
                    ASSERT_ENSURE(
                        has_L0, ConfigValidationFailed, "Physics.L0",
                        "All dimensions are periodic or no zones found — specify Physics.L0");

                    config.grid = preprocessing::compute_grid(*zones_obj, resolution, L0_phys);
                }
            }

            // Explicit domain extent for zone-less (e.g. fully periodic) cases
            if (config.grid.Nx == 0)
            {
                auto size = core::get_vec_or<core::real_t, 3>(root_view, "Domain.Size",
                                                              core::Vector<core::real_t, 3>{});
                if (size[0] > 0 || size[1] > 0 || size[2] > 0)
                {
                    ASSERT_ENSURE(has_L0, ConfigValidationFailed, "Domain.Size",
                                  "Domain.Size requires Physics.L0");
                    const double spacing_double = L0_phys / static_cast<double>(resolution);
                    ASSERT_ENSURE(std::isfinite(spacing_double) && spacing_double > 0.0,
                                  ConfigValidationFailed, "Domain.Size",
                                  "Domain.Size cannot resolve a positive cell width");
                    const core::real_t spacing_value = static_cast<core::real_t>(spacing_double);
                    config.grid.dx = {spacing_value, spacing_value, spacing_value};
                    config.grid.domain_min = {0, 0, 0};
                    auto cells = [spacing_double](core::real_t len) -> core::Index
                    {
                        if (len <= 0)
                            return core::Index(1);
                        const double ratio = static_cast<double>(len) / spacing_double;
                        ASSERT_ENSURE(
                            std::isfinite(ratio) && ratio <= static_cast<double>(kMaxGridExtent),
                            ConfigValidationFailed, "Domain.Size",
                            "Domain.Size produces a grid extent outside the supported range");
                        const double rounded = static_cast<double>(std::llround(ratio));
                        ASSERT_ENSURE(
                            rounded >= 1.0 && rounded <= static_cast<double>(kMaxGridExtent),
                            ConfigValidationFailed, "Domain.Size",
                            "Domain.Size produces a grid extent outside the supported range");
                        return static_cast<core::Index>(rounded);
                    };
                    config.grid.Nx = cells(size[0]);
                    config.grid.Ny = cells(size[1]);
                    config.grid.Nz = cells(size[2]);
                    OPENCAL_INFO("compute_grid: Domain.Size=[", size[0], ", ", size[1], ", ",
                                 size[2], "] → ", config.grid.Nx, "x", config.grid.Ny, "x",
                                 config.grid.Nz);
                }
            }

            validate_grid_spec(config.grid);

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
                                config.grid.per_y = true;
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
                            config.grid.per_x = true;
                        if (*ax == "y" || *ax == "Y" || *ax == "y-axis" || *ax == "yaxis")
                            config.grid.per_y = true;
                        if (*ax == "z" || *ax == "Z" || *ax == "z-axis" || *ax == "zaxis")
                            config.grid.per_z = true;
                    }
                }
            }

            // ── Unit system: the single owner of dx / dt / nu / tau ──────────
            // Palabos IncomprFlowParam convention.  Built once here, after the
            // grid exists, and consumed by every physics model through
            // Config::units — no model re-derives these numbers.
            {
                auto &units = config.units;
                units.L0 = L0_phys;
                units.resolution = static_cast<int>(resolution);

                double spacing_value = static_cast<double>(config.grid.dx[0]);
                if (!(spacing_value > 0.0) && L0_phys > 0.0)
                    spacing_value = L0_phys / static_cast<double>(resolution);
                units.dx = spacing_value;

                if (phys_view)
                {
                    const cfg::View &pv = phys_view.value();
                    units.u_lb =
                        core::get_val_or<double>(pv, "LatticeVelocity", core::DEFAULT_U_LBM);

                    if (auto re = core::get_opt<double>(pv, "Re"); re && *re > 0.0)
                    {
                        units.has_re = true;
                        units.Re = *re;
                    }

                    // Palabos measures Re against a physical length.  Default it
                    // to L0 so a single Physics.L0 is enough for a body in a flow.
                    auto re_length = core::get_opt<double>(pv, "ReLength");
                    units.ReLength = (re_length && *re_length > 0.0) ? *re_length : units.L0;

                    if (auto u0 = core::get_opt<double>(pv, "ReferenceVelocity"); u0 && *u0 > 0.0)
                        units.U0 = *u0;

                    if (units.has_re)
                    {
                        ASSERT_ENSURE(units.dx > 0.0, ConfigValidationFailed, "Physics.Re",
                                      "Physics.Re needs a resolved grid: check "
                                      "Domain.Resolution and Physics.L0");
                        ASSERT_ENSURE(units.ReLength > 0.0, ConfigValidationFailed,
                                      "Physics.ReLength", "Physics.ReLength must be > 0");
                        units.nu_lat = units.u_lb * units.L_re_lat() / units.Re;
                    }

                    if (units.U0 > 0.0 && units.dx > 0.0)
                        units.dt = units.dx * units.u_lb / units.U0;
                }

                ASSERT_ENSURE(units.u_lb > 0.0 && units.u_lb < core::MAX_U_LBM,
                              ConfigValidationFailed, "Physics.LatticeVelocity",
                              "Physics.LatticeVelocity must be in (0, cs)");

                if (units.resolved())
                {
                    if (units.dt > 0.0)
                        OPENCAL_INFO("units: dx=", units.dx, " m, dt=", units.dt,
                                     " s, u_lb=", units.u_lb, ", nu_lat=", units.nu_lat,
                                     ", tau=", units.tau(), ", Re=", units.has_re ? units.Re : 0.0,
                                     ", ReLength=", units.ReLength, " m, Ma=", units.Mach());
                    else
                        OPENCAL_INFO("units: dx=", units.dx, " m, u_lb=", units.u_lb,
                                     ", nu_lat=", units.nu_lat, ", tau=", units.tau(),
                                     ", Re=", units.has_re ? units.Re : 0.0,
                                     ", ReLength=", units.ReLength, " m, Ma=", units.Mach(),
                                     " (dt undefined: set Physics.ReferenceVelocity)");
                }
            }

            // 4. Execution controls — the typed part of the thin common config.
            //    Component-specific parameters (observers, boundaries, initial
            //    conditions, physics) stay in `config.root` for the owning component.
            config.max_steps =
                core::get_val_or<int64_t>(root_view, "Execution.MaxSteps", config.max_steps);
            config.stability_check_interval = core::get_val_or<int64_t>(
                root_view, "Execution.Communication.StabilityCheckInterval",
                config.stability_check_interval);

            {
                const auto backend =
                    core::get_val_or<std::string>(root_view, "Execution.Backend", "CpuSerial");
                if (backend == "CpuSerial")
                    config.backend = BackendKind::CpuSerial;
                else if (backend == "CpuOmp")
                    config.backend = BackendKind::CpuOmp;
                else if (backend == "Cuda")
                    config.backend = BackendKind::Cuda;
                else
                    ASSERT_ENSURE(false, ConfigValidationFailed, "Execution.Backend",
                                  "Unknown backend '" + backend +
                                      "'; valid values: CpuSerial, CpuOmp, Cuda");
            }

            // Thread count is only meaningful for the OpenMP backend; a negative
            // value falls back to the runtime default.
            config.threads =
                static_cast<int>(core::get_val_or<int64_t>(root_view, "Execution.Threads", 0));
            if (config.threads < 0)
                config.threads = 0;

            // 后台写盘线程数：负值按同步处理，避免无意义的线程创建失败。
            config.io_threads =
                static_cast<int>(core::get_val_or<int64_t>(root_view, "Execution.IOThreads", 1));
            if (config.io_threads < 0)
                config.io_threads = 0;

            if (auto cv = root_view.lookup("Execution.Convergence"))
            {
                const auto &value = cv.value();
                if (!core::get_val_or<bool>(value, "Enabled", true))
                {
                    config.convergence.config = std::monostate{};
                }
                else
                {
                    const ConvergenceSpec convergence_defaults;
                    config.convergence.interval =
                        static_cast<core::Index>(core::get_val_or<int64_t>(
                            value, "Interval", convergence_defaults.interval));

                    const StatisticsConvergence statistics_defaults;
                    const TrendConvergence trend_defaults;
                    const AbsoluteConvergence absolute_defaults;
                    const auto mode = core::get_val_or<std::string>(value, "Mode", "Absolute");
                    if (mode == "Statistics")
                    {
                        config.convergence.config = StatisticsConvergence{
                            static_cast<core::Index>(core::get_val_or<int64_t>(
                                value, "WindowSize", statistics_defaults.window_size)),
                            core::get_val_or<core::real_t>(value, "Tolerance",
                                                           statistics_defaults.tolerance)};
                    }
                    else if (mode == "Trend")
                    {
                        config.convergence.config = TrendConvergence{
                            core::get_val_or<core::real_t>(value, "Factor", trend_defaults.factor),
                            static_cast<core::Index>(
                                core::get_val_or<int64_t>(value, "Warmup", trend_defaults.warmup))};
                    }
                    else
                    {
                        config.convergence.config =
                            AbsoluteConvergence{core::get_val_or<core::real_t>(
                                value, "Tolerance", absolute_defaults.tolerance)};
                    }
                }
            }

            if (auto ck = root_view.lookup("Execution.Checkpoint"))
            {
                const auto &value = ck.value();
                const CheckpointSpec checkpoint_defaults;
                config.checkpoint.enabled = core::get_val_or<bool>(value, "Enabled", false);
                config.checkpoint.restart = core::get_val_or<bool>(value, "Restart", false);
                config.checkpoint.interval = static_cast<core::Index>(
                    core::get_val_or<int64_t>(value, "Interval", checkpoint_defaults.interval));
                config.checkpoint.keep =
                    static_cast<int>(core::get_val_or<int64_t>(value, "Keep", 3));
                config.checkpoint.directory =
                    core::get_val_or<std::string>(value, "Directory", "checkpoints");

                ASSERT_ENSURE(config.checkpoint.interval > 0, ConfigValidationFailed,
                              "Execution.Checkpoint.Interval",
                              "checkpoint interval must be at least one step");
                ASSERT_ENSURE(config.checkpoint.keep >= 0, ConfigValidationFailed,
                              "Execution.Checkpoint.Keep", "checkpoint Keep must not be negative");
            }
        }
    } // namespace

    Config Config::setup(cfg::View root_view, const std::string &name)
    {
        Config config;
        config.name = name;
        config.root = root_view;

        const auto representation_name =
            core::get_val_or<std::string>(root_view, "Physics.Representation", "Pdf");
        ASSERT_ENSURE(representation_name == "Pdf" || representation_name == "Moment",
                      ConfigValidationFailed, "Physics.Representation",
                      "Unknown representation: " + representation_name);
        config.representation =
            representation_name == "Moment" ? RepresentationKind::Moment : RepresentationKind::Pdf;

        apply_setup(config, root_view);
        return config;
    }

} // namespace opencal
