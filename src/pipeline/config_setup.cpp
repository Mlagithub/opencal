#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/preprocessing/grid_from_zones.hpp>

#include <paramweave/parameter.h>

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

            const int64_t resolution = paramweave::get<paramweave::DomainResolutionKey>(root_view);
            ASSERT_ENSURE(resolution >= 2, ConfigValidationFailed, "Domain.Resolution",
                          "Domain.Resolution must be >= 2");

            double L0_phys = 0.0;
            bool has_L0 = false;

            // Priority 1: user-specified L0
            if (auto L0_opt = paramweave::get_if_present<paramweave::PhysicsL0Key>(root_view))
            {
                if (*L0_opt > 0)
                {
                    L0_phys = *L0_opt;
                    has_L0 = true;
                    OPENCAL_INFO("L0 from user config: ", L0_phys, " m");
                }
            }

            // Priority 2: auto-detect from zone geometry
            auto zones_obj = paramweave::get_if_present<paramweave::ZonesKey>(root_view);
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
                            auto gt =
                                paramweave::get_if_present<paramweave::ZonesAnyGeometryTypeKey>(
                                    zv.value());
                            if (!gt || *gt == "Plane")
                                continue;
                            if (*gt == "Box")
                            {
                                auto lower_cfg =
                                    paramweave::get_if_present<paramweave::ZonesAnyGeometryMinKey>(
                                        zv.value());
                                auto upper_cfg =
                                    paramweave::get_if_present<paramweave::ZonesAnyGeometryMaxKey>(
                                        zv.value());
                                if (!lower_cfg || !upper_cfg)
                                    continue;
                                const auto lower =
                                    core::Vector<core::real_t, 3>::from_config(*lower_cfg);
                                const auto upper =
                                    core::Vector<core::real_t, 3>::from_config(*upper_cfg);
                                for (int j = 0; j < 3; ++j)
                                {
                                    vmin[j] = std::min(vmin[j], lower[j]);
                                    vmax[j] = std::max(vmax[j], upper[j]);
                                }
                            }
                            else if (*gt == "Cylinder")
                            {
                                const auto c = core::Vector<core::real_t, 3>::from_config(
                                    paramweave::get_if_present<
                                        paramweave::ZonesAnyGeometryCenterKey>(zv.value())
                                        .value_or(std::vector<double>{}));
                                const core::real_t r = static_cast<core::real_t>(
                                    paramweave::get_if_present<
                                        paramweave::ZonesAnyGeometryRadiusKey>(zv.value())
                                        .value_or(0.0));
                                const core::real_t h = static_cast<core::real_t>(
                                    paramweave::get_if_present<
                                        paramweave::ZonesAnyGeometryHeightKey>(zv.value())
                                        .value_or(0.0));
                                core::real_t hh = h * 0.5f;
                                core::Vector<core::real_t, 3> ext{r, r, r};
                                ext[axis_index(
                                    paramweave::get_or_default<paramweave::ZonesAnyGeometryAxisKey>(
                                        zv.value()))] = hh;
                                for (int j = 0; j < 3; ++j)
                                {
                                    vmin[j] = std::min(vmin[j], c[j] - ext[j]);
                                    vmax[j] = std::max(vmax[j], c[j] + ext[j]);
                                }
                            }
                            else if (*gt == "Sphere")
                            {
                                const auto c = core::Vector<core::real_t, 3>::from_config(
                                    paramweave::get_if_present<
                                        paramweave::ZonesAnyGeometryCenterKey>(zv.value())
                                        .value_or(std::vector<double>{}));
                                const core::real_t r = static_cast<core::real_t>(
                                    paramweave::get_if_present<
                                        paramweave::ZonesAnyGeometryRadiusKey>(zv.value())
                                        .value_or(0.0));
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
                const auto size = core::Vector<core::real_t, 3>::from_config(
                    paramweave::get_or_default<paramweave::DomainSizeKey>(root_view));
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
            // later entries of a string sequence is not reliable, and YAML 1.1 resolves
            // the scalar "y"/"Y" to a boolean that must still mean the y axis.
            if (auto periodic = root_view.lookup(paramweave::DomainPeriodicKey::path))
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

                units.u_lb =
                    paramweave::get_or_default<paramweave::PhysicsLatticevelocityKey>(root_view);

                if (auto re = paramweave::get_if_present<paramweave::PhysicsReKey>(root_view);
                    re && *re > 0.0)
                {
                    units.has_re = true;
                    units.Re = *re;
                }

                // Palabos measures Re against a physical length.  Default it
                // to L0 so a single Physics.L0 is enough for a body in a flow.
                auto re_length =
                    paramweave::get_if_present<paramweave::PhysicsRelengthKey>(root_view);
                units.ReLength = (re_length && *re_length > 0.0) ? *re_length : units.L0;

                if (auto u0 = paramweave::get_if_present<paramweave::PhysicsReferencevelocityKey>(
                        root_view);
                    u0 && *u0 > 0.0)
                    units.U0 = *u0;

                if (units.has_re)
                {
                    ASSERT_ENSURE(units.dx > 0.0, ConfigValidationFailed, "Physics.Re",
                                  "Physics.Re needs a resolved grid: check "
                                  "Domain.Resolution and Physics.L0");
                    ASSERT_ENSURE(units.ReLength > 0.0, ConfigValidationFailed, "Physics.ReLength",
                                  "Physics.ReLength must be > 0");
                    units.nu_lat = units.u_lb * units.L_re_lat() / units.Re;
                }

                if (units.U0 > 0.0 && units.dx > 0.0)
                    units.dt = units.dx * units.u_lb / units.U0;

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
                paramweave::get_or_default<paramweave::ExecutionMaxstepsKey>(root_view);
            config.stability_check_interval = paramweave::get_or_default<
                paramweave::ExecutionCommunicationStabilitycheckintervalKey>(root_view);

            {
                const auto backend =
                    paramweave::get_or_default<paramweave::ExecutionBackendKey>(root_view);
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
            config.threads = static_cast<int>(
                paramweave::get_or_default<paramweave::ExecutionThreadsKey>(root_view));
            if (config.threads < 0)
                config.threads = 0;

            // 后台写盘线程数：负值按同步处理，避免无意义的线程创建失败。
            config.io_threads = static_cast<int>(
                paramweave::get_or_default<paramweave::ExecutionIothreadsKey>(root_view));
            if (config.io_threads < 0)
                config.io_threads = 0;

            if (root_view.lookup(paramweave::ExecutionConvergenceKey::path))
            {
                if (!paramweave::get_or_default<paramweave::ExecutionConvergenceEnabledKey>(
                        root_view))
                {
                    config.convergence.config = std::monostate{};
                }
                else
                {
                    config.convergence.interval = static_cast<core::Index>(
                        paramweave::get_or_default<paramweave::ExecutionConvergenceIntervalKey>(
                            root_view));

                    const auto mode =
                        paramweave::get_or_default<paramweave::ExecutionConvergenceModeKey>(
                            root_view);
                    if (mode == "Statistics")
                    {
                        config.convergence.config = StatisticsConvergence{
                            static_cast<core::Index>(
                                paramweave::get_or_default<
                                    paramweave::ExecutionConvergenceWindowsizeKey>(root_view)),
                            static_cast<core::real_t>(
                                paramweave::get_or_default<
                                    paramweave::ExecutionConvergenceToleranceKey>(root_view))};
                    }
                    else if (mode == "Trend")
                    {
                        config.convergence.config = TrendConvergence{
                            static_cast<core::real_t>(
                                paramweave::get_or_default<
                                    paramweave::ExecutionConvergenceFactorKey>(root_view)),
                            static_cast<core::Index>(
                                paramweave::get_or_default<
                                    paramweave::ExecutionConvergenceWarmupKey>(root_view))};
                    }
                    else
                    {
                        config.convergence.config = AbsoluteConvergence{static_cast<core::real_t>(
                            paramweave::get_or_default<
                                paramweave::ExecutionConvergenceToleranceKey>(root_view))};
                    }
                }
            }

            if (root_view.lookup(paramweave::ExecutionCheckpointKey::path))
            {
                config.checkpoint.enabled =
                    paramweave::get_or_default<paramweave::ExecutionCheckpointEnabledKey>(
                        root_view);
                config.checkpoint.restart =
                    paramweave::get_or_default<paramweave::ExecutionCheckpointRestartKey>(
                        root_view);
                config.checkpoint.interval = static_cast<core::Index>(
                    paramweave::get_or_default<paramweave::ExecutionCheckpointIntervalKey>(
                        root_view));
                config.checkpoint.keep = static_cast<int>(
                    paramweave::get_or_default<paramweave::ExecutionCheckpointKeepKey>(root_view));
                config.checkpoint.directory =
                    paramweave::get_or_default<paramweave::ExecutionCheckpointDirectoryKey>(
                        root_view);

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
            paramweave::get_or_default<paramweave::PhysicsRepresentationKey>(root_view);
        ASSERT_ENSURE(representation_name == "Pdf" || representation_name == "Moment",
                      ConfigValidationFailed, "Physics.Representation",
                      "Unknown representation: " + representation_name);
        config.representation =
            representation_name == "Moment" ? RepresentationKind::Moment : RepresentationKind::Pdf;

        apply_setup(config, root_view);
        return config;
    }

} // namespace opencal
