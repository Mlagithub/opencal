#include "convergence_builder.hpp"

#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/observers/statistics_convergence_monitor.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <paramweave/parameter.h>

#include <filesystem>
#include <memory>
#include <utility>
#include <variant>

namespace opencal::pipeline
{

    namespace
    {

        template <class... Ts> struct overloaded : Ts...
        {
            using Ts::operator()...;
        };
        template <class... Ts> overloaded(Ts...) -> overloaded<Ts...>;

        std::string resolve_path(const std::string &configured, const std::string &output_dir,
                                 const char *default_name)
        {
            std::string name = configured.empty() ? default_name : configured;
            std::filesystem::path p(name);
            if (p.is_relative() && !output_dir.empty())
                p = std::filesystem::path(output_dir) / p;
            return p.string();
        }

    } // namespace

    void compile_convergence(const Config &spec, cfg::View root, SimulationAssembly &sim,
                             std::vector<observers::SampleTarget> samples,
                             const std::string &output_dir, Observation &observations)
    {
        if (std::holds_alternative<std::monostate>(spec.convergence.config))
            return;
        if (!sim.driver || samples.empty())
            return;

        core::Index interval = spec.convergence.interval;
        if (interval == 0)
            interval = 100;

        const std::string configured_path =
            paramweave::get_if_present<paramweave::ExecutionConvergenceOutputpathKey>(root)
                .value_or(std::string{});
        const core::Index warmup = static_cast<core::Index>(
            paramweave::get_or_default<paramweave::ExecutionConvergenceWarmupKey>(root));

        // 每个分支只创建一个监控，样例可以整体移动进去。
        std::visit(
            overloaded{
                [&](const std::monostate &)
                {
                    // convergence disabled
                },
                [&](const AbsoluteConvergence &config)
                {
                    auto cm = std::make_shared<observers::ConvergenceMonitor>(
                        std::move(samples), interval, config.tolerance);
                    cm->set_warmup_steps(warmup);
                    cm->set_csv_output(resolve_path(configured_path, output_dir, "residual.csv"));
                    observations.add(cm, interval);
                    sim.driver->set_convergence_monitor(cm);
                },
                [&](const TrendConvergence &config)
                {
                    auto cm = std::make_shared<observers::ConvergenceMonitor>(
                        std::move(samples), interval, core::real_t(1e-6));
                    cm->enable_trend_mode(config.factor, 3, config.warmup);
                    cm->set_csv_output(resolve_path(configured_path, output_dir, "residual.csv"));
                    observations.add(cm, interval);
                    sim.driver->set_convergence_monitor(cm);
                },
                [&](const StatisticsConvergence &config)
                {
                    auto sm = std::make_shared<observers::StatisticsConvergenceMonitor>(
                        std::move(samples), interval, config.window_size, config.tolerance, warmup);
                    if (!configured_path.empty())
                        sm->enable_csv_output(
                            resolve_path(configured_path, output_dir, "convergence.csv"));
                    observations.add(sm, interval);
                    sim.driver->set_statistics_monitor(sm);
                }},
            spec.convergence.config);
    }

} // namespace opencal::pipeline
