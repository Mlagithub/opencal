// ============================================================================
//  simulation.cpp — facade: lifecycle + run loop only
// ============================================================================
//
//  Compilation lives in compile_case.cpp.  This file deliberately contains no
//  preprocessing, MPI, storage or scheme-building code.

#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/model_registry.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/pipeline/scheme_registry.hpp>
#include <OpenCAL/pipeline/simulation.hpp>

#include "compile_case.hpp"

#include <filesystem>
#include <iomanip>
#include <sstream>

namespace opencal
{

    Simulation Simulation::from_yaml(cfg::View root_view,
                                     const std::string &name,
                                     const std::string &output_dir)
    {
        // Thin common config: typed values every stage shares, plus the
        // raw root view that components read their own parameters from.
        Config config = Config::from_yaml(root_view, name);

        ASSERT_ENSURE(pipeline::is_combination_supported(config.representation,
                                                         config.scheme),
                      ConfigValidationFailed,
                      "Physics.Representation/Physics.Scheme",
                      "Representation and scheme are incompatible");

        Simulation sim;
        sim.config_ = std::move(config);
        sim.output_dir_ = output_dir;
        return sim;
    }

    void Simulation::compile()
    {
        // The assembly is heap-owned so its address is stable for the whole
        // run: MpiHaloExchange and API observers keep raw references to it,
        // and moving the Simulation must not invalidate them.
        assembly_ = std::make_shared<SimulationAssembly>();

        const std::string model_name = core::get_val_or<std::string>(
            config_.root, "Physics.Model", "IsothermalFlow");
        auto model = ModelRegistry::instance().create(model_name, config_.root);
        ASSERT_ENSURE(model != nullptr, ConfigValidationFailed, "Physics.Model",
                      "Unknown model: " + model_name);
        OPENCAL_INFO("Physics model: ", model->name());

        compile_case(config_, *model, *assembly_, output_dir_);
    }

    void Simulation::report(core::Index num_nodes, core::Index steps) const
    {
        double wall_s = timer_.elapsed_seconds();
        double mlups = (wall_s > 0.0)
            ? static_cast<double>(num_nodes) * static_cast<double>(steps) * 1e-6 / wall_s
            : 0.0;

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2) << wall_s << "s"
            << ", MLUPS: " << std::setprecision(1) << mlups
            << ", steps: " << static_cast<long long>(steps);

        OPENCAL_INFO("=== Simulation finished: ", oss.str(), " ===");
    }

    void Simulation::initialize()
    {
        if (assembly_)
            return;

        namespace fs = std::filesystem;
        fs::create_directories(output_dir_);
        init_lbm_logger(output_dir_ + "/" + config_.name + ".log");
        OPENCAL_INFO("=== Case: ", config_.name, " ===");

        try
        {
            compile();
        }
        catch (...)
        {
            assembly_.reset();
            throw;
        }

        auto &sim = *assembly_;

        // Termination predicates are owned by the driver (the single place
        // that decides converged/diverged).  Publish the committed initial
        // state so interval observers record step 0 exactly once.
        if (sim.scheme)
            sim.driver->observe_initial(sim.scheme->step_index(),
                                        sim.scheme->current_parity());

        timer_.start();
    }

    bool Simulation::step()
    {
        if (!assembly_ || !assembly_->scheme)
            return false;

        auto &sim = *assembly_;
        const core::Index before = sim.driver->current_step();
        const pipeline::StepOutcome outcome =
            sim.driver->execute_step(*sim.scheme);

        // A stop reason is reported by the driver; no progress also ends the
        // staged run instead of spinning on a rejected step.
        if (outcome.reason != StopReason::None)
            return false;
        return sim.driver->current_step() > before;
    }

    bool Simulation::run_to(core::Index target_step)
    {
        initialize();

        auto &sim = *assembly_;
        while (sim.driver->current_step() < target_step)
        {
            if (!step())
                return false;
        }
        return true;
    }

    void Simulation::run()
    {
        initialize();

        auto &sim = *assembly_;
        const core::Index max_steps =
            static_cast<core::Index>(config_.max_steps);
        const core::Index log_interval =
            static_cast<core::Index>(config_.log_interval);

        OPENCAL_INFO("Starting main loop: ", static_cast<long long>(max_steps),
                     " steps, log every ", static_cast<long long>(log_interval));
        run_to(max_steps);

        observers::write_run_manifest(sim, output_dir_);

        this->report(
            sim.index_lists ? sim.index_lists->fluid().size()
                            : config_.grid.num_nodes(),
            sim.driver->current_step());
        OPENCAL_INFO("Simulation '", config_.name, "' finished at step ",
                     static_cast<long long>(sim.driver->current_step()));
    }

} // namespace opencal
