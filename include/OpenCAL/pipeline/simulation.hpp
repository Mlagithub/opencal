#pragma once
// ============================================================================
//  simulation.hpp — unified LBM simulation API (de-templated)
// ============================================================================
//
//  Usage:
//    auto sim = Simulation::init(params.view(), "cavity");
//    sim.run();
//

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/timer.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/auto_regrid.hpp>
#include <OpenCAL/pipeline/material_spec.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <configweave/config.h>

#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace opencal
{
    namespace dynamics::ibm
    {
        class IbmSweep;
    }

    // ============================================================================
    //  Simulation — de-templated unified API
    // ============================================================================
    class Simulation
    {
      public:
        /// Parse the case, validate the representation/scheme combination and
        /// compile it.  Creating a Simulation has side effects: it creates the
        /// output directory, initialises the logger, runs preprocessing and
        /// allocates storage.
        static Simulation init(cfg::View root_view, const std::string &name,
                               const std::string &output_dir = ".");

        /// 未走 run() 的调用方也要有机会落盘；析构里的收尾不抛异常。
        ~Simulation();

        Simulation(const Simulation &) = delete;
        Simulation &operator=(const Simulation &) = delete;
        Simulation(Simulation &&) = default;
        Simulation &operator=(Simulation &&) = default;

        const Config &config() const
        {
            return config_;
        }
        const std::string &output_dir() const
        {
            return output_dir_;
        }

        /// Advance exactly one step.  Returns false once the run reached a
        /// terminal state (stop condition, rejected step, cancellation or a
        /// device failure); `status()` then names that state.  An exception
        /// escaping the step is classified into `status()` before it is
        /// rethrown, so both the exception and `status()` name the failure.
        bool step();

        /// Advance until `target_step` committed steps have run, or a terminal
        /// state is reached.  Returns the terminal state; Completed means the
        /// target was reached without a stop condition.  This is the library
        /// entry point for staged runs (checkpointing, in-process analysis,
        /// custom drivers).  Exceptions from `step()` propagate unchanged.
        RunStatus run_to(core::Index target_step);

        /// Advance until Execution.MaxSteps, finalize and report.  Returns the
        /// terminal state the CLI maps to its exit code.  Unlike `step()`, this
        /// entry point never lets a step, I/O or device exception escape: it is
        /// classified into the returned RunStatus and `finalize()` still runs so
        /// queued outputs are drained and the manifest is written.
        RunStatus run();

        /// Ask the run to stop at the next step boundary.  The next step()
        /// records RunStatus::Cancelled and returns false.
        void request_cancel()
        {
            cancel_requested_ = true;
        }

        /// True once the run reached a terminal state.
        bool has_status() const
        {
            return status_.has_value();
        }

        /// Terminal state of the run; Completed while the run may still
        /// advance (check has_status()).
        RunStatus status() const
        {
            return status_.value_or(RunStatus::Completed);
        }

        /// 收尾：观察器 finalize → 排空 IO 队列 → 断点保留策略清理。
        /// run() 会调用它；分段驱动（step()/run_to()）的调用方也应显式调用，
        /// 否则 TimeAveragedField 这类累计型观察器不会产出文件。可重复调用，
        /// 返回 false 表示后台写盘失败（已记录 ERROR）。析构会兜底调用一次。
        bool finalize();

        /// Write a snapshot of the committed state at the current step.
        bool save_checkpoint();

        /// Restore the newest snapshot and publish its clock; the next step
        /// continues from the file instead of starting at zero.
        bool restore_checkpoint();

        /// Rigid immersed body description for Multi-Direct Forcing IBM.
        /// A 2D body is a cylinder ring, a 3D body a Fibonacci sphere; both use
        /// the marker weight that makes the regularised delta integrate to the
        /// body surface.
        struct ImmersedBodySpec
        {
            int dimension = 2;
            std::array<core::real_t, 3> center{};
            std::array<core::real_t, 3> linear_velocity{};
            std::array<core::real_t, 3> angular_velocity{};
            core::real_t radius = 1.0;
            /// Marker count; 0 picks 16 (2D) or 42 (3D).
            int markers = 0;
            core::Index block_index = 0;
            std::size_t distribution_index = 0;
            core::real_t dt = 1.0;
            int iterations = 3;
        };

        /// Attach an immersed rigid body to a PDF distribution.  Registers an
        /// `IbmSweep` in the PreCollision phase so the body force lands in the
        /// distribution's force field before collision.  The returned sweep
        /// exposes the latest hydrodynamic wrench and accepts a kinematics
        /// callback for prescribed motion or an external FSI integrator.
        std::shared_ptr<dynamics::ibm::IbmSweep> attach_immersed_body(const ImmersedBodySpec &spec);

        /// Enable automatic dynamic regridding in the step loop.  Every
        /// `config.interval` committed steps the marker drives split/merge +
        /// 2:1 balance + SFC rebalance + payload transfer; `rebuild` is called
        /// with the topology delta to rematerialize blocks and state.
        void enable_auto_regrid(pipeline::AutoRegridConfig config,
                                pipeline::AutoRegridDriver::MarkerFn marker,
                                pipeline::AutoRegridDriver::WeightFn weight = {},
                                pipeline::AutoRegridDriver::RebuildFn rebuild = {});

        const pipeline::AutoRegridDriver *auto_regrid() const
        {
            return auto_regrid_.get();
        }

        /// Compiled state.  Intended for read-only inspection.
        SimulationAssembly &assembly()
        {
            ASSERT_ENSURE(assembly_ != nullptr, InvalidArgument, "Simulation",
                          "assembly() on a moved-from Simulation");
            return *assembly_;
        }
        const SimulationAssembly &assembly() const
        {
            ASSERT_ENSURE(assembly_ != nullptr, InvalidArgument, "Simulation",
                          "assembly() on a moved-from Simulation");
            return *assembly_;
        }

      private:
        Simulation() = default; // private — only init() constructs

        void compile();

        /**
         * @brief Print an end-of-simulation summary to the log.
         *
         * @param num_nodes  Total lattice nodes (active).
         * @param steps      Total time steps executed.
         * @param status     Terminal run state the summary reports.
         */
        void report(core::Index num_nodes, core::Index steps, RunStatus status) const;

        Config config_;
        std::string output_dir_;
        std::shared_ptr<SimulationAssembly> assembly_;
        core::Timer timer_;
        /// finalize() 只能生效一次：收尾任务会 move 走累计量，重复提交会写出
        /// 空文件。
        bool finalized_ = false;
        bool finalize_ok_ = true;
        /// Terminal state once the run stopped; empty while steps may advance.
        /// Written only by step() (or by run() when an exception classified a
        /// terminal state), so every caller observes the same verdict.
        std::optional<RunStatus> status_;
        bool cancel_requested_ = false;
        std::shared_ptr<pipeline::AutoRegridDriver> auto_regrid_;
    };

} // namespace opencal
