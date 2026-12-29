// ============================================================================
//  simulation.cpp — facade: lifecycle + run loop only
// ============================================================================
//
//  Compilation lives in compile_case.cpp.  This file deliberately contains no
//  preprocessing, MPI, storage or scheme-building code.

#include <OpenCAL/pipeline/simulation.hpp>

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/run_status.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/io/async_export.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/checkpoint.hpp>
#include <OpenCAL/pipeline/scheme_registry.hpp>
#include <OpenCAL/preprocessing/preprocessing_pipeline.hpp>

#include <paramweave/parameter.h>

#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <tuple>

#include "compile_case.hpp"

namespace opencal
{

    bool SimulationAssembly::BlockState::node_in_material_zone(
        core::Index node_index, const preprocessing::ZoneDescriptor &zone) const
    {
        if (material_table == nullptr || node_index >= material_ids.size())
            return false;
        const int16_t material = material_ids[node_index];
        if (material < 0 || static_cast<std::size_t>(material) >= material_table->size())
            return false;
        const std::string key = zone.material_name.empty() ? zone.name : zone.material_name;
        return (*material_table)[static_cast<std::size_t>(material)].name == key;
    }

    namespace
    {
        /// Infers the lattice from YAML: explicit Physics.Lattice first, then
        /// the Domain/Zones geometry (3D → D3Q19/D3Q27, 2D → D2Q9).
        LatticeTag detect_lattice(cfg::View root_view)
        {
            const auto explicit_str =
                paramweave::get_if_present<paramweave::PhysicsLatticeKey>(root_view);
            if (explicit_str && !explicit_str->empty())
            {
                if (*explicit_str == "D2Q5")
                    return LatticeTag::D2Q5;
                if (*explicit_str == "D2Q9")
                    return LatticeTag::D2Q9;
                if (*explicit_str == "D3Q7")
                    return LatticeTag::D3Q7;
                if (*explicit_str == "D3Q19")
                    return LatticeTag::D3Q19;
                if (*explicit_str == "D3Q27")
                    return LatticeTag::D3Q27;
            }

            bool is_3d = false;
            {
                const auto size = core::Vector<core::real_t, 3>::from_config(
                    paramweave::get_or_default<paramweave::DomainSizeKey>(root_view));
                is_3d = size[2] > 0.0f;
            }

            auto zones_obj = paramweave::get_if_present<paramweave::ZonesKey>(root_view);
            if (zones_obj)
            {
                auto zones_arr = zones_obj->array_view();
                if (zones_arr && zones_arr->size() > 0)
                {
                    core::real_t vmin_z = 1e30f, vmax_z = -1e30f;
                    bool has_geometry = false;
                    // A triangle mesh is a 3D solid regardless of its extent
                    // along z; re-reading the file here just to measure it
                    // would parse a large mesh twice before compilation.
                    bool has_mesh = false;
                    for (size_t i = 0; i < zones_arr->size(); ++i)
                    {
                        auto zv = zones_obj->at(i);
                        if (!zv)
                            continue;
                        auto gt = paramweave::get_if_present<paramweave::ZonesAnyGeometryTypeKey>(
                            zv.value());
                        if (!gt || *gt == "Plane")
                            continue;

                        has_geometry = true;
                        if (*gt == "Box")
                        {
                            const auto lower = core::Vector<core::real_t, 3>::from_config(
                                paramweave::get_if_present<paramweave::ZonesAnyGeometryMinKey>(
                                    zv.value())
                                    .value_or(std::vector<double>{}));
                            const auto upper = core::Vector<core::real_t, 3>::from_config(
                                paramweave::get_if_present<paramweave::ZonesAnyGeometryMaxKey>(
                                    zv.value())
                                    .value_or(std::vector<double>{}));
                            vmin_z = std::min(vmin_z, lower[2]);
                            vmax_z = std::max(vmax_z, upper[2]);
                        }
                        else if (*gt == "Sphere")
                        {
                            const auto c = core::Vector<core::real_t, 3>::from_config(
                                paramweave::get_if_present<paramweave::ZonesAnyGeometryCenterKey>(
                                    zv.value())
                                    .value_or(std::vector<double>{}));
                            const core::real_t r = static_cast<core::real_t>(
                                paramweave::get_if_present<paramweave::ZonesAnyGeometryRadiusKey>(
                                    zv.value())
                                    .value_or(0.0));
                            vmin_z = std::min(vmin_z, c[2] - r);
                            vmax_z = std::max(vmax_z, c[2] + r);
                        }
                        else if (*gt == "Cylinder")
                        {
                            const auto c = core::Vector<core::real_t, 3>::from_config(
                                paramweave::get_if_present<paramweave::ZonesAnyGeometryCenterKey>(
                                    zv.value())
                                    .value_or(std::vector<double>{}));
                            const core::real_t h = static_cast<core::real_t>(
                                paramweave::get_if_present<paramweave::ZonesAnyGeometryHeightKey>(
                                    zv.value())
                                    .value_or(0.0));
                            vmin_z = std::min(vmin_z, c[2] - h * 0.5f);
                            vmax_z = std::max(vmax_z, c[2] + h * 0.5f);
                        }
                        else if (*gt == "STL")
                        {
                            has_mesh = true;
                        }
                    }
                    if ((has_geometry && (vmax_z - vmin_z) > 1e-6f) || has_mesh)
                        is_3d = true;
                }
            }

            if (is_3d)
            {
                // The moment representation advances D3Q27; the distribution
                // path keeps its historical D3Q19 default.
                const std::string representation =
                    paramweave::get_or_default<paramweave::PhysicsRepresentationKey>(root_view);
                return representation == "Moment" ? LatticeTag::D3Q27 : LatticeTag::D3Q19;
            }

            return LatticeTag::D2Q9;
        }

        /// Creates the model selected by Physics.Model; the lattice is inferred
        /// from the case.  Unregistered pairs fail with a configuration error.
        std::unique_ptr<IPhysicsModel> create_model(const std::string &model_name,
                                                    cfg::View full_config)
        {
            const LatticeTag tag = detect_lattice(full_config);
            auto model =
                ModelRegistry::instance().try_create(ModelKey{model_name, tag}, full_config);
            if (model)
                return model;

            // Distinguish "unknown model" from "model does not support this
            // lattice" for the configuration error.  Only the failure path
            // scans the keys.
            const auto keys = ModelRegistry::instance().keys();
            const bool name_known = std::any_of(keys.begin(), keys.end(), [&](const ModelKey &key)
                                                { return std::get<0>(key) == model_name; });
            if (!name_known)
            {
                OPENCAL_ERROR("ModelRegistry: Model '", model_name, "' not found.");
                ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Model",
                              "Model not found in registry");
                return nullptr;
            }

            OPENCAL_ERROR("ModelRegistry: Model '", model_name,
                          "' does not support the requested lattice type.");
            ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Lattice",
                          "Lattice type not supported by model");
            return nullptr;
        }
    } // namespace

    Simulation Simulation::init(cfg::View root_view, const std::string &name,
                                const std::string &output_dir)
    {
        // Thin common config: typed values every stage shares, plus the
        // raw root view that components read their own parameters from.
        Config config = Config::setup(root_view, name);

        ASSERT_ENSURE(pipeline::SchemeRegistry::instance().contains(config.representation),
                      ConfigValidationFailed, "Physics.Representation",
                      "No scheme builder for the selected representation");

        Simulation sim;
        sim.config_ = std::move(config);
        sim.output_dir_ = output_dir;

        namespace fs = std::filesystem;
        fs::create_directories(sim.output_dir_);
        init_lbm_logger(sim.output_dir_ + "/" + sim.config_.name + ".log");
        OPENCAL_INFO("=== Case: ", sim.config_.name, " ===");

        sim.compile();

        // Restore before the initial observation so the first output row and
        // every later step start from the snapshot's clock.
        if (sim.config_.checkpoint.restart)
        {
            if (sim.restore_checkpoint())
                OPENCAL_INFO("Restarted from checkpoint at step ",
                             static_cast<long long>(sim.assembly_->driver->current_step()));
            else
                OPENCAL_WARN("Execution.Checkpoint.Restart is set but no checkpoint "
                             "was found; starting from step 0");
        }

        // Publish the committed initial state so interval observers record
        // step 0 exactly once.
        auto &assembly = *sim.assembly_;
        if (assembly.scheme)
            assembly.driver->observe_initial(assembly.scheme->step_index(),
                                             assembly.scheme->current_parity());

        // PDF 负载只在真正读分布函数的观察器命中时抓取，所以这里始终允许；
        // 用 Execution.Checkpoint 的开关去门控会让其他需要 PDF 的观察器静默
        // 拿到过期主机数据。
        assembly.driver->enable_pdf_fetch();

        if (sim.config_.checkpoint.enabled)
        {
            assembly.driver->add_observer(std::make_shared<pipeline::CheckpointObserver>(
                                              assembly, sim.config_.checkpoint, sim.output_dir_),
                                          sim.config_.checkpoint.interval);
        }

        sim.timer_.start();
        return sim;
    }

    void Simulation::compile()
    {
        // The assembly is heap-owned so its address is stable for the whole
        // run: MpiHaloExchange and API observers keep raw references to it,
        // and moving the Simulation must not invalidate them.
        assembly_ = std::make_shared<SimulationAssembly>();

        // 队列必须在装配之前就位：观察器在 configure 阶段就拿到它，之后每一步
        // 的写盘都走同一条通道，运行结束时只需 drain 一次。
        assembly_->io_queue = std::make_shared<io::AsyncExportQueue>(config_.io_threads);

        const std::string model_name =
            paramweave::get_or_default<paramweave::PhysicsModelKey>(config_.root);
        auto model = create_model(model_name, config_.root);
        ASSERT_ENSURE(model != nullptr, ConfigValidationFailed, "Physics.Model",
                      "Unknown model: " + model_name);
        OPENCAL_INFO("Physics model: ", model->name());

        compile_case(config_, *model, *assembly_, output_dir_);
    }

    void Simulation::report(core::Index num_nodes, core::Index steps, RunStatus status) const
    {
        double wall_s = timer_.elapsed_seconds();
        double mlups = (wall_s > 0.0) ? static_cast<double>(num_nodes) *
                                            static_cast<double>(steps) * 1e-6 / wall_s
                                      : 0.0;

        // The prefix up to "steps: <n>" is parsed by tools/verify.py for the
        // throughput gate; the trailing status is what the operator sees when
        // a run did not complete normally.
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2) << wall_s << "s"
            << ", MLUPS: " << std::setprecision(1) << mlups
            << ", steps: " << static_cast<long long>(steps) << ", status: " << to_string(status);

        OPENCAL_INFO("=== Simulation finished: ", oss.str(), " ===");
    }

    namespace
    {
        /// 步进中的本地异常在多 rank 作业里必须让整个作业以非零码退出：其余
        /// rank 会停在下一个集合通信（观测归约、halo 交换、稳定性判定）上直到
        /// 超时。单 rank 时不动，交回调用方按普通异常处理。
        void abort_parallel_job(const std::string &case_name, const char *what)
        {
            if (communication::MpiGuard::instance().size() <= 1)
                return;
            OPENCAL_ERROR("Simulation '", case_name, "': ", what,
                          "; aborting the job so the other ranks do not block in a collective");
            communication::global_abort(1);
        }
    } // namespace

    bool Simulation::step()
    {
        if (!assembly_ || !assembly_->scheme)
        {
            status_ = RunStatus::InvalidInput;
            return false;
        }
        // Once a terminal state is recorded, a staged driver must not restart
        // the loop: the verdict is final and repeated calls report no progress.
        if (status_.has_value())
            return false;

        if (cancel_requested_)
        {
            status_ = RunStatus::Cancelled;
            return false;
        }

        auto &sim = *assembly_;
        const core::Index before = sim.driver->current_step();
        pipeline::StepOutcome outcome{};
        try
        {
            outcome = sim.driver->execute_step(*sim.scheme);
        }
        catch (const std::exception &error)
        {
            // Classify before rethrowing so status() still names the failure
            // if the caller catches the exception and inspects the run.
            status_ = classify_exception(error);
            abort_parallel_job(config_.name, error.what());
            throw;
        }
        catch (...)
        {
            status_ = RunStatus::InvalidInput;
            abort_parallel_job(config_.name, "unknown exception while stepping");
            throw;
        }

        // The driver is the only source of a terminal state: a stop condition
        // (Converged/Diverged) or a refused commit (StepRejected).
        if (outcome.terminal())
        {
            status_ =
                outcome.status != RunStatus::Completed ? outcome.status : RunStatus::StepRejected;
            return false;
        }
        if (sim.driver->current_step() <= before)
        {
            // No committed progress without a driver verdict still ends the
            // staged run instead of spinning on the same step forever.
            status_ = RunStatus::StepRejected;
            return false;
        }
        return true;
    }

    RunStatus Simulation::run_to(core::Index target_step)
    {
        if (status_.has_value())
            return *status_;
        if (!assembly_ || !assembly_->driver || !assembly_->scheme)
        {
            status_ = RunStatus::InvalidInput;
            return *status_;
        }

        auto &sim = *assembly_;
        while (sim.driver->current_step() < target_step)
        {
            if (!step())
                return status_.value_or(RunStatus::StepRejected);
        }
        return RunStatus::Completed;
    }

    bool Simulation::save_checkpoint()
    {
        if (!assembly_ || !assembly_->driver)
        {
            status_ = RunStatus::InvalidInput;
            return false;
        }
        auto &sim = *assembly_;
        if (sim.fine_level)
        {
            OPENCAL_ERROR("Simulation '", config_.name,
                          "': static two-level refinement has no checkpoint encoding; "
                          "refusing to save a snapshot that would hold only the coarse level");
            return false;
        }
        // A pending cross-rank stability failure must be reduced before the
        // snapshot is taken: a manual save on a step without a scheduled
        // observer would otherwise persist a state the run itself rejects.
        for (const auto &scheme : {sim.scheme, sim.auxiliary_scheme})
        {
            if (!scheme || scheme->flush_pending_stability())
                continue;
            // A failed reduction means the reduced stability mask was non-zero:
            // that is a numerical divergence, not a rejected input.
            const RunStatus pending = RunStatus::Diverged;
            if (!status_.has_value())
                status_ = pending;
            OPENCAL_ERROR("Simulation '", config_.name,
                          "': refusing to save a checkpoint after a pending stability failure (",
                          to_string(pending), ")");
            return false;
        }
        return pipeline::save_checkpoint(*assembly_, assembly_->driver->current_step(),
                                         assembly_->driver->current_parity(), config_.checkpoint,
                                         output_dir_);
    }

    bool Simulation::restore_checkpoint()
    {
        if (!assembly_)
        {
            status_ = RunStatus::InvalidInput;
            return false;
        }
        if (assembly_->fine_level)
        {
            OPENCAL_ERROR("Simulation '", config_.name,
                          "': static two-level refinement has no checkpoint encoding; "
                          "refusing to restore a snapshot that would cover only the coarse level");
            return false;
        }
        pipeline::CheckpointSummary summary;
        if (!pipeline::restore_checkpoint(*assembly_, config_.checkpoint, output_dir_, summary))
            return false;
        pipeline::publish_restored_state(*assembly_, summary);
        return true;
    }

    Simulation::~Simulation()
    {
        // 分段驱动（step()/run_to()）不一定调用 run()，这里兜底收尾，保证
        // 累计型观察器仍然产出文件；析构不允许抛异常。
        try
        {
            finalize();
        }
        catch (...)
        {
        }
    }

    bool Simulation::finalize()
    {
        if (finalized_)
            return finalize_ok_;
        finalized_ = true;
        finalize_ok_ = true;
        if (!assembly_)
        {
            communication::global_barrier();
            return true;
        }

        auto &sim = *assembly_;

        // 退出顺序是固定的：观察器收尾 → 排空 IO 队列 → 依赖目录列举的断点
        // 清理 → 显式 MPI barrier。提前任何一步都会让后续动作看到半成品（例如
        // 清理删掉仍在写的快照），或让收尾输出丢失。
        // barrier 必须放在收尾末尾：各 rank 的收尾与集合通信时长不同，先完成的
        // rank 若直接析构 MpiEnvironment 触发 MPI_Finalize，其他 rank 仍在写盘
        // 或做集合通信时会失败；它也必须晚于 drain，确保队列线程不再触碰任何
        // 与 MPI 相关的状态。
        //
        // 结果位只在所有步骤都走完之后才置真：中途抛异常必须留下 false，
        // 否则后续调用（含析构兜底）会静默返回「收尾成功」，而排空从未发生。
        try
        {
            // A deferred cross-rank stability reduction has to happen before
            // the run publishes its final outputs or exits: a failure found on
            // a non-check step would otherwise never reach the manifest or the
            // exit code.  The call is collective, so every rank reaches it at
            // the same point in finalize().
            auto flush_scheme = [&](const std::shared_ptr<core::IStepScheme> &scheme)
            {
                if (!scheme || scheme->flush_pending_stability())
                    return;
                // A failed reduction means the reduced stability mask was
                // non-zero: report divergence, not a generic rejected step.
                const RunStatus pending = RunStatus::Diverged;
                if (!status_.has_value())
                    status_ = pending;
                OPENCAL_ERROR("Simulation '", config_.name,
                              "': a pending stability failure was reduced during finalize (",
                              to_string(pending), ")");
                finalize_ok_ = false;
            };
            flush_scheme(sim.scheme);
            flush_scheme(sim.auxiliary_scheme);

            observers::write_run_manifest(sim, output_dir_, "field", &config_,
                                          to_string(status_.value_or(RunStatus::Completed)));
            if (sim.driver)
                for (const auto &observer : sim.driver->observers())
                    observer->finalize();
        }
        catch (const std::exception &e)
        {
            OPENCAL_ERROR("Simulation '", config_.name,
                          "': observer finalization failed: ", e.what());
            if (!status_.has_value())
                status_ = classify_exception(e);
            finalize_ok_ = false;
        }
        catch (...)
        {
            OPENCAL_ERROR("Simulation '", config_.name,
                          "': observer finalization failed with an unknown "
                          "exception");
            if (!status_.has_value())
                status_ = RunStatus::InvalidInput;
            finalize_ok_ = false;
        }

        // 排空必须无条件执行：已入队的任务要么落盘、要么被队列报成失败，
        // 不能因为收尾阶段出过异常就把它们留在队列里。没有绑定执行器时
        // sink 的 drain 是空操作。
        const bool drained = sim.export_sink().drain();
        finalize_ok_ = finalize_ok_ && drained;
        if (!drained && !status_.has_value())
            status_ = RunStatus::IoError;

        if (finalize_ok_ && config_.checkpoint.enabled)
            pipeline::cleanup_checkpoints(config_.checkpoint, output_dir_);

        // 无论 finalize_ok_ 真假都要到达这里：失败的 rank 也必须参与 barrier，
        // 否则其他 rank 会永远等待，MPI_Finalize 也可能在未同步的状态下发生。
        communication::global_barrier();
        return finalize_ok_;
    }

    RunStatus Simulation::run()
    {
        if (!assembly_ || !assembly_->scheme || !assembly_->driver)
        {
            status_ = RunStatus::InvalidInput;
            return *status_;
        }

        auto &sim = *assembly_;
        const core::Index max_steps = static_cast<core::Index>(config_.max_steps);

        OPENCAL_INFO("Starting main loop: ", static_cast<long long>(max_steps), " steps");

        RunStatus result = RunStatus::Completed;
        try
        {
            result = run_to(max_steps);
        }
        catch (const std::exception &error)
        {
            result = status_.has_value() ? *status_ : classify_exception(error);
            status_ = result;
            OPENCAL_ERROR("Simulation '", config_.name, "': step failed: ", error.what());
        }
        catch (...)
        {
            result = status_.has_value() ? *status_ : RunStatus::InvalidInput;
            status_ = result;
            OPENCAL_ERROR("Simulation '", config_.name, "': step failed with an unknown exception");
        }

        // Finalize unconditionally: queued outputs must be drained and the
        // manifest written even when the run failed, so the output set names
        // the terminal state instead of looking like a normal completion.
        const bool io_ok = finalize();
        if (status_.has_value())
            result = *status_;
        else if (!io_ok)
        {
            status_ = RunStatus::IoError;
            result = RunStatus::IoError;
        }
        else
            status_ = result;

        core::Index fluid_nodes = 0;
        for (const auto &blk : sim.blocks)
            fluid_nodes += blk.index_lists ? blk.index_lists->fluid().size() : 0;
        this->report(fluid_nodes > 0 ? fluid_nodes : config_.grid.num_nodes(),
                     sim.driver->current_step(), result);
        OPENCAL_INFO("Simulation '", config_.name, "' finished at step ",
                     static_cast<long long>(sim.driver->current_step()), " with status ",
                     to_string(result));

        return result;
    }

} // namespace opencal
