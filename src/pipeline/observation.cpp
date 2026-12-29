#include <OpenCAL/pipeline/observation.hpp>

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/field_snapshot_observer.hpp>
#include <OpenCAL/observers/force_coefficients.hpp>
#include <OpenCAL/observers/kinetic_energy_spectrum.hpp>
#include <OpenCAL/observers/momentum_exchange_force.hpp>
#include <OpenCAL/observers/observation_services.hpp>
#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/observers/pdf_observation_services.hpp>
#include <OpenCAL/observers/strouhal_number.hpp>

#include <paramweave/parameter.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <typeinfo>

namespace opencal::pipeline
{

    namespace
    {

        /// One `Execution.Observers` entry.  Observers read their own parameters from
        /// `config`, so no per-observer mirror type is needed.
        struct ObserverEntry
        {
            std::string type;
            cfg::View config{nullptr};
        };

        std::vector<ObserverEntry> parse_observers(cfg::View root)
        {
            std::vector<ObserverEntry> entries;
            auto list = paramweave::get_if_present<paramweave::ExecutionObserversKey>(root);
            if (!list)
                return entries;
            auto array = list->array_view();
            if (!array)
                return entries;
            for (std::size_t i = 0; i < array->size(); ++i)
            {
                auto item = list->at(i);
                if (!item)
                    continue;
                ObserverEntry entry;
                entry.type = paramweave::get_if_present<paramweave::ExecutionObserversAnyTypeKey>(
                                 item.value())
                                 .value_or(std::string{});
                if (entry.type.empty())
                    continue;
                entry.config = item.value();
                entries.push_back(std::move(entry));
            }
            return entries;
        }

        std::string resolve_output_path(const std::string &output_dir,
                                        const std::string &configured, const std::string &type)
        {
            const std::string name = configured.empty() ? type + ".csv" : configured;
            if (output_dir.empty())
                return name;
            const bool absolute =
                (!name.empty() && (name.front() == '/' || name.front() == '\\')) ||
                (name.size() > 1 && name[1] == ':');
            return absolute ? name : output_dir + "/" + name;
        }

    } // namespace

    observers::IObservationServices &ensure_observation_services(SimulationAssembly &sim)
    {
        if (!sim.observation_services)
        {
            if (!sim.blocks.empty() && !sim.blocks.front().distributions.empty())
                sim.observation_services = std::make_shared<observers::PdfObservationServices>(sim);
            else
                sim.observation_services = std::make_shared<observers::EmptyObservationServices>();
        }
        return *sim.observation_services;
    }

    void Observation::compile(const Config &config, cfg::View root, SimulationAssembly &sim,
                              const preprocessing::PreprocessingResult &prep,
                              const std::string &output_dir)
    {
        using ObserverRegistry = core::Registry<std::string, std::unique_ptr<core::IObserver>>;

        auto &services = ensure_observation_services(sim);

        for (const auto &entry : parse_observers(root))
        {
            const core::Index interval = static_cast<core::Index>(
                paramweave::get_or_default<paramweave::ExecutionObserversAnyIntervalKey>(
                    entry.config));
            const std::string configured =
                paramweave::get_if_present<paramweave::ExecutionObserversAnyOutputPathKey>(
                    entry.config)
                    .value_or(std::string{});
            const std::string out_path = resolve_output_path(output_dir, configured, entry.type);

            ObserverFactoryArgs fargs{entry.config, interval, out_path,    output_dir, sim,
                                      config,       prep,     *sim.driver, services};

            std::shared_ptr<core::IObserver> observer;
            if (auto uniq = ObserverRegistry::instance().try_create(entry.type))
            {
                auto *base = dynamic_cast<observers::ObserverBase *>(uniq.get());
                if (base != nullptr && !base->supports(services))
                {
                    OPENCAL_WARN("Observer '", entry.type,
                                 "' requires capabilities this representation does "
                                 "not provide; it will NOT run.");
                    continue;
                }
                uniq->configure(fargs);
                observer = std::shared_ptr<core::IObserver>(std::move(uniq));
            }

            // PDF-only fallback for lattice-templated observers.  The template
            // dispatch stays here; builders never branch on observer types.
            if (!observer &&
                (entry.type == "ForceCoefficients" || entry.type == "StrouhalNumber" ||
                 entry.type == "MomentumExchangeForce" || entry.type == "MomentumExchange"))
            {
                if (!sim.blocks.empty() && !sim.blocks.front().distributions.empty())
                {
                    dispatch_by_lattice(
                        sim.blocks.front().distributions[0].lattice_tag,
                        [&](auto lat)
                        {
                            using L = typename decltype(lat)::type;
                            if (entry.type == "ForceCoefficients")
                                observer = std::make_shared<observers::ForceCoefficients<L>>();
                            else if (entry.type == "StrouhalNumber")
                                observer = std::make_shared<observers::StrouhalNumber<L>>();
                            else
                                observer = std::make_shared<observers::MomentumExchangeForce<L>>();
                            observer->configure(fargs);
                        });
                }
            }

            if (observer)
            {
                OPENCAL_DEBUG("Observer '", entry.type, "' registered at interval=", interval);
                add(std::move(observer));
            }
            else
            {
                OPENCAL_WARN("Observer type '", entry.type,
                             "' is not available for this representation; "
                             "it will NOT run.");
            }
        }
    }

    void Observation::validate_collective(const SimulationAssembly &sim) const
    {
        // 服务对象由装配阶段保证存在；为空说明编译顺序被破坏，此时跳过校验会
        // 让各 rank 的宏观视图一致性无人检查，只能在这里直接失败。
        ASSERT_ENSURE(sim.observation_services != nullptr, ConfigValidationFailed,
                      "Execution.Observers",
                      "observation services must exist before the collective "
                      "check; without them no rank verifies the macro views");
        observers::SamplingView().require_macro_views(sim, *sim.observation_services);

        // 每块一个采样目标的集合归约要求各 rank 合计的目标数与全局块数一致：
        // 少一块会让该块的贡献永远不被采样，多一块会重复计入同一个格点。用
        // 一次求和把这条装配不变量变成所有 rank 共同的判定。
        const std::size_t local_targets =
            observers::make_sample_targets(sim, *sim.observation_services).size();
        std::size_t expected_blocks =
            sim.mpi_blocks.empty() ? std::size_t(1) : sim.mpi_blocks.size();
        if (sim.fine_level != nullptr)
            expected_blocks += sim.fine_level->mpi_blocks.empty()
                                   ? sim.fine_level->blocks.size()
                                   : sim.fine_level->mpi_blocks.size();
        const core::real_t target_total =
            communication::global_sum(static_cast<core::real_t>(local_targets));
        ASSERT_ENSURE(target_total == static_cast<core::real_t>(expected_blocks),
                      ConfigValidationFailed, "Execution.Observers",
                      "observation sample targets do not cover the global block "
                      "set; every global block must have exactly one local target "
                      "on the rank that owns it");

        // 安装集合用「数量 + 类型名指纹」表示。指纹拆成两个 16 位半字，因为
        // core::real_t 可能是 float：单个半字与常见 rank 数相乘仍在 float 的
        // 精确整数范围内，而完整 32 位散列转成 float 会丢位。
        std::uint32_t fingerprint = 2166136261u;
        for (const auto &observer : observers_)
        {
            const char *name = typeid(*observer).name();
            for (const char *p = name; *p != '\0'; ++p)
            {
                fingerprint ^= static_cast<std::uint8_t>(*p);
                fingerprint *= 16777619u;
            }
        }

        const std::size_t count = observers_.size();
        const core::real_t lo = static_cast<core::real_t>(fingerprint & 0xffffu);
        const core::real_t hi = static_cast<core::real_t>((fingerprint >> 16) & 0xffffu);
        std::array<core::real_t, 3> signature{static_cast<core::real_t>(count), lo, hi};
        communication::global_sum_array(
            core::span<core::real_t>(signature.data(), signature.size()));

        const core::real_t ranks =
            static_cast<core::real_t>(communication::MpiGuard::instance().size());
        const bool same_set = signature[0] == static_cast<core::real_t>(count) * ranks &&
                              signature[1] == lo * ranks && signature[2] == hi * ranks;
        ASSERT_ENSURE(same_set, ConfigValidationFailed, "Execution.Observers",
                      "the installed observer set differs across ranks; every rank "
                      "must install the same observers, otherwise the missing ones "
                      "skip their reductions and the run hangs");
    }

} // namespace opencal::pipeline
