#include <OpenCAL/observers/point_probe.hpp>

namespace opencal::observers {

void PointProbe::configure_impl(const pipeline::ObserverFactoryArgs& args)
{
    services_ = &args.services;

    const auto global = global_dims(args.sim);
    int gx = 0, gy = 0, gz = 0;

    if (const auto raw = core::get_opt<int64_t>(args.config, "probe_idx")) {
        ASSERT_ENSURE(*raw >= 0, InvalidArgument, "PointProbe",
                      "probe_idx must not be negative");
        const core::Index idx = static_cast<core::Index>(*raw);
        const core::Index total = global[0] * global[1] * global[2];
        ASSERT_ENSURE(idx < total, InvalidArgument, "PointProbe",
                      "probe_idx exceeds the node count " + std::to_string(total));
        // probe_idx 是全局展开下标：多块分解只改变数据放在哪个 rank，不改变
        // 这个编号对应的格点。
        gx = static_cast<int>(idx % global[0]);
        gy = static_cast<int>((idx / global[0]) % global[1]);
        gz = static_cast<int>(idx / (global[0] * global[1]));
    } else {
        gx = static_cast<int>(
            core::get_val_or<int64_t>(args.config, "x", int64_t(0)));
        gy = static_cast<int>(
            core::get_val_or<int64_t>(args.config, "y", int64_t(0)));
        gz = static_cast<int>(
            core::get_val_or<int64_t>(args.config, "z", int64_t(0)));
        ASSERT_ENSURE(gx >= 0 && gy >= 0 && gz >= 0 &&
                          static_cast<core::Index>(gx) < global[0] &&
                          static_cast<core::Index>(gy) < global[1] &&
                          static_cast<core::Index>(gz) < global[2],
                      InvalidArgument, "PointProbe",
                      "probe coordinates exceed the grid extent");
    }

    targets_ = make_sample_targets(args.sim);
    target_ = nullptr;
    for (auto& target : targets_) {
        if (auto local = sample_index_at(target, gx, gy, gz)) {
            target_ = &target;
            probe_idx_ = *local;
            break;
        }
    }

    configure_csv(std::string(args.output_path), args.interval,
                  {"Density", "VelocityX", "VelocityY", "VelocityZ"}, false);
}

std::vector<core::real_t> PointProbe::compute(core::Index /*step*/,
                                              int /*parity*/) const
{
    if (target_ == nullptr)
        return {};
    const auto view = live_macro(*target_, services_);
    if (!view)
        return {};
    return {
        view->rho(probe_idx_),
        view->ux(probe_idx_),
        view->uy(probe_idx_),
        view->uz(probe_idx_)
    };
}

void PointProbe::write_rows(core::Index step, int parity) const
{
    // 该点不归本 rank 时没有任何采样值，写一行只有步号的空记录会把
    // 下游对时间序列的假设破坏掉。
    if (target_ == nullptr)
        return;
    CsvTimeSeriesObserver::write_rows(step, parity);
}

} // namespace opencal::observers
