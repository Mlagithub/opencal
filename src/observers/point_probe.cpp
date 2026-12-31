#include <OpenCAL/observers/point_probe.hpp>

#include <OpenCAL/config/lbm_keys.hpp>

#include <paramweave/parameter.h>

namespace opencal::observers
{

    void PointProbe::configure_impl(const pipeline::ObserverFactoryArgs &args)
    {
        const domain::GridGeometry global_geometry(args.sim.global_domain);
        const core::LatticeBox global = global_geometry.box();
        const core::Index extents[3]{static_cast<core::Index>(global.hi.x),
                                     static_cast<core::Index>(global.hi.y),
                                     static_cast<core::Index>(global.hi.z)};
        int global_x = 0, global_y = 0, global_z = 0;

        if (const auto raw =
                paramweave::get_if_present<paramweave::ExecutionObserversAnyProbeIdxKey>(
                    args.config))
        {
            ASSERT_ENSURE(*raw >= 0, InvalidArgument, "PointProbe",
                          "probe_idx must not be negative");
            const core::Index idx = static_cast<core::Index>(*raw);
            const core::Index total = extents[0] * extents[1] * extents[2];
            ASSERT_ENSURE(idx < total, InvalidArgument, "PointProbe",
                          "probe_idx exceeds the node count " + std::to_string(total));
            const core::LatticeIndex cell = global_geometry.coords(idx);
            global_x = cell.x;
            global_y = cell.y;
            global_z = cell.z;
        }
        else
        {
            global_x = static_cast<int>(
                paramweave::get_or_default<paramweave::ExecutionObserversAnyXKey>(args.config));
            global_y = static_cast<int>(
                paramweave::get_or_default<paramweave::ExecutionObserversAnyYKey>(args.config));
            global_z = static_cast<int>(
                paramweave::get_or_default<paramweave::ExecutionObserversAnyZKey>(args.config));
            ASSERT_ENSURE(global_x >= 0 && global_y >= 0 && global_z >= 0 &&
                              static_cast<core::Index>(global_x) < extents[0] &&
                              static_cast<core::Index>(global_y) < extents[1] &&
                              static_cast<core::Index>(global_z) < extents[2],
                          InvalidArgument, "PointProbe",
                          "probe coordinates exceed the grid extent");
        }

        targets_ = make_sample_targets(args.sim, args.services);
        target_ = nullptr;
        const SamplingView sampling;
        for (auto &target : targets_)
        {
            // A covered coarse cell belongs to the fine level; the probe reads
            // the lower-left fine child so the refined region is sampled at its
            // own resolution instead of the stale coarse value.
            const int scale = target.refinement_scale;
            const domain::MemoryLookup local = sampling.to_local(
                target, core::LatticeIndex{global_x * scale, global_y * scale, global_z * scale});
            if (local.status == domain::MemoryLookupStatus::Ambiguous)
            {
                const core::Index block_id =
                    target.block != nullptr ? target.block->block_id() : core::Index(0);
                ASSERT_ENSURE(false, ConfigValidationFailed, "PointProbe",
                              "probe coordinate (" + std::to_string(global_x) + ", " +
                                  std::to_string(global_y) + ", " + std::to_string(global_z) +
                                  ") maps to more than one periodic image in block " +
                                  std::to_string(block_id));
            }
            if (local.ok())
            {
                target_ = &target;
                probe_idx_ = local.index;
                break;
            }
        }

        configure_csv(std::string(args.output_path), args.interval,
                      {"Density", "VelocityX", "VelocityY", "VelocityZ"}, false);
    }

    core::SamplingRequest PointProbe::sampling_request() const
    {
        core::SamplingRequest request;
        if (target_ == nullptr)
        {
            request.kind = core::SamplingKind::None;
            return request;
        }
        request.kind = core::SamplingKind::Nodes;
        request.block_ordinal = target_->block_index;
        request.distribution = target_->distribution;
        request.nodes.push_back(
            core::BlockNodeSample{target_->block_index, target_->distribution, probe_idx_});
        return request;
    }

    std::vector<core::real_t> PointProbe::compute(core::Index /*step*/, int /*parity*/) const
    {
        if (target_ == nullptr)
            return {};
        const SamplingView sampling;
        const auto view = sampling.live_macro(*target_);
        if (!view)
            return {};
        return {view->rho(probe_idx_), view->ux(probe_idx_), view->uy(probe_idx_),
                view->uz(probe_idx_)};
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
