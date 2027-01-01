#include <OpenCAL/observers/kinetic_energy.hpp>

#include <OpenCAL/communication/global_reduce.hpp>

namespace opencal::observers
{

    void KineticEnergy::configure_direct(std::vector<SampleTarget> targets,
                                         const IMomentServices *moment)
    {
        targets_ = std::move(targets);
        moment_ = moment;
    }

    std::vector<core::real_t> KineticEnergy::compute(core::Index /*step*/, int /*parity*/) const
    {
        // A composite grid must exclude covered coarse cells and weight fine
        // cells by their volume, so the native per-engine sum is only valid for
        // a single-level grid.
        bool composite = false;
        for (const auto &target : targets_)
            composite = composite || target.refinement_level > 0;
        // Prefer the representation-native quantity when it exists; otherwise
        // integrate the common macro view.
        if (moment_ != nullptr && !composite)
            return {static_cast<core::real_t>(moment_->kinetic_energy())};

        core::real_t ek = 0.0;
        const SamplingView sampling;
        for (const auto &target : targets_)
        {
            // 取数只经服务入口，不再依赖目标缓存的宏观视图：块自身没有常驻
            // 视图时也能拿到当前步数据，不会因为目标视图为空而静默跳过。
            const auto view = sampling.live_macro(target);
            if (!view)
                continue;
            // 自有区互不重叠：只累计本块拥有的节点，halo 是相邻块的副本，
            // 计入就会把边界格子算两遍。
            for (auto idx : sampling.collect_inner_nodes(target))
            {
                const core::real_t rho = view->rho(idx);
                const core::real_t ux = view->ux(idx);
                const core::real_t uy = view->uy(idx);
                const core::real_t uz = view->uz(idx);
                ek += 0.5 * rho * (ux * ux + uy * uy + uz * uz) * target.volume_weight;
            }
        }

        // 一次归约覆盖本 rank 的所有块与全部 rank。
        ek = communication::global_sum(ek);
        return {ek};
    }

} // namespace opencal::observers
