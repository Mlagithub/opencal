#include <OpenCAL/observers/kinetic_energy.hpp>
#include <OpenCAL/communication/global_reduce.hpp>

namespace opencal::observers {

std::vector<core::real_t> KineticEnergy::compute(core::Index /*step*/, int /*parity*/) const {
    // Prefer the representation-native quantity when it exists; otherwise
    // integrate the common macro view.
    if (moment_ != nullptr)
        return {static_cast<core::real_t>(moment_->kinetic_energy())};

    core::real_t ek = 0.0;
    for (const auto& target : targets_) {
        // PDF 的宏观场经服务按块取；传空服务会让每个块都取不到视图，
        // 动能静默变成 0 而不是报错。
        const auto view = live_macro(target, services_);
        if (!view)
            continue;
        // 自有区互不重叠：只累计本块拥有的节点，halo 是相邻块的副本，
        // 计入就会把边界格子算两遍。
        for (auto idx : collect_inner_nodes(target)) {
            const core::real_t rho = view->rho(idx);
            const core::real_t ux = view->ux(idx);
            const core::real_t uy = view->uy(idx);
            const core::real_t uz = view->uz(idx);
            ek += 0.5 * rho * (ux * ux + uy * uy + uz * uz);
        }
    }

    // 一次归约覆盖本 rank 的所有块与全部 rank。
    ek = communication::global_sum(ek);
    return {ek};
}

} // namespace opencal::observers
