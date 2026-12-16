#include <OpenCAL/observers/pdf_observation_services.hpp>

#include <OpenCAL/pipeline/simulation_assembly.hpp>

namespace opencal::observers {

PdfObservationServices::PdfObservationServices(SimulationAssembly& sim)
    : sim_(sim)
{
}

std::optional<domain::MacroFieldView>
PdfObservationServices::macro(std::size_t block) const
{
    // 这里回答的是“第一块的第 block 号分布”：能力探测与单块路径只需要一份
    // 常驻宏观场。每 rank 多块时，要逐块采样的观测器自己遍历 sim.blocks，
    // 用本块的视图取数，而不是拿这一份去索引别的块。
    if (sim_.blocks.empty())
        return std::nullopt;
    const auto& dists = sim_.blocks.front().distributions;
    if (block >= dists.size())
        return std::nullopt;
    return dists[block].macro_field();
}

} // namespace opencal::observers
