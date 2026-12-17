#include <OpenCAL/observers/pdf_observation_services.hpp>

#include <OpenCAL/pipeline/simulation_assembly.hpp>

namespace opencal::observers {

PdfObservationServices::PdfObservationServices(SimulationAssembly& sim)
    : sim_(sim)
{
}

std::optional<domain::MacroFieldView>
PdfObservationServices::macro(std::size_t distribution) const
{
    // 这里回答的是“第一块的第 distribution 号分布”：能力探测与单块路径只
    // 需要一份常驻宏观场。每 rank 多块时，要逐块采样的观测器自己遍历
    // sim.blocks，用本块的视图取数，而不是拿这一份去索引别的块。
    if (sim_.blocks.empty())
        return std::nullopt;
    const auto& dists = sim_.blocks.front().distributions;
    if (distribution >= dists.size())
        return std::nullopt;
    return dists[distribution].macro_field();
}

} // namespace opencal::observers
