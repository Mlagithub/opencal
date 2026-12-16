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
    // 单块运行才有“本 rank 的宏观场”这一说；每 rank 多块时，按分布索引取
    // 宏观量只能覆盖其中一块，宁可报告不可用，也不给出残缺的场。
    if (sim_.blocks.size() != 1)
        return std::nullopt;
    const auto& dists = sim_.blocks.front().distributions;
    if (block >= dists.size())
        return std::nullopt;
    return dists[block].macro_field();
}

} // namespace opencal::observers
