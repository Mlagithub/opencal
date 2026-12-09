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
    if (block >= sim_.distributions.size())
        return std::nullopt;
    return sim_.distributions[block].macro_field();
}

} // namespace opencal::observers
