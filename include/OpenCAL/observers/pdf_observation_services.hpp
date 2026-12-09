#pragma once

#include <OpenCAL/observers/observation_services.hpp>

namespace opencal {

struct SimulationAssembly;

namespace observers {

/// PDF capability provider: exposes the shared macro views.
class PdfObservationServices final : public IObservationServices {
public:
    explicit PdfObservationServices(SimulationAssembly& sim);

    std::optional<domain::MacroFieldView>
    macro(std::size_t block) const override;

private:
    SimulationAssembly& sim_;
};

} // namespace observers
} // namespace opencal
