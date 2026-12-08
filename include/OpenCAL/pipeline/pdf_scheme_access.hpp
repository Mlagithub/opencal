#pragma once

#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

namespace opencal
{

/// Typed access to the PDF scheme stored in the representation-neutral
/// `SimulationAssembly::scheme` slot.  Returns null for moment schemes.
inline scheme::PdfScheme *as_pdf_scheme(SimulationAssembly &sim)
{
    return dynamic_cast<scheme::PdfScheme *>(sim.scheme.get());
}

inline const scheme::PdfScheme *as_pdf_scheme(const SimulationAssembly &sim)
{
    return dynamic_cast<const scheme::PdfScheme *>(sim.scheme.get());
}

} // namespace opencal
