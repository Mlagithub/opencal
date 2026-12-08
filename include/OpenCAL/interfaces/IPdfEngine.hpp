#pragma once
// ============================================================================
//  IPdfEngine.hpp — per-distribution PDF update contract
// ============================================================================
//
//  A distribution stores the engine that advances its state.  That field used
//  to be a generic IStepScheme, which forced every consumer (sweeps, GPU
//  backend, interaction registry) to down-cast before calling update methods.
//  The field is now typed IPdfEngine: the schedule and stage execution remain
//  the IStepScheme contract, while PDF-specific sweeps depend on this type.

#include <OpenCAL/interfaces/IStepScheme.hpp>

namespace opencal::core
{

class IPdfEngine : public IStepScheme
{
public:
    ~IPdfEngine() override = default;
};

} // namespace opencal::core
