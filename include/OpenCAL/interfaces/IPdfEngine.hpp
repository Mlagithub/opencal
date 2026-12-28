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

#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>

namespace opencal::core
{

    class IPdfEngine : public IStepScheme
    {
      public:
        ~IPdfEngine() override = default;

        /// Move the distribution from the current parity layout to the streamed
        /// next-parity layout in place. `InnerEdges` runs before the halo wait and
        /// `RemainingEdges` after boundary writes; both must be executed once per
        /// step before the collision batches that consume the streamed slots.
        virtual void stream(int current_parity, PdfStreamPhase phase) = 0;
    };

} // namespace opencal::core
