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
#include <OpenCAL/core/step_context.hpp>
#include <OpenCAL/core/types.hpp>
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

        /// Execute the collision-and-stream update over an explicit node batch
        /// without overloading stage dispatch with an unused span parameter.
        virtual void execute_nodes(core::span<const core::Index> nodes,
                                   const StepContext &context) = 0;

        /// Whether the engine can fuse inner streaming and collision inside
        /// L1/L2-resident bricks using the contiguous-x SIMD kernel.
        virtual bool supports_fused_inner_brick() const
        {
            return false;
        }

        /// Execute the fused inner brick streaming-and-collision pass.
        virtual void execute_fused_inner(const StepContext & /*context*/)
        {
        }

        /// Execute collision over the partition's contiguous late x-runs.
        virtual void execute_late_runs(const StepContext & /*context*/)
        {
        }
    };

} // namespace opencal::core
