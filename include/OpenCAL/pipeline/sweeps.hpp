#pragma once

#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/interfaces/IBoundaryCondition.hpp>
#include <OpenCAL/interfaces/IPdfEngine.hpp>
#include <OpenCAL/interfaces/IStabilitySweep.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>

#include <cstdint>
#include <memory>

namespace opencal::pipeline
{

    /**
     * @brief Adapter sweep for collision-streaming on a batch of nodes.
     *
     * Two constructor forms:
     *   (dynamics, span)                    — direct span (inner/outer split).
     *   (dynamics, shared_ptr<IndexLists>, NodeFlag) — safe ownership; span
     *     resolved at execute() time from the IndexLists container.
     */
    class DynamicsSweep : public core::IStabilitySweep
    {
      public:
        /// Span constructor (inner/outer split sweeps).
        DynamicsSweep(core::IPdfEngine &engine, core::span<const core::Index> indices)
            : engine_(engine), indices_(indices)
        {
        }

        /// Safe ownership constructor — IndexLists + NodeFlag.
        DynamicsSweep(core::IPdfEngine &engine,
                      std::shared_ptr<const domain::IndexLists> index_lists, NodeFlag flag)
            : engine_(engine), index_lists_(std::move(index_lists)), flag_(flag)
        {
        }

        void execute(const core::StepContext &context) override
        {
            auto indices = index_lists_ ? index_lists_->get_nodes(flag_) : indices_;
            engine_.execute_nodes(indices, context);
        }

        std::uint64_t last_error_mask() const override
        {
            return engine_.last_error_mask();
        }

        void reset_error_mask() override
        {
            engine_.reset_error_mask();
        }

      protected:
        core::IPdfEngine &engine_;
        core::span<const core::Index> indices_{};
        std::shared_ptr<const domain::IndexLists> index_lists_;
        NodeFlag flag_{};
    };

    /**
     * @brief Adapter sweep that performs one phase of the single-buffer
     *        streaming pass.
     *
     * The inner-edge phase is registered before the inner collision batch so the
     * halo transfer overlaps the collision work; the remaining-edge phase runs
     * after boundary writes and before the late collision batch.
     */
    class PdfStreamingSweep : public core::ISweep
    {
      public:
        PdfStreamingSweep(core::IPdfEngine &engine, PdfStreamPhase phase)
            : engine_(engine), phase_(phase)
        {
        }

        void execute(const core::StepContext &context) override
        {
            engine_.stream(context.parity, phase_);
        }

      private:
        core::IPdfEngine &engine_;
        PdfStreamPhase phase_;
    };

    /// Fused inner-brick streaming and collision sweep for single-buffer CPU BGK.
    class PdfFusedInnerSweep final : public core::IStabilitySweep
    {
      public:
        explicit PdfFusedInnerSweep(core::IPdfEngine &engine) : engine_(engine)
        {
        }

        void execute(const core::StepContext &context) override
        {
            engine_.execute_fused_inner(context);
        }

        std::uint64_t last_error_mask() const override
        {
            return engine_.last_error_mask();
        }

        void reset_error_mask() override
        {
            engine_.reset_error_mask();
        }

      private:
        core::IPdfEngine &engine_;
    };

    /// Late-node collision sweep backed by row-aligned contiguous x-runs.
    class PdfLateRunsSweep final : public core::IStabilitySweep
    {
      public:
        explicit PdfLateRunsSweep(core::IPdfEngine &engine) : engine_(engine)
        {
        }

        void execute(const core::StepContext &context) override
        {
            engine_.execute_late_runs(context);
        }

        std::uint64_t last_error_mask() const override
        {
            return engine_.last_error_mask();
        }

        void reset_error_mask() override
        {
            engine_.reset_error_mask();
        }

      private:
        core::IPdfEngine &engine_;
    };

    /**
     * @brief Adapter sweep that applies a boundary condition (Phase B1).
     *
     * The sweep owns the generic condition, so every boundary the scheduler runs
     * goes through the same entry point.  Ownership is unique: a condition is
     * bound to one sweep for the lifetime of the scheduler.
     */
    class BoundarySweep : public core::ISweep
    {
      public:
        explicit BoundarySweep(
            std::unique_ptr<core::IBoundaryCondition<core::BoundaryContext>> condition)
            : condition_(std::move(condition))
        {
        }

        void execute(const core::StepContext &context) override
        {
            if (!condition_)
                return;
            condition_->apply(
                StepStage::ApplyBoundary,
                core::BoundaryContext{context.parity, static_cast<std::uint64_t>(context.step)});
        }

      private:
        std::unique_ptr<core::IBoundaryCondition<core::BoundaryContext>> condition_;
    };

} // namespace opencal::pipeline
