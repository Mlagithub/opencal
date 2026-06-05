#pragma once

#include <OpenCAL/core/interfaces/ISweep.hpp>
#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/core/interfaces/IBoundaryProcessor.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <memory>
#include <span>

namespace opencal::lbm::pipeline {

/**
 * @brief Adapter sweep for collision-streaming on a batch of nodes.
 *
 * Two constructor forms:
 *   (dynamics, span)                    — direct span (inner/outer split).
 *   (dynamics, shared_ptr<IndexLists>, NodeFlag) — safe ownership; span
 *     resolved at execute() time from the IndexLists container.
 */
class DynamicsSweep : public core::ISweep {
public:
    /// Span constructor (backward compat — inner/outer split sweeps).
    DynamicsSweep(core::IDynamics& dynamics, std::span<const core::Index> indices)
        : dynamics_(dynamics), indices_(indices) {}

    /// Safe ownership constructor — IndexLists + NodeFlag.
    DynamicsSweep(core::IDynamics& dynamics,
                  std::shared_ptr<const domain::IndexLists> index_lists,
                  core::NodeFlag flag)
        : dynamics_(dynamics), index_lists_(std::move(index_lists)), flag_(flag) {}

    void execute(int current_parity, core::Index /*step*/) override {
        if (index_lists_)
            dynamics_.collide_and_stream_batch(index_lists_->get_nodes(flag_), current_parity);
        else
            dynamics_.collide_and_stream_batch(indices_, current_parity);
    }

    uint64_t last_error_mask() const override { return dynamics_.last_error_mask(); }

protected:
    core::IDynamics& dynamics_;
    std::span<const core::Index> indices_{};
    std::shared_ptr<const domain::IndexLists> index_lists_;
    core::NodeFlag flag_{};
};

// =============================================================================
// BackendDynamicsSweep — backend-parallel collision sweep
// =============================================================================

template <typename Backend>
class BackendDynamicsSweep : public core::ISweep {
public:
    /// Span constructor (backward compat — inner/outer split sweeps).
    BackendDynamicsSweep(core::IDynamics& dynamics, std::span<const core::Index> indices)
        : dynamics_(dynamics), indices_(indices) {}

    /// Safe ownership constructor — IndexLists + NodeFlag.
    BackendDynamicsSweep(core::IDynamics& dynamics,
                         std::shared_ptr<const domain::IndexLists> index_lists,
                         core::NodeFlag flag)
        : dynamics_(dynamics), index_lists_(std::move(index_lists)), flag_(flag) {}

    void execute(int current_parity, core::Index /*step*/) override {
        auto idxs = index_lists_ ? index_lists_->get_nodes(flag_) : indices_;
        Backend::execute(idxs, [this, current_parity](core::Index idx) {
            dynamics_.collide_one(idx, current_parity);
        });
    }

    uint64_t last_error_mask() const override { return dynamics_.last_error_mask(); }

private:
    core::IDynamics& dynamics_;
    std::span<const core::Index> indices_{};
    std::shared_ptr<const domain::IndexLists> index_lists_;
    core::NodeFlag flag_{};
};

/**
 * @brief Adapter sweep that applies a boundary condition (Phase B1).
 */
class BoundarySweep : public core::ISweep {
public:
    explicit BoundarySweep(std::shared_ptr<core::IBoundaryProcessor> bc)
        : bc_(std::move(bc)) {}

    void execute(int current_parity, core::Index /*step*/) override {
        bc_->apply(current_parity);
    }

private:
    std::shared_ptr<core::IBoundaryProcessor> bc_;
};

/**
 * @brief Pre-collision sweep (Phase A).
 */
class PreCollisionSweep : public core::ISweep {
public:
    /// Span constructor (backward compat).
    PreCollisionSweep(core::IDynamics& dynamics, std::span<const core::Index> indices)
        : dynamics_(dynamics), indices_(indices) {}

    /// Safe ownership constructor — IndexLists + NodeFlag.
    PreCollisionSweep(core::IDynamics& dynamics,
                      std::shared_ptr<const domain::IndexLists> index_lists,
                      core::NodeFlag flag)
        : dynamics_(dynamics), index_lists_(std::move(index_lists)), flag_(flag) {}

    void execute(int parity, core::Index /*step*/) override {
        auto idxs = index_lists_ ? index_lists_->get_nodes(flag_) : indices_;
        dynamics_.pre_collision_hook(idxs, parity);
    }

private:
    core::IDynamics& dynamics_;
    std::span<const core::Index> indices_{};
    std::shared_ptr<const domain::IndexLists> index_lists_;
    core::NodeFlag flag_{};
};

/**
 * @brief Post-collision sweep (Phase C).
 */
class PostCollisionSweep : public core::ISweep {
public:
    /// Span constructor (backward compat).
    PostCollisionSweep(core::IDynamics& dynamics, std::span<const core::Index> indices)
        : dynamics_(dynamics), indices_(indices) {}

    /// Safe ownership constructor — IndexLists + NodeFlag.
    PostCollisionSweep(core::IDynamics& dynamics,
                       std::shared_ptr<const domain::IndexLists> index_lists,
                       core::NodeFlag flag)
        : dynamics_(dynamics), index_lists_(std::move(index_lists)), flag_(flag) {}

    void execute(int parity, core::Index /*step*/) override {
        auto idxs = index_lists_ ? index_lists_->get_nodes(flag_) : indices_;
        dynamics_.post_collision_hook(idxs, parity);
    }

private:
    core::IDynamics& dynamics_;
    std::span<const core::Index> indices_{};
    std::shared_ptr<const domain::IndexLists> index_lists_;
    core::NodeFlag flag_{};
};

} // namespace opencal::lbm::pipeline
