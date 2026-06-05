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
 * Processes all nodes via collide_and_stream_batch (serial, non-templated).
 * For backend-parallel execution, use BackendDynamicsSweep<Backend>.
 */
class DynamicsSweep : public core::ISweep {
public:
    DynamicsSweep(core::IDynamics& dynamics, std::span<const core::Index> indices)
        : dynamics_(dynamics), indices_(indices) {}

    void execute(int current_parity, core::Index /*step*/) override {
        dynamics_.collide_and_stream_batch(indices_, current_parity);
    }

    uint64_t last_error_mask() const override { return dynamics_.last_error_mask(); }

protected:
    core::IDynamics& dynamics_;
    std::span<const core::Index> indices_;
};

// =============================================================================
// BackendDynamicsSweep — backend-parallel collision sweep
// =============================================================================

/**
 * @brief Backend-parallel collision sweep for inner/outer nodes.
 *
 * Uses Backend::execute() to parallelise per-node collision via
 * IDynamics::collide_one().  The Backend template parameter enables
 * compile-time dispatch to CpuSerial (debug) or CpuOmp (release).
 *
 * @tparam Backend  Execution policy (CpuSerial, CpuOmp, future CpuTbb, GpuCuda).
 */
template <typename Backend>
class BackendDynamicsSweep : public core::ISweep {
public:
    BackendDynamicsSweep(core::IDynamics& dynamics, std::span<const core::Index> indices)
        : dynamics_(dynamics), indices_(indices) {}

    void execute(int current_parity, core::Index /*step*/) override {
        Backend::execute(indices_, [this, current_parity](core::Index idx) {
            dynamics_.collide_one(idx, current_parity);
        });
    }

    uint64_t last_error_mask() const override { return dynamics_.last_error_mask(); }

private:
    core::IDynamics& dynamics_;
    std::span<const core::Index> indices_;
};

/**
 * @brief Adapter sweep that applies a boundary condition (Phase B1).
 */
class BoundarySweep : public core::ISweep {
public:
    explicit BoundarySweep(std::shared_ptr<core::IBoundaryProcessor> bc)
        : bc_(std::move(bc)) {}

    void execute(int current_parity, core::Index /*step*/) override {
        // In Pull scheme, boundaries pre-fill the current parity in-place
        // before fluid nodes pull from them (Phase B2/B3).
        bc_->apply(current_parity);
    }

private:
    std::shared_ptr<core::IBoundaryProcessor> bc_;
};

/**
 * @brief Pre-collision sweep (Phase A).
 *
 * Executes IDynamics::pre_collision_hook() for collision operators that
 * need a full-domain density snapshot before collision (e.g. Shan-Chen).
 */
class PreCollisionSweep : public core::ISweep {
public:
    PreCollisionSweep(core::IDynamics& dynamics, std::span<const core::Index> indices)
        : dynamics_(dynamics), indices_(indices) {}

    void execute(int parity, core::Index /*step*/) override {
        dynamics_.pre_collision_hook(indices_, parity);
    }

private:
    core::IDynamics& dynamics_;
    std::span<const core::Index> indices_;
};

/**
 * @brief Post-collision sweep (Phase C).
 *
 * Executes IDynamics::post_collision_hook() for collision operators that
 * need a post-collision correction (e.g. IBM body force).
 */
class PostCollisionSweep : public core::ISweep {
public:
    PostCollisionSweep(core::IDynamics& dynamics, std::span<const core::Index> indices)
        : dynamics_(dynamics), indices_(indices) {}

    void execute(int parity, core::Index /*step*/) override {
        dynamics_.post_collision_hook(indices_, parity);
    }

private:
    core::IDynamics& dynamics_;
    std::span<const core::Index> indices_;
};

} // namespace opencal::lbm::pipeline
