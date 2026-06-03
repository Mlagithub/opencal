#pragma once

#include <OpenCAL/lbm/core/interfaces/ISweep.hpp>
#include <OpenCAL/lbm/core/interfaces/IDynamics.hpp>
#include <OpenCAL/lbm/core/interfaces/IBoundaryProcessor.hpp>
#include <memory>
#include <span>

namespace opencal::lbm::pipeline {

/**
 * @brief Adapter sweep that executes a collision-streaming step on a batch of nodes.
 */
class DynamicsSweep : public core::ISweep {
public:
    DynamicsSweep(core::IDynamics& dynamics, std::span<const core::Index> indices)
        : dynamics_(dynamics), indices_(indices) {}

    void execute(int current_parity, core::Index /*step*/) override {
        dynamics_.collide_and_stream_batch(indices_, current_parity);
    }

private:
    core::IDynamics& dynamics_;
    std::span<const core::Index> indices_;
};

/**
 * @brief Adapter sweep that applies a boundary condition.
 */
class BoundarySweep : public core::ISweep {
public:
    explicit BoundarySweep(std::shared_ptr<core::IBoundaryProcessor> bc)
        : bc_(bc) {}

    void execute(int current_parity, core::Index /*step*/) override {
        // For a Pull scheme, boundaries pre-fill the boundary nodes in current_parity
        // before the fluid nodes pull from them.
        bc_->apply(current_parity);
    }

private:
    std::shared_ptr<core::IBoundaryProcessor> bc_;
};

} // namespace opencal::lbm::pipeline
