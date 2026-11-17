#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <configweave/config.h>

namespace opencal::domain { class ForceView; }

namespace opencal::core {

/**
 * @brief Three-level interface for LBM collision models (dynamics).
 *
 * @section level1 Level 1 — Core fused interface (mandatory)
 * collide_and_stream_batch() is the fused collide-and-stream entry point
 * for the Pull scheme.  All collision operators MUST implement it.
 * Internally, implementations should follow the Gather-then-Collapse
 * two-phase template provided by dynamics/relaxation/relaxation_kernel.hpp.
 *
 * @section level2 Level 2 — Optional pre/post collision hooks
 * For physics that need a full-domain snapshot before collision
 * (e.g. Shan-Chen multiphase interaction force) or post-collision
 * correction (e.g. IBM body force).  Default implementations are empty
 * so BGK and other simple collision operators pay zero overhead.
 *
 * @section level3 Level 3 — Compile-time combinator decorators
 * Turbulence models (SGS), force schemes, and moment-space transforms are
 * applied via compile-time template combinators (AddSGS<C, SgsModel>,
 * AddForce<C, ForceScheme>, LiftToMomentSpace<C, Transform>), not virtual
 * inheritance.  See dynamics/collision/, dynamics/force/, dynamics/sgs/
 * for the combinator library.
 */
class IDynamics {
public:
    virtual ~IDynamics() = default;

    // =========================================================================
    // Level 1: Core fused interface (must override)
    // =========================================================================

    /**
     * @brief Execute collision and streaming on a batch of nodes.
     *
     * @param indices         Active nodes to process.
     * @param current_parity  Parity for reading (0 or 1).
     *                        The operator writes to (1 - current_parity).
     */
    virtual void collide_and_stream_batch(
        core::span<const Index> indices, int current_parity) = 0;

    /// Per-node collision entry point for backend-parallel execution.
    /// Default delegates to collide_and_stream_batch with a single-element span.
    /// Override for direct gather_then_collapse call (avoids span construction).
    virtual void collide_one(Index idx, int current_parity) {
        const Index arr[1] = {idx};
        collide_and_stream_batch(core::span<const Index>(arr, 1), current_parity);
    }

    // =========================================================================
    // Level 2: Optional pre/post collision hooks (default: no-op)
    // =========================================================================

    /// Whether this collision operator needs a pre-collision neighbor scan.
    /// Override to return true for Shan-Chen multiphase, etc.
    virtual bool needs_pre_collision_hook() const { return false; }

    /// Pre-collision scan (Phase A).  E.g. compute Shan-Chen interaction
    /// force from neighbor densities and write to ForceView.
    virtual void pre_collision_hook(
        core::span<const Index> /*indices*/, int /*parity*/) {}

    /// Whether this collision operator needs a post-collision correction.
    virtual bool needs_post_collision_hook() const { return false; }

    /// Post-collision correction (Phase C).  E.g. IBM body-force correction.
    virtual void post_collision_hook(
        core::span<const Index> /*indices*/, int /*parity*/) {}

    // =========================================================================
    // Stability guard mask (written by collision kernel, read by Scheduler)
    // =========================================================================

    /// Bitmask of stability violations detected during the last
    /// collide_and_stream_batch() call.  Reset at the start of each step.
    /// Bits: 0 = negative density, 1 = NaN density, 2 = Mach >= c_s.
    virtual uint64_t last_error_mask() const { return 0; }

    // =========================================================================
    // Configuration Injection
    // =========================================================================

    /// Set the per-node force field pointer (for Boussinesq buoyancy, etc.).
    /// Default no-op; ComposedDynamics and interaction wrappers override to enable force reading.
    virtual void set_force_field(const domain::ForceView* /*ff*/) {}

    /// Set the ChannelStorage pointer for per-node coupling data.
    /// Default no-op; ComposedDynamics overrides to enable passthrough.
    virtual void set_channels(const void* /*channels*/) {}

    /// Configure from a read-only config view (body force, SGS constants, etc.).
    /// Called once after construction; default is no-op.
    virtual void configure(const cfg::View& /*cfg*/) {}

    /// Constant body force vector (for GPU device params). Default zero.
    virtual core::Vector<core::real_t, 3> body_force() const { return {}; }
};

} // namespace opencal::core
