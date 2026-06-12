#pragma once
// ============================================================================
//  physics_spec.hpp — PhysicsSpec data structure
// ============================================================================
//  Extracted from simulation.hpp.  Used by IPhysicsModel without pulling in
//  the full simulation pipeline.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <optional>

namespace opencal {

struct PhysicsSpec {
    core::real_t tau = 1.0;                            // primary: relaxation time
    core::real_t omega() const { return 1.0 / tau; }   // derived: relaxation frequency

    std::optional<core::Vector<core::real_t, 3>> body_force;
    bool need_force_field = false;

    // ── Diagnostics (populated by derive_physics; nullopt when not applicable) ──
    std::optional<double> L_lb;    // characteristic length in lattice cells
    std::optional<double> Re;      // Reynolds number
    std::optional<double> u_lbm;   // lattice velocity

    /// Validate invariants (called after derive_physics).
    void validate() const {
        ASSERT_ENSURE(tau > 0.5, ConfigValidationFailed, "Physics.tau",
                      "tau must be > 0.5 for LBM stability");
    }
};

} // namespace opencal
