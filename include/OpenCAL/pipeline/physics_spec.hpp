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
    core::real_t omega = 1.0;
    core::real_t tau   = 1.0;
    std::optional<core::Vector<core::real_t, 3>> body_force;
    bool need_force_field = false;
};

} // namespace opencal
