#pragma once
// ============================================================================
//  pdf_collision_config.hpp — cold-path configuration of a PDF collision
// ============================================================================
//
//  Physics models need to configure the concrete collision policy after it is
//  built (advection handle, source mobility, body force).  Keeping these on a
//  small optional interface lets PullEngine own a type-erased operator without
//  exposing the concrete policy type.  Every method has a no-op default, so a
//  policy that does not need a particular knob is unaffected.

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>

#include <configweave/config.h>

namespace opencal::dynamics
{

    class IPdfCollisionConfig
    {
      public:
        virtual ~IPdfCollisionConfig() = default;

        virtual void configure(const cfg::View & /*cfg*/)
        {
        }

        virtual core::Vector<core::real_t, 3> body_force() const
        {
            return {};
        }

        /// Replace the lattice-unit body force (used by refined levels whose
        /// step and spacing are both scaled).
        virtual void set_body_force(const core::Vector<core::real_t, 3> & /*force*/)
        {
        }

        /// Handle of the macroscopic view the scalar collision advects with.
        virtual void set_advection_macro_handle(int /*handle*/)
        {
        }

        /// Mobility of the scalar source term (phase-field Cahn-Hilliard).
        virtual void set_source_mobility(core::real_t /*mobility*/)
        {
        }
    };

} // namespace opencal::dynamics
