#pragma once
// ============================================================================
//  IForceFieldHost.hpp — representation-neutral per-node force binding
// ============================================================================
//
//  Cold-path contract implemented by schemes that accept a per-node body-force
//  field (Moment today; PDF binds its force through IPdfScheme).  Pipeline
//  code such as the immersed-body attachment binds a force field through this
//  interface instead of downcasting to a concrete scheme template.

#include <OpenCAL/domain/force_field.hpp>

namespace opencal
{

    class IForceFieldHost
    {
      public:
        virtual ~IForceFieldHost() = default;

        /// Bind `field` to local block `block_index`.  The scheme clears the
        /// field at the start of each step and its collision reads it through
        /// the same storage.  Returns false when the backend cannot apply a
        /// per-node force field (for example a device engine that only carries
        /// a uniform body force).
        virtual bool bind_force_field(int block_index, domain::ForceView field) = 0;
    };

} // namespace opencal
