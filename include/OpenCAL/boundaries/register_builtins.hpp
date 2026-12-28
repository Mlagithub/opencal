#pragma once
// ============================================================================
//  register_builtins.hpp — link anchor for the built-in registration tables
// ============================================================================

namespace opencal::boundaries
{

    /// Anchors the translation unit that holds every built-in boundary header.
    ///
    /// Conditions register themselves from their own header, but a static library
    /// only keeps object files whose symbols are referenced.  That translation unit
    /// defines nothing else, so without a reference from a linked path the linker
    /// drops it and every table stays empty — the failure would show up as
    /// "unsupported boundary condition" on a valid configuration, and only for
    /// consumers that do not include the aggregate header.
    void ensure_builtin_boundaries_linked();

} // namespace opencal::boundaries
