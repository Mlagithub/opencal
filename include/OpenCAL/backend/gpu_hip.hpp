#pragma once

// ============================================================================
//  HIP GPU backend — placeholder (future AMD GPU support)
// ============================================================================
//
//  The CUDA path is implemented first.  After CUDA stabilises, the common
//  GPU abstractions will be extracted and HIP-ified.  See §11 of
//  doc/gpu_backend_design.md for the platform abstraction strategy.

namespace opencal::backend
{

    /// Placeholder namespace tag for future HIP backend.
    struct Hip
    {
    };

} // namespace opencal::backend
