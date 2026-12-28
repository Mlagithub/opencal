#pragma once
// ============================================================================
//  gpu_pdf_mirror.hpp — ping-pong device pointers for the fused GPU PDF step
// ============================================================================
//
//  The fused gather+collision kernel reads the pre-step parity slots of the
//  source nodes and writes the post-collision state to a second device buffer.
//  The two buffers are swapped on the host after the step, so every GPU
//  component (collision, boundary, halo, observers) reads the active buffer
//  through this small holder instead of a pointer captured once at compile.

#include <OpenCAL/core/types.hpp>

#include <memory>

namespace opencal::backend
{

    struct GpuPdfMirror
    {
        core::real_t *buffers[2] = {nullptr, nullptr};
        int current = 0;
        /// Keeps the second device buffer alive while the holder is referenced.
        std::shared_ptr<void> second_owner;

        core::real_t *current_ptr() const noexcept
        {
            return buffers[current];
        }
        core::real_t *other_ptr() const noexcept
        {
            return buffers[1 - current];
        }
        void swap() noexcept
        {
            current ^= 1;
        }
    };

} // namespace opencal::backend
