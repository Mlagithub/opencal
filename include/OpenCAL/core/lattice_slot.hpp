#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/lattice/lattice_macros.hpp>

namespace opencal::core
{

    /// Physical direction slot used by the single-buffer distribution layout.
    ///
    /// Opposite directions exchange slots when the parity changes: at even parity
    /// direction q occupies slot q, at odd parity it occupies slot opp[q]. This
    /// keeps every slot read and written by one node in a step.
    template <typename Lattice> OPENCAL_HOST_DEV constexpr int pdf_slot(int q, int parity)
    {
        return (parity & 1) == 0 ? q : Lattice::opp_at(q);
    }

} // namespace opencal::core
