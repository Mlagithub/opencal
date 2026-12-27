#pragma once

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/io/state_codec_pdf.hpp>

namespace opencal::io
{

    /**
     * @brief Restart codec for the single-buffer PDF representation.
     *
     * The shared state header carries version, grid, clock, parity and block
     * layout; the PDF payload holds logical distribution directions, the
     * macroscopic field, the flag field and optional scalar, temperature and
     * force fields.
     */
    template <typename Lattice> using PdfCheckpointCodec = PdfStateCodec<Lattice>;

} // namespace opencal::io
