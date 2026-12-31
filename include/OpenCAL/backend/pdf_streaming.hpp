#pragma once
// ============================================================================
//  pdf_streaming.hpp — execution policy for the single-buffer streaming pass
// ============================================================================
//
//  The streaming pass itself lives in representation/pdf/streaming.hpp and
//  only knows how to cut its work into independent tasks; this header binds
//  those tasks to the selected backend.  Keeping the binding here lets the
//  representation layer stay free of backend includes while the parallel
//  execution still goes through the one run_range switch every other CPU
//  stage uses.

#include <OpenCAL/backend/executor.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/domain/link_table.hpp>
#include <OpenCAL/representation/pdf/streaming.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

namespace opencal::backend
{

    /// Run one streaming phase of a single-buffer distribution under `backend`.
    /// CpuSerial runs the tasks inline, CpuOmp spreads them over the OpenMP
    /// pool; the tasks touch disjoint slots, so the result does not depend on
    /// the backend or the thread count.
    template <typename Lattice>
    void stream_pdf_in_place(representation::pdf::PdfView<Lattice> &pdfs, int parity,
                             const domain::LinkTable &links,
                             const representation::pdf::PdfStreamPartition *partition,
                             PdfStreamPhase phase, BackendKind backend)
    {
        representation::pdf::stream_pdf_in_place<Lattice>(
            pdfs, parity, links, partition, phase,
            [backend](core::Index begin, core::Index end, auto &&body)
            { run_range(backend, begin, end, body); });
    }

    /// Run the cross-brick portion of the inner streaming pass under `backend`.
    template <typename Lattice>
    void stream_pdf_inner_cross_brick(representation::pdf::PdfView<Lattice> &pdfs, int parity,
                                      const domain::LinkTable &links,
                                      const representation::pdf::PdfStreamPartition &partition,
                                      BackendKind backend)
    {
        representation::pdf::stream_pdf_inner_cross_brick<Lattice>(
            pdfs, parity, links, partition,
            [backend](core::Index begin, core::Index end, auto &&body)
            { run_range(backend, begin, end, body); });
    }

} // namespace opencal::backend
