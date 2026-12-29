#include <OpenCAL/backend/cpu_omp.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

#include "pdf_builder_internal.hpp"

namespace opencal
{
    void compile_pdf_force_fields(CompileContext &ctx, scheme::PdfScheme &pdf)
    {
        // ── Register the force fields of every local block ──
        for (auto &blk : ctx.sim.blocks)
            for (auto &d : blk.distributions)
                if (d.has_force_field && d.force_view)
                    pdf.add_force_field(*d.force_view);
    }

} // namespace opencal
