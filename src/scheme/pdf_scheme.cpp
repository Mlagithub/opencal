#include <OpenCAL/scheme/pdf_scheme.hpp>

#include <algorithm>

namespace opencal::scheme
{

    void PdfScheme::clear_force_fields()
    {
        for (auto &force_field : force_fields_)
        {
            std::fill_n(force_field.fx_data(), force_field.num_nodes(), 0.0);
            std::fill_n(force_field.fy_data(), force_field.num_nodes(), 0.0);
            std::fill_n(force_field.fz_data(), force_field.num_nodes(), 0.0);
        }
    }

    void PdfScheme::sync_host_state()
    {
        scheduler_.sync_host_state();
    }

    void PdfScheme::execute(StepStage stage, core::span<const core::Index> /*nodes*/, int parity)
    {
        scheduler_.execute(stage, parity, time_step_.step());
    }

} // namespace opencal::scheme
