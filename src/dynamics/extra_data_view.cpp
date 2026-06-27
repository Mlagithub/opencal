// ============================================================================
//  extra_data_view.cpp — ExtraDataView registration method implementations
// ============================================================================

#include <OpenCAL/dynamics/extra_data_view.hpp>
#include <OpenCAL/domain/field_view.hpp>

#include <stdexcept>
#include <string>

namespace opencal::dynamics {

int ExtraDataView::reg_scalar_in(const std::string& name,
                                  const domain::ScalarView* view)
{
    if (next_scalar_in_ >= MAX_SCALARS) {
        throw std::runtime_error(
            "ExtraDataView: too many read-only scalars (max " +
            std::to_string(MAX_SCALARS) + ")");
    }
    int handle = next_scalar_in_++;
    scalars_in_ptr_[handle] = view->data();
    name_to_handle_[name] = handle;
    return handle;
}

int ExtraDataView::reg_scalar_out(const std::string& name,
                                   domain::ScalarView* view)
{
    if (next_scalar_out_ >= MAX_SCALARS) {
        throw std::runtime_error(
            "ExtraDataView: too many read-write scalars (max " +
            std::to_string(MAX_SCALARS) + ")");
    }
    int handle = next_scalar_out_++;
    scalars_out_ptr_[handle] = view->data();
    name_to_handle_[name] = handle;
    return handle;
}

int ExtraDataView::reg_vector_in(const std::string& name,
                                  const domain::ScalarView* comps[], int D)
{
    if (next_scalar_in_ + D > MAX_SCALARS) {
        throw std::runtime_error(
            "ExtraDataView: not enough scalar slots for vector \"" +
            name + "\" (need " + std::to_string(D) + ", have " +
            std::to_string(MAX_SCALARS - next_scalar_in_) + ")");
    }
    int base_handle = next_scalar_in_;
    for (int d = 0; d < D; ++d) {
        scalars_in_ptr_[next_scalar_in_++] = comps[d]->data();
    }
    name_to_handle_[name] = base_handle;
    return base_handle;
}

int ExtraDataView::reg_scalar_in_ptr(const std::string& name,
                                      const core::real_t* data)
{
    if (next_scalar_in_ >= MAX_SCALARS) {
        throw std::runtime_error(
            "ExtraDataView: too many read-only scalars (max " +
            std::to_string(MAX_SCALARS) + ")");
    }
    int handle = next_scalar_in_++;
    scalars_in_ptr_[handle] = data;
    name_to_handle_[name] = handle;
    return handle;
}

int ExtraDataView::reg_macro(const std::string& name,
                              const domain::MacroView* view)
{
    if (next_macro_ >= MAX_MACROS) {
        throw std::runtime_error(
            "ExtraDataView: too many macro views (max " +
            std::to_string(MAX_MACROS) + ")");
    }
    int handle = next_macro_++;
    macros_rho_[handle] = view->rho_data();
    macros_ux_[handle]  = view->ux_data();
    macros_uy_[handle]  = view->uy_data();
    macros_uz_[handle]  = view->uz_data();
    name_to_handle_[name] = handle;
    return handle;
}

#ifdef OPENCAL_ENABLE_CUDA
DeviceExtraData ExtraDataView::to_device() const
{
    DeviceExtraData d{};
    for (int i = 0; i < MAX_SCALARS; ++i) {
        d.scalars_in[i]  = scalars_in_ptr_[i];
        d.scalars_out[i] = scalars_out_ptr_[i];
    }
    for (int i = 0; i < MAX_MACROS; ++i) {
        d.macros_rho[i] = macros_rho_[i];
        d.macros_ux[i]  = macros_ux_[i];
        d.macros_uy[i]  = macros_uy_[i];
        d.macros_uz[i]  = macros_uz_[i];
    }
    d.num_scalars_in  = next_scalar_in_;
    d.num_scalars_out = next_scalar_out_;
    d.num_macros      = next_macro_;
    return d;
}
#endif

} // namespace opencal::dynamics
