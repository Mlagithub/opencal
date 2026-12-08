// ============================================================================
//  channel.cpp — ChannelStorage bind_macro + to_device implementations
// ============================================================================

#include <OpenCAL/dynamics/channel.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <stdexcept>

namespace opencal::dynamics {

int ChannelStorage::bind_macro(const opencal::representation::pdf::MacroView* view)
{
    for (int h = 0; h < MAX_MACROS; ++h) {
        if (macros_rho_[h] == nullptr) {
            macros_rho_[h] = view->rho_data();
            macros_ux_[h]  = view->ux_data();
            macros_uy_[h]  = view->uy_data();
            macros_uz_[h]  = view->uz_data();
            return h;
        }
    }
    throw std::runtime_error("ChannelStorage: too many macro views (max 4)");
}

#ifdef OPENCAL_ENABLE_CUDA
DeviceExtraData ChannelStorage::to_device() const
{
    DeviceExtraData d{};
    for (int i = 0; i < MAX_SCALARS; ++i) {
        d.scalars_in[i]  = scalars_in_[i];
        d.scalars_out[i] = scalars_out_[i];
    }
    for (int i = 0; i < MAX_MACROS; ++i) {
        d.macros_rho[i] = macros_rho_[i];
        d.macros_ux[i]  = macros_ux_[i];
        d.macros_uy[i]  = macros_uy_[i];
        d.macros_uz[i]  = macros_uz_[i];
    }
    return d;
}
#endif

} // namespace opencal::dynamics
