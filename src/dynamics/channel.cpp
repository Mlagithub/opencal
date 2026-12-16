// ============================================================================
//  channel.cpp — ChannelStorage::bind_macro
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

} // namespace opencal::dynamics
