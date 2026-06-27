#pragma once
// ============================================================================
//  extra_data_view.hpp — ExtraDataView: per-node extra data bus
// ============================================================================
//
//  ExtraDataView provides a unified, non-owning access layer for per-node
//  scalar/vector/macro fields that collision operators need beyond the
//  standard (f_in, rho, u, force, d_params) tuple.
//
//  Design:
//   - Registration phase (CPU only): string → handle mapping, ScalarView
//     and MacroView pointers are resolved to raw data pointers.
//   - Hot path (CPU + GPU): raw real_t* arrays accessed via integer handles.
//     Zero indirect calls, compiler can vectorize.
//   - GPU: DeviceExtraData is a POD copy of the pointer arrays.
//
//  Usage:
//    ExtraDataView extra;
//    extra.reg_scalar_in("m_phi_c_x", &scalar_view);
//    // ...
//    const real_t* ptr = extra.scalar_in_ptr(handle);  // hot path
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>

#include <string>
#include <unordered_map>

// Forward declarations (full definitions in domain/field_view.hpp)
namespace opencal::domain {
    class ScalarView;
    class MacroView;
}

namespace opencal::dynamics {

// ============================================================================
//  ExtraDataView — CPU-side data bus with registration + hot path access
// ============================================================================
struct ExtraDataView {
    static constexpr int MAX_SCALARS = 32;
    static constexpr int MAX_MACROS  = 4;

    // =========================================================================
    //  Registration API (CPU only — not OPENCAL_HOST_DEVICE)
    // =========================================================================

    /// Register a read-only scalar channel. Returns integer handle.
    int reg_scalar_in(const std::string& name, const domain::ScalarView* view);

    /// Register a read-write scalar channel. Returns integer handle.
    int reg_scalar_out(const std::string& name, domain::ScalarView* view);

    /// Register a read-only vector channel (D consecutive ScalarView components).
    /// Returns the base handle (components occupy handles handle..handle+D-1).
    int reg_vector_in(const std::string& name,
                      const domain::ScalarView* comps[], int D);

    /// Register a cross-distribution MacroView reference. Returns integer handle.
    int reg_macro(const std::string& name, const domain::MacroView* view);

    /// Register a read-only scalar channel from a raw real_t* pointer (no ScalarView wrapper).
    /// Used when the data source is not a ScalarView (e.g., ForceView::fx_data()).
    int reg_scalar_in_ptr(const std::string& name, const core::real_t* data);

    // =========================================================================
    //  Hot path accessors (defined in-body, implicitly inline, zero overhead)
    //  OPENCAL_HOST_DEVICE added in Phase 4 for GPU compatibility.
    // =========================================================================

    const core::real_t* scalar_in_ptr(int handle) const {
        return scalars_in_ptr_[handle];
    }

    core::real_t* scalar_out_ptr(int handle) const {
        return scalars_out_ptr_[handle];
    }

    const core::real_t* macro_rho_ptr(int handle) const {
        return macros_rho_[handle];
    }
    const core::real_t* macro_ux_ptr(int handle) const {
        return macros_ux_[handle];
    }
    const core::real_t* macro_uy_ptr(int handle) const {
        return macros_uy_[handle];
    }
    const core::real_t* macro_uz_ptr(int handle) const {
        return macros_uz_[handle];
    }

    /// Number of registered channels (for validation / debugging).
    int num_scalars_in()  const { return next_scalar_in_; }
    int num_scalars_out() const { return next_scalar_out_; }
    int num_macros()      const { return next_macro_; }

    // =========================================================================
    //  GPU conversion: creates a POD DeviceExtraData for kernel launch
    // =========================================================================
#ifdef OPENCAL_ENABLE_CUDA
    struct DeviceExtraData to_device() const;
#endif

private:
    // ── Hot path storage: raw pointer arrays ───────────────────────
    const core::real_t* scalars_in_ptr_[MAX_SCALARS] = {};
    core::real_t*       scalars_out_ptr_[MAX_SCALARS] = {};
    const core::real_t* macros_rho_[MAX_MACROS] = {};
    const core::real_t* macros_ux_[MAX_MACROS] = {};
    const core::real_t* macros_uy_[MAX_MACROS] = {};
    const core::real_t* macros_uz_[MAX_MACROS] = {};

    int next_scalar_in_  = 0;
    int next_scalar_out_ = 0;
    int next_macro_      = 0;

    // ── Registration mapping (CPU only, not accessed on hot path) ─
    std::unordered_map<std::string, int> name_to_handle_;
};

// ============================================================================
//  DeviceExtraData — POD struct for GPU kernel launch
// ============================================================================
#ifdef OPENCAL_ENABLE_CUDA
struct DeviceExtraData {
    const core::real_t* __restrict scalars_in[ExtraDataView::MAX_SCALARS];
    core::real_t* __restrict       scalars_out[ExtraDataView::MAX_SCALARS];
    const core::real_t* __restrict macros_rho[ExtraDataView::MAX_MACROS];
    const core::real_t* __restrict macros_ux[ExtraDataView::MAX_MACROS];
    const core::real_t* __restrict macros_uy[ExtraDataView::MAX_MACROS];
    const core::real_t* __restrict macros_uz[ExtraDataView::MAX_MACROS];
    int num_scalars_in;
    int num_scalars_out;
    int num_macros;
};
#endif

} // namespace opencal::dynamics
