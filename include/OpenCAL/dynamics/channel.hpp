#pragma once
// ============================================================================
//  channel.hpp — compile-time channel types + ChannelStorage
// ============================================================================
//
//  Replaces extra_data_handles.hpp (integer constants) and extra_data_view.hpp
//  (string-registration ExtraDataView) with typed, zero-overhead per-node data bus.
//
//  Channel types are compile-time tags with slot assignments:
//
//    Scalar distribution:
//      OrderParameter       scalar out, slot 0   — φ, written by coupling
//      LambdaN<D>           vector in,  base 0   — λn, Allen-Cahn sharpening
//      GradMu<D>            vector in,  base 3   — ∇μ, Cahn-Hilliard flux
//      AdvectionVelocity    macro ref,  slot 0   — peer fluid MacroView
//
//    Fluid distribution:
//      MPhiC<D>             vector in,  base 0   — m^(φC), ZCS mass flux
//      GradRho<D>           vector in,  base 3   — ∇ρ, ZCS density gradient
//
//  Binding:   channels.bind_out<OrderParameter>(phi_data)
//  Hot path:  channels.in_val<OrderParameter>(idx)
//             channels.in_ptr<LambdaN<D>>(d)[idx]
// ============================================================================

#include <OpenCAL/core/types.hpp>

namespace opencal::representation::pdf {
    class MacroView;
}

namespace opencal::dynamics {

// ============================================================================
//  Channel type tags — compile-time identifiers with slot assignment
// ============================================================================

namespace channel {

// ── Scalar distribution channels ──────────────────────────────────────

struct OrderParameter {           // φ — order parameter
    static constexpr int slot = 0;
    static constexpr bool is_output = true;
};

template <int D>
struct LambdaN {                  // λ n — Allen-Cahn sharpening flux direction
    static constexpr int base_slot = 0;
    static constexpr int dim = D;
};

template <int D>
struct GradMu {                   // ∇μ — Cahn-Hilliard chemical potential gradient
    static constexpr int base_slot = 3;
    static constexpr int dim = D;
};

struct AdvectionVelocity {        // cross-distribution MacroView reference
    static constexpr int slot = 0;
    static constexpr bool is_macro = true;
};

// ── Fluid distribution channels ───────────────────────────────────────

template <int D>
struct MPhiC {                    // m^(φC) — ZCS consistent mass flux correction
    static constexpr int base_slot = 0;
    static constexpr int dim = D;
};

template <int D>
struct GradRho {                  // ∇ρ — ZCS density gradient
    static constexpr int base_slot = 3;
    static constexpr int dim = D;
};

} // namespace channel

// ============================================================================
//  ChannelStorage — per-distribution typed data bus
// ============================================================================
//
//  Replaces ExtraDataView.  Same pointer-array layout, same hot-path
//  performance (integer-indexed array lookup), but with typed channel
//  access replacing integer-handle constants and string registration.
//  Compatible with the existing const ChannelStorage* parameter in
//  collision operators and relaxation kernel.

struct ChannelStorage {
    static constexpr int MAX_SCALARS = 32;
    static constexpr int MAX_MACROS  = 4;

    // ═════════════════════════════════════════════════════════════════
    //  Binding API (CPU-side setup)
    // ═════════════════════════════════════════════════════════════════

    /// Bind a scalar input channel.
    template <typename Channel>
    void bind_in(const core::real_t* data) {
        this->scalars_in_[Channel::base_slot] = data;
    }

    /// Bind a scalar output channel.
    template <typename Channel>
    void bind_out(core::real_t* data) {
        this->scalars_out_[Channel::slot] = data;
    }

    /// Bind a vector input channel (D consecutive slots from base_slot).
    template <typename Channel>
    void bind_vector_in(const core::real_t* const comps[]) {
        for (int d = 0; d < Channel::dim; ++d) {
            this->scalars_in_[Channel::base_slot + d] = comps[d];
        }
    }

    /// Register a cross-distribution MacroView reference.
    /// Returns the macro handle for use with macro_*_ptr(handle).
    int bind_macro(const opencal::representation::pdf::MacroView* view);

    // ═════════════════════════════════════════════════════════════════
    //  Hot-path accessors (OPENCAL_HOST_DEVICE, inline, zero overhead)
    // ═════════════════════════════════════════════════════════════════

    /// Read a scalar value at node idx. Returns 0 if channel not bound.
    template <typename Channel>
    OPENCAL_HOST_DEVICE core::real_t in_val(core::Index idx) const {
        const core::real_t* ptr = this->scalars_in_[Channel::base_slot];
        return ptr ? ptr[idx] : core::real_t(0);
    }

    /// Write a scalar value at node idx.
    template <typename Channel>
    OPENCAL_HOST_DEVICE void set_out(core::Index idx, core::real_t val) const {
        core::real_t* ptr = this->scalars_out_[Channel::slot];
        if (ptr) ptr[idx] = val;
    }

    /// Get raw pointer for a scalar input channel.
    template <typename Channel>
    OPENCAL_HOST_DEVICE const core::real_t* in_ptr() const {
        return this->scalars_in_[Channel::base_slot];
    }

    /// Get raw pointer for d-th component of a vector input channel.
    template <typename Channel>
    OPENCAL_HOST_DEVICE const core::real_t* in_ptr(int d) const {
        return this->scalars_in_[Channel::base_slot + d];
    }

    /// Get raw pointer for a scalar output channel.
    template <typename Channel>
    OPENCAL_HOST_DEVICE core::real_t* out_ptr() const {
        return this->scalars_out_[Channel::slot];
    }

    // ── Macro reference accessors (handle-based, same as ExtraDataView) ──

    OPENCAL_HOST_DEVICE const core::real_t* macro_rho_ptr(int h) const { return macros_rho_[h]; }
    OPENCAL_HOST_DEVICE const core::real_t* macro_ux_ptr(int h)  const { return macros_ux_[h]; }
    OPENCAL_HOST_DEVICE const core::real_t* macro_uy_ptr(int h)  const { return macros_uy_[h]; }
    OPENCAL_HOST_DEVICE const core::real_t* macro_uz_ptr(int h)  const { return macros_uz_[h]; }

    // ═════════════════════════════════════════════════════════════════
    //  GPU conversion
    // ═════════════════════════════════════════════════════════════════
#ifdef OPENCAL_ENABLE_CUDA
    struct DeviceExtraData to_device() const;
#endif

    // ── Storage (public for DeviceExtraData construction) ────────────
    const core::real_t* scalars_in_[MAX_SCALARS] = {};
    core::real_t*       scalars_out_[MAX_SCALARS] = {};
    const core::real_t* macros_rho_[MAX_MACROS] = {};
    const core::real_t* macros_ux_[MAX_MACROS] = {};
    const core::real_t* macros_uy_[MAX_MACROS] = {};
    const core::real_t* macros_uz_[MAX_MACROS] = {};
};

} // namespace opencal::dynamics
