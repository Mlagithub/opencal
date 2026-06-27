#pragma once
// ============================================================================
//  extra_data_handles.hpp — Compile-time handle constants for ExtraDataView
// ============================================================================
//
//  These integer constants identify data channels within ExtraDataView.
//  Collision operators use them to access per-node scalar/vector fields
//  through the raw-pointer API (scalar_in_ptr / macro_ux_ptr / etc.).
//
//  Design principles:
//   - Scalar/vector handles are compile-time constants (fixed allocation).
//   - Macro handles are runtime-assigned by reg_macro() (dynamic allocation),
//     stored in the collision operator instance (e.g. advection_macro_handle_).
//   - Handle ranges are non-overlapping to allow simple pointer arithmetic.
//
//  Allocation layout (per distribution's ExtraDataView):
//    scalars_in [0..31]:  read-only scalars
//    scalars_out[0..31]:  read-write scalars
//    macros     [0..3]:   cross-distribution MacroView references
//
//  Scalars are numbered independently in [0, MAX_SCALARS); vectors occupy
//  D consecutive scalar slots starting at their base handle.
// ============================================================================

namespace opencal::extra_handles {

// ── Scalar handles (read-write, per-distribution global) ──────────
inline constexpr int ORDER_PARAMETER = 0;  // φ (phase-field order parameter)

// ── Vector handles (read-only, D components in consecutive slots) ─
// Phase-field Allen-Cahn: λ n (chemical potential gradient direction)
// (registered in scalar distribution's ExtraDataView)
inline constexpr int LAMBDA_N   = 0;  // λ n_x, λ n_y, λ n_z  → slots 0..D-1

// ZCS conserved fluid: m^(φC) (composition-dependent correction)
// (registered in fluid distribution's ExtraDataView — independent from scalar's)
inline constexpr int M_PHI_C    = 0;  // m_c_x, m_c_y, m_c_z     → slots 0..D-1

// ZCS conserved fluid: ∇ρ (density gradient)
// Reserved at fixed offset 3 (max D) to avoid overlap with M_PHI_C.
inline constexpr int GRAD_RHO   = 3;  // grad_rho_x, grad_rho_y, grad_rho_z → slots 3..5

// Cahn-Hilliard: ∇μ (chemical potential gradient)
// Used by ChemicalPotentialCHSource in scalar distribution's ExtraDataView.
// Resides at offset 3 (max D) — separate ExtraDataView from GRAD_RHO above.
inline constexpr int GRAD_MU    = 3;  // grad_mu_x, grad_mu_y, grad_mu_z  → slots 3..5

// ── Macro handles ─────────────────────────────────────────────────
// Allocated dynamically by ExtraDataView::reg_macro().
// No compile-time constants here — collision operators store the handle
// received from reg_macro() as an instance member.
//
// Example:
//   int adv_handle = extra.reg_macro("advection_velocity", &peer_macro);
//   collision.set_advection_macro_handle(adv_handle);

} // namespace opencal::extra_handles
