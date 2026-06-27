#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/neighbor_offsets.hpp>
#include <OpenCAL/dynamics/macroscopic.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>
#include <OpenCAL/dynamics/extra_data_view.hpp>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>

namespace opencal::dynamics::relaxation {

// ============================================================================
// Error mask bit definitions for stability guard reporting
// ============================================================================
inline constexpr uint64_t ERR_NEGATIVE_DENSITY = 1ULL << 0;
inline constexpr uint64_t ERR_NAN_DENSITY       = 1ULL << 1;
inline constexpr uint64_t ERR_MACH_EXCEEDED     = 1ULL << 2;

/**
 * @brief Gather-then-Collapse two-phase kernel for LBM Pull-scheme collision.
 *
 * This is the canonical inner-loop template shared by all collision operators
 * (BGK, TRT, MRT, Cumulant, etc.).
 *
 * Phase 1 — GATHER:
 *   For each Lattice direction i, read f_i from the neighbor at x - c_i
 *   (i.e., pull from the opposite direction).  Uses domain::neighbor_index()
 *   with bounds checking (safe path).  Out-of-bounds neighbors fall back to
 *   half-way bounce-back using the local node's opp[i] population.
 *
 * Phase 2 — COLLAPSE:
 *   compute_macro(f_in) → (rho, u)
 *   Stability guard (in registers, zero extra memory reads):
 *     err_mask |= (rho <= 0) | isnan(rho) | (|u|² >= cs²)
 *   Write macroscopic state to MacroView
 *   relax_op(f_in, rho, u) → f_out
 *   Write f_out to PdfView[next_parity]
 *
 * @tparam Lattice    Lattice descriptor (D2Q9, D3Q19, D3Q27).
 * @tparam RelaxOp    Callable with signature:
 *     std::array<real_t, Q> relax(
 *         const std::array<real_t, Q>& f_in,
 *         real_t rho,
 *         const Vector<real_t, D>& u,
 *         const Vector<real_t, D>& force) const;
 *
 * @param pdfs       PdfView (read from parity, write to 1-parity).
 * @param macro      MacroView (write ρ, u).
 * @param idx        Current node flat index.
 * @param parity     Current time-step parity for reading.
 * @param relax_op   Collision operator's relax function.
 * @param[out] err_mask  Accumulated stability bitmask (OR-ed, not overwritten).
 * @param force      Per-node body force (read from ForceView in collide_and_stream).
 *
 * Grid dimensions and periodicity are queried from PdfView.
 */
template <typename Lattice, typename RelaxOp>
inline void gather_then_collapse(
    domain::PdfView<Lattice>& pdfs,
    domain::MacroView& macro,
    core::Index idx,
    int parity,
    const RelaxOp& relax_op,
    uint64_t& err_mask,
    const core::Vector<core::real_t, Lattice::D>& force = {},
    const ExtraDataView* extra = nullptr)
{
    constexpr int Q = Lattice::Q;
    constexpr int D = Lattice::D;
    const int next_parity = 1 - parity;

    const core::Index Nx = pdfs.nx();
    const core::Index Ny = pdfs.ny();
    const core::Index Nz = pdfs.nz();
    const bool per_x = pdfs.per_x();
    const bool per_y = pdfs.per_y();
    const bool per_z = pdfs.per_z();

    // =========================================================================
    // Phase 1: GATHER — pull f_i from each neighbor at x - c_i
    // =========================================================================
    std::array<core::real_t, Q> f_in;

    for (int i = 0; i < Q; ++i) {
        int gather_dir = Lattice::opp[i];
        auto opt_neighbor = domain::BlockDomain::neighbor_static<Lattice>(
            idx, gather_dir, Nx, Ny, Nz, per_x, per_y, per_z);

        if (opt_neighbor) {
            f_in[i] = pdfs.f(*opt_neighbor, i, parity);
        } else {
            // Half-way bounce-back fallback for domain boundaries
            f_in[i] = pdfs.f(idx, Lattice::opp[i], parity);
        }
    }

    // =========================================================================
    // Phase 2: COLLAPSE — macroscopic → stability → relax → write
    // =========================================================================

    core::real_t rho;
    core::Vector<core::real_t, D> u;

    if constexpr (has_custom_macro_compute_v<RelaxOp, Lattice>) {
        // ── Custom path (scalar φ): collision operator computes macro + writes MacroView ──
        core::real_t u_arr[D];
        relax_op.compute_and_write_macro(
            f_in.data(), idx, extra, rho, u_arr, macro, force);
        for (int d = 0; d < D; ++d) u[d] = u_arr[d];

        err_mask |= ASSERT_LBM_STABLE_MASK(rho, u.norm_sq(), Lattice::cs_sq);
        // Scalar φ can be negative — only check Mach number and NaN.
        // ZCS fluid density must be positive — full check including rho≤0.
        if constexpr (RelaxOp::force_variant == ForceVariant::Zcs) {
            OPENCAL_HOT_STABILITY_CHECK(rho, u.norm_sq(), Lattice::cs_sq, idx);
        } else {
            OPENCAL_HOT_STABILITY_CHECK_MACH(rho, u.norm_sq(), Lattice::cs_sq, idx);
        }
    } else {
        // ── Default path: standard LBM (Navier-Stokes half-force correction) ──
        auto f_accessor = [&](int i) { return f_in[i]; };
        rho = compute_rho<Lattice>(f_accessor);
        u = compute_velocity<Lattice>(f_accessor, rho);
        macro.rho(idx) = rho;
        core::Vector<core::real_t, D> u_phy = u + force / (core::real_t(2) * rho);
        macro.template set_velocity<D>(idx, u_phy);

        // Stability guard: full check including rho≤0 (valid for fluid density)
        uint64_t local_err = ASSERT_LBM_STABLE_MASK(rho, u.norm_sq(), Lattice::cs_sq);
        if (local_err) {
            OPENCAL_HOT_STABILITY_CHECK(rho, u.norm_sq(), Lattice::cs_sq, idx);
        }
        err_mask |= local_err;
    }

    // Collision operator: f_in → f_out
    std::array<core::real_t, Q> f_out = relax_op.relax(f_in, rho, u, force, idx, extra);

    // Write to next parity
    for (int i = 0; i < Q; ++i) {
        pdfs.f(idx, i, next_parity) = f_out[i];
    }
}

// ============================================================================
// Fast-path overload for inner nodes — NeighborOffsets precomputed offsets
// ============================================================================

/**
 * @brief Fast-path gather_then_collapse for inner nodes.
 *
 * Uses precomputed NeighborOffsets to replace coordinate-based neighbor
 * lookup with a single integer addition: nei = idx + offset[i].
 * Eliminates index→coord→index round-trip and bounds-checking branch.
 *
 * Falls back to the safe-path overload if offsets are not provided
 * (e.g., for outer / boundary nodes in Phase B3).
 */
template <typename Lattice, typename RelaxOp>
inline void gather_then_collapse(
    domain::PdfView<Lattice>& pdfs,
    domain::MacroView& macro,
    core::Index idx,
    int parity,
    const domain::NeighborOffsets<Lattice>& offsets,
    const RelaxOp& relax_op,
    uint64_t& err_mask,
    const core::Vector<core::real_t, Lattice::D>& force = {},
    const ExtraDataView* extra = nullptr)
{
    constexpr int Q = Lattice::Q;
    constexpr int D = Lattice::D;
    const int next_parity = 1 - parity;

    // Phase 1: GATHER — direct offset addition (fast path)
    std::array<core::real_t, Q> f_in;
    for (int i = 0; i < Q; ++i) {
        core::Index nei = idx + offsets.gather_offset[i];
        f_in[i] = pdfs.f(nei, i, parity);
    }

    // Phase 2: COLLAPSE — with compile-time dispatch
    core::real_t rho;
    core::Vector<core::real_t, D> u;

    if constexpr (has_custom_macro_compute_v<RelaxOp, Lattice>) {
        core::real_t u_arr[D];
        relax_op.compute_and_write_macro(
            f_in.data(), idx, extra, rho, u_arr, macro, force);
        for (int d = 0; d < D; ++d) u[d] = u_arr[d];

        err_mask |= ASSERT_LBM_STABLE_MASK(rho, u.norm_sq(), Lattice::cs_sq);
        // Scalar φ can be negative — only check Mach number and NaN.
        // ZCS fluid density must be positive — full check including rho≤0.
        if constexpr (RelaxOp::force_variant == ForceVariant::Zcs) {
            OPENCAL_HOT_STABILITY_CHECK(rho, u.norm_sq(), Lattice::cs_sq, idx);
        } else {
            OPENCAL_HOT_STABILITY_CHECK_MACH(rho, u.norm_sq(), Lattice::cs_sq, idx);
        }
    } else {
        auto f_accessor = [&](int i) { return f_in[i]; };
        rho = compute_rho<Lattice>(f_accessor);
        u = compute_velocity<Lattice>(f_accessor, rho);
        macro.rho(idx) = rho;
        core::Vector<core::real_t, D> u_phy = u + force / (core::real_t(2) * rho);
        macro.template set_velocity<D>(idx, u_phy);

        uint64_t local_err = ASSERT_LBM_STABLE_MASK(rho, u.norm_sq(), Lattice::cs_sq);
        if (local_err) {
            OPENCAL_HOT_STABILITY_CHECK(rho, u.norm_sq(), Lattice::cs_sq, idx);
        }
        err_mask |= local_err;
    }

    std::array<core::real_t, Q> f_out = relax_op.relax(f_in, rho, u, force, idx, extra);

    for (int i = 0; i < Q; ++i) {
        pdfs.f(idx, i, next_parity) = f_out[i];
    }
}

} // namespace opencal::dynamics::relaxation
