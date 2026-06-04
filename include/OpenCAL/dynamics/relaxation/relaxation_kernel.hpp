#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/neighbor_index.hpp>
#include <OpenCAL/dynamics/macroscopic.hpp>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>

namespace opencal::lbm::dynamics::relaxation {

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
 *   Write macroscopic state to MacroField
 *   relax_op(f_in, rho, u) → f_out
 *   Write f_out to PdfField[next_parity]
 *
 * @tparam Lattice    Lattice descriptor (D2Q9, D3Q19, D3Q27).
 * @tparam RelaxOp    Callable with signature:
 *     std::array<real_t, Q> relax(
 *         const std::array<real_t, Q>& f_in,
 *         real_t rho,
 *         const Vector<real_t, D>& u) const;
 *
 * @param pdfs       PdfField (read from parity, write to 1-parity).
 * @param macro      MacroField (write ρ, u).
 * @param idx        Current node flat index.
 * @param parity     Current time-step parity for reading.
 * @param Nx,Ny,Nz   Grid dimensions.
 * @param relax_op   Collision operator's relax function.
 * @param[out] err_mask  Accumulated stability bitmask (OR-ed, not overwritten).
 */
template <typename Lattice, typename RelaxOp>
inline void gather_then_collapse(
    domain::PdfField<Lattice>& pdfs,
    domain::MacroField& macro,
    core::Index idx,
    int parity,
    core::Index Nx,
    core::Index Ny,
    core::Index Nz,
    const RelaxOp& relax_op,
    uint64_t& err_mask)
{
    constexpr int Q = Lattice::Q;
    constexpr int D = Lattice::D;
    const int next_parity = 1 - parity;

    // =========================================================================
    // Phase 1: GATHER — pull f_i from each neighbor at x - c_i
    // =========================================================================
    std::array<core::real_t, Q> f_in;

    for (int i = 0; i < Q; ++i) {
        // In Pull scheme we need f_i from position x - c_i.
        // The neighbor at x - c_i is the node we reach by moving
        // along direction opp[i] (since c_{opp[i]} = -c_i).
        // So we look up the neighbor in direction opp[i]:
        int gather_dir = Lattice::opp[i];
        auto opt_neighbor = domain::neighbor_index<Lattice>(
            idx, gather_dir, Nx, Ny, Nz);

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

    // Compute macroscopic state from gathered f_in
    auto f_accessor = [&](int i) { return f_in[i]; };
    core::real_t rho = compute_rho<Lattice>(f_accessor);
    core::Vector<core::real_t, D> u = compute_velocity<Lattice>(f_accessor, rho);

    // Stability guard: check in registers, zero extra memory traffic
#ifdef OPENCAL_ENABLE_HOT_SAFETY_GUARDS
    if (rho <= 0.0)        err_mask |= ERR_NEGATIVE_DENSITY;
    if (std::isnan(rho))  err_mask |= ERR_NAN_DENSITY;
    if (u.norm_sq() >= Lattice::cs_sq)  err_mask |= ERR_MACH_EXCEEDED;
#else
    (void)err_mask;
#endif

    // Write macroscopic state
    macro.rho(idx) = rho;
    macro.template set_velocity<D>(idx, u);

    // Collision operator: f_in → f_out
    std::array<core::real_t, Q> f_out = relax_op.relax(f_in, rho, u);

    // Write to next parity
    for (int i = 0; i < Q; ++i) {
        pdfs.f(idx, i, next_parity) = f_out[i];
    }
}

} // namespace opencal::lbm::dynamics::relaxation
