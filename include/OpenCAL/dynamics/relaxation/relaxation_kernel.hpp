#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/neighbor_offsets.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>
#include <OpenCAL/dynamics/channel.hpp>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>

namespace opencal::dynamics::relaxation {

// ============================================================================
// Error mask bit definitions for stability guard reporting.
//
// The bits are shared by every distribution that runs through the kernel.  A
// scalar distribution (e.g. temperature) reuses them with a different meaning:
// it never raises ERR_NEGATIVE_DENSITY because its scalar is allowed to be
// negative; a non-finite scalar sets ERR_NAN_DENSITY; the Mach limit sets
// ERR_MACH_EXCEEDED.
// ============================================================================
inline constexpr uint64_t ERR_NEGATIVE_DENSITY = 1ULL << 0;
inline constexpr uint64_t ERR_NAN_DENSITY       = 1ULL << 1;
inline constexpr uint64_t ERR_MACH_EXCEEDED     = 1ULL << 2;

/**
 * @brief Macro state produced after gathering one node's populations.
 *
 * A single scalar plus a D-vector covers every distribution driven by the
 * kernel: the fluid path stores (rho, u), the thermal path stores (T, u) where
 * u is read from the coupled fluid field.  Keeping the shape identical lets
 * the guard and collapse strategies stay independent of which scalar it is.
 */
template <int D>
struct MacroState {
    core::real_t value;
    core::Vector<core::real_t, D> u;
};

// ============================================================================
// Fluid strategies: delegate to the collision operator that already owns the
// macroscopic computation and the relaxation formula.
// ============================================================================

/// Compute (rho, u) with the collision operator and write the MacroView.
template <typename Lattice, typename RelaxOp>
struct FluidMacroWriter {
    const RelaxOp& relax_op;
    opencal::representation::pdf::MacroView& macro;

    inline MacroState<Lattice::D> operator()(
        const std::array<core::real_t, Lattice::Q>& f_in,
        core::Index idx,
        const ChannelStorage* extra,
        const core::Vector<core::real_t, Lattice::D>& force) const
    {
        MacroState<Lattice::D> state;
        core::real_t u_arr[Lattice::D];
        relax_op.compute_and_write_macro(
            f_in.data(), idx, extra, state.value, u_arr, macro, force);
        for (int d = 0; d < Lattice::D; ++d)
            state.u[d] = u_arr[d];
        return state;
    }
};

/// Density/Mach/NaN check for fluid distributions.  A chemical-potential
/// scalar rides the same kernel, so it takes the Mach-only variant.
template <typename Lattice, typename RelaxOp>
struct FluidGuardPolicy {
    inline std::uint64_t operator()(core::real_t rho, core::real_t u_sq,
                                    core::Index idx) const
    {
        const std::uint64_t mask =
            ASSERT_LBM_STABLE_MASK(rho, u_sq, Lattice::cs_sq);
        if constexpr (RelaxOp::force_variant == ForceVariant::ChemicalPotential) {
            OPENCAL_HOT_STABILITY_CHECK_MACH(rho, u_sq, Lattice::cs_sq, idx);
        } else {
            OPENCAL_HOT_STABILITY_CHECK(rho, u_sq, Lattice::cs_sq, idx);
        }
        return mask;
    }
};

/// Relax the fluid populations with the collision operator's own formula.
template <typename Lattice, typename RelaxOp>
struct FluidCollapse {
    const RelaxOp& relax_op;

    inline std::array<core::real_t, Lattice::Q> operator()(
        const std::array<core::real_t, Lattice::Q>& f_in,
        const MacroState<Lattice::D>& state,
        core::Index idx,
        const ChannelStorage* extra,
        const core::Vector<core::real_t, Lattice::D>& force) const
    {
        return relax_op.relax(f_in, state.value, state.u, force, idx, extra);
    }
};

// ============================================================================
// Shared collapse phase — macro writer → guard → relax → write next parity.
// Kept separate from the gather so the safe and offset gather paths share one
// implementation of the physics and of the guard bit contract.
// ============================================================================
template <typename Lattice, typename MacroWriter, typename GuardPolicy,
          typename Collapse>
inline void collapse_after_gather(
    opencal::representation::pdf::PdfView<Lattice>& pdfs,
    core::Index idx,
    int next_parity,
    const std::array<core::real_t, Lattice::Q>& f_in,
    const MacroWriter& macro_writer,
    const GuardPolicy& guard_policy,
    const Collapse& collapse,
    std::uint64_t& err_mask,
    const core::Vector<core::real_t, Lattice::D>& force,
    const ChannelStorage* extra)
{
    const MacroState<Lattice::D> state = macro_writer(f_in, idx, extra, force);

    err_mask |= guard_policy(state.value, state.u.norm_sq(), idx);

    const std::array<core::real_t, Lattice::Q> f_out =
        collapse(f_in, state, idx, extra, force);

    constexpr int Q = Lattice::Q;
    for (int i = 0; i < Q; ++i)
        pdfs.f(idx, i, next_parity) = f_out[i];
}

/**
 * @brief Gather-then-collapse kernel with pluggable macro/guard/collapse
 *        strategies, safe (bounds-checked) gather path.
 *
 * Phase 1 — GATHER: for each direction read the population from the neighbour
 * at x - c_i (pull).  Out-of-bounds neighbours fall back to half-way
 * bounce-back using the local opp[i] population.
 *
 * Phase 2 — COLLAPSE: the macro writer turns f_in into a MacroState, the guard
 * policy OR-s stability bits into err_mask, the collapse strategy produces
 * f_out, and f_out is written to the next parity.
 *
 * A caller supplies the three strategies as self-contained value types; the
 * kernel owns no distribution-specific knowledge.  This is what lets the
 * thermal ADE solver share the streaming and parity contract with the fluid
 * solver while keeping its own scalar and guard semantics.
 *
 * @param pdfs         Population view (read from parity, write to 1-parity).
 * @param idx          Current node flat index.
 * @param parity       Current time-step parity for reading.
 * @param macro_writer Callable (f_in, idx, extra, force) -> MacroState<D>.
 * @param guard_policy Callable (scalar, |u|², idx) -> stability bitmask.
 * @param collapse     Callable (f_in, state, idx, extra, force) -> f_out.
 * @param[out] err_mask  Accumulated stability bitmask (OR-ed, not overwritten).
 * @param force        Per-node body force.
 * @param extra        Optional advection channel storage.
 */
template <typename Lattice, typename MacroWriter, typename GuardPolicy,
          typename Collapse>
inline void gather_then_collapse_custom(
    opencal::representation::pdf::PdfView<Lattice>& pdfs,
    core::Index idx,
    int parity,
    const MacroWriter& macro_writer,
    const GuardPolicy& guard_policy,
    const Collapse& collapse,
    std::uint64_t& err_mask,
    const core::Vector<core::real_t, Lattice::D>& force = {},
    const ChannelStorage* extra = nullptr,
    const domain::FlagField* flag_field = nullptr)
{
    constexpr int Q = Lattice::Q;

    const core::Index Nx = pdfs.nx();
    const core::Index Ny = pdfs.ny();
    const core::Index Nz = pdfs.nz();
    const bool per_x = pdfs.per_x();
    const bool per_y = pdfs.per_y();
    const bool per_z = pdfs.per_z();

    std::array<core::real_t, Q> f_in;
    for (int i = 0; i < Q; ++i) {
        const int gather_dir = Lattice::opp[i];
        auto opt_neighbor = domain::BlockDomain::neighbor_static<Lattice>(
            idx, gather_dir, Nx, Ny, Nz, per_x, per_y, per_z);

        // 可用邻居 = 在数组内、且不是物理面包络。包络格点落在物理域之外，
        // 没有任何 rank 会发送它；把它当邻居读等于读一块无人更新的内存。
        // 越界与包络因此走同一条壁面闭合，单 rank 与多 rank 才能逐位同义。
        const bool usable =
            opt_neighbor &&
            !(flag_field &&
              flag_field->get_flag(*opt_neighbor) == NodeFlag::PHYSICAL_ENVELOPE);

        if (usable) {
            f_in[i] = pdfs.f(*opt_neighbor, i, parity);
        } else {
            // Half-way bounce-back fallback for domain boundaries.
            f_in[i] = pdfs.f(idx, Lattice::opp[i], parity);
        }
    }

    collapse_after_gather(pdfs, idx, 1 - parity, f_in, macro_writer,
                          guard_policy, collapse, err_mask, force, extra);
}

/**
 * @brief Fluid gather-then-collapse on the safe gather path.
 *
 * Thin wrapper that binds the collision operator to the macro/guard/collapse
 * strategies so the fluid path keeps its exact previous behaviour.
 */
template <typename Lattice, typename RelaxOp>
inline void gather_then_collapse(
    opencal::representation::pdf::PdfView<Lattice>& pdfs,
    opencal::representation::pdf::MacroView& macro,
    core::Index idx,
    int parity,
    const RelaxOp& relax_op,
    uint64_t& err_mask,
    const core::Vector<core::real_t, Lattice::D>& force = {},
    const ChannelStorage* extra = nullptr,
    const domain::FlagField* flag_field = nullptr)
{
    gather_then_collapse_custom<Lattice>(
        pdfs, idx, parity,
        FluidMacroWriter<Lattice, RelaxOp>{relax_op, macro},
        FluidGuardPolicy<Lattice, RelaxOp>{},
        FluidCollapse<Lattice, RelaxOp>{relax_op},
        err_mask, force, extra, flag_field);
}

// ============================================================================
// Fast-path overload for inner nodes — NeighborOffsets precomputed offsets
// ============================================================================

/**
 * @brief Fluid gather-then-collapse using precomputed neighbour offsets.
 *
 * Replaces the coordinate-based neighbour lookup with a single integer
 * addition (nei = idx + offset[i]), removing the index→coord→index round-trip
 * and the bounds-check branch.  The collapse phase is shared with the safe
 * path so physics and guard bits stay identical.
 */
template <typename Lattice, typename RelaxOp>
inline void gather_then_collapse(
    opencal::representation::pdf::PdfView<Lattice>& pdfs,
    opencal::representation::pdf::MacroView& macro,
    core::Index idx,
    int parity,
    const domain::NeighborOffsets<Lattice>& offsets,
    const RelaxOp& relax_op,
    uint64_t& err_mask,
    const core::Vector<core::real_t, Lattice::D>& force = {},
    const ChannelStorage* extra = nullptr)
{
    constexpr int Q = Lattice::Q;

    std::array<core::real_t, Q> f_in;
    for (int i = 0; i < Q; ++i) {
        const core::Index nei = idx + offsets.gather_offset[i];
        f_in[i] = pdfs.f(nei, i, parity);
    }

    collapse_after_gather(pdfs, idx, 1 - parity, f_in,
                          FluidMacroWriter<Lattice, RelaxOp>{relax_op, macro},
                          FluidGuardPolicy<Lattice, RelaxOp>{},
                          FluidCollapse<Lattice, RelaxOp>{relax_op},
                          err_mask, force, extra);
}

} // namespace opencal::dynamics::relaxation
