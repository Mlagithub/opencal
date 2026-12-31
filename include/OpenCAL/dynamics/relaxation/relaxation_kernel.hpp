#pragma once

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/domain/neighbor_offsets.hpp>
#include <OpenCAL/dynamics/channel.hpp>
#include <OpenCAL/dynamics/collision_concepts.hpp>
#include <OpenCAL/dynamics/material_property.hpp>
#include <OpenCAL/dynamics/noneq_stress.hpp>
#include <OpenCAL/dynamics/relaxation/simd_register.hpp>
#include <OpenCAL/dynamics/rules/bgk_rule.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>

namespace opencal::dynamics::relaxation
{

    // ============================================================================
    // Error mask bit definitions for stability guard reporting.
    //
    // The bits are shared by every distribution that runs through the kernel.  A
    // scalar distribution (e.g. temperature) reuses them with a different meaning:
    // it never raises ERR_NEGATIVE_DENSITY because its scalar is allowed to be
    // negative; a non-finite scalar sets ERR_NAN_DENSITY; the Mach limit sets
    // ERR_MACH_EXCEEDED.
    // ============================================================================
    inline constexpr uint64_t ERR_NEGATIVE_DENSITY = core::kStabilityBitNegativeDensity;
    inline constexpr uint64_t ERR_NAN_DENSITY = core::kStabilityBitNotANumber;
    inline constexpr uint64_t ERR_MACH_EXCEEDED = core::kStabilityBitMachExceeded;

    /**
     * @brief Macro state produced after gathering one node's populations.
     *
     * A single scalar plus a D-vector covers every distribution driven by the
     * kernel: the fluid path stores (rho, u), the thermal path stores (T, u) where
     * u is read from the coupled fluid field.  Keeping the shape identical lets
     * the guard and collapse strategies stay independent of which scalar it is.
     */
    template <int D> struct MacroState
    {
        core::real_t value;
        core::Vector<core::real_t, D> u;
    };

    // ============================================================================
    // Fluid strategies: delegate to the collision operator that already owns the
    // macroscopic computation and the relaxation formula.
    // ============================================================================

    /// Compute (rho, u) with the collision operator and write the MacroView.
    template <typename Lattice, typename RelaxOp> struct FluidMacroWriter
    {
        const RelaxOp &relax_op;
        opencal::representation::pdf::MacroView &macro;

        inline MacroState<Lattice::D> operator()(
            const std::array<core::real_t, Lattice::Q> &f_in, core::Index idx,
            const ChannelStorage *extra, const core::Vector<core::real_t, Lattice::D> &force) const
        {
            MacroState<Lattice::D> state;
            core::real_t u_arr[Lattice::D];
            relax_op.compute_and_write_macro(f_in.data(), idx, extra, state.value, u_arr, macro,
                                             force);
            for (int d = 0; d < Lattice::D; ++d)
                state.u[d] = u_arr[d];
            return state;
        }
    };

    /// Density/Mach/NaN check for fluid distributions.  A chemical-potential
    /// scalar rides the same kernel, so it takes the Mach-only variant.
    template <typename Lattice, typename RelaxOp> struct FluidGuardPolicy
    {
        inline std::uint64_t operator()(core::real_t rho, core::real_t u_sq, core::Index idx) const
        {
            const std::uint64_t mask = RelaxOp::force_variant == ForceVariant::ChemicalPotential
                                           ? core::scalar_stability_mask(rho, u_sq, Lattice::cs_sq)
                                           : core::stability_mask(rho, u_sq, Lattice::cs_sq);
#ifdef OPENCAL_ENABLE_HOT_SAFETY_GUARDS
            if (mask != 0)
            {
                if constexpr (RelaxOp::force_variant == ForceVariant::ChemicalPotential)
                {
                    OPENCAL_HOT_STABILITY_CHECK_MACH(rho, u_sq, Lattice::cs_sq, idx);
                }
                else
                {
                    OPENCAL_HOT_STABILITY_CHECK(rho, u_sq, Lattice::cs_sq, idx);
                }
            }
#else
            (void)idx;
#endif
            return mask;
        }
    };

    /// Relax the fluid populations with the collision operator's own formula.
    /// When a material property table is attached, the node's material id selects
    /// the viscosity and the relaxation rate is evaluated for that node.
    template <typename Lattice, typename RelaxOp> struct FluidCollapse
    {
        const RelaxOp &relax_op;
        const MaterialPropertyTable *material_properties = nullptr;
        const std::int16_t *material_ids = nullptr;

        inline std::array<core::real_t, Lattice::Q> operator()(
            const std::array<core::real_t, Lattice::Q> &f_in, const MacroState<Lattice::D> &state,
            core::Index idx, const ChannelStorage *extra,
            const core::Vector<core::real_t, Lattice::D> &force) const
        {
            if (material_properties == nullptr || material_ids == nullptr)
                return relax_op.relax(f_in, state.value, state.u, force, idx, extra);

            const ResolvedMaterialProperty &property =
                material_properties->viscosity(material_ids[idx]);
            if (property.model == MaterialPropertyModel::None)
                return relax_op.relax(f_in, state.value, state.u, force, idx, extra);

            core::real_t viscosity = property.constant;
            if (property.model == MaterialPropertyModel::Carreau)
            {
                MaterialLocalState local;
                local.rho = state.value;
                for (int d = 0; d < Lattice::D; ++d)
                    local.velocity[d] = state.u[d];
                if (state.value > core::real_t(0))
                {
                    const core::Tensor2<Lattice::D, core::real_t> stress =
                        compute_noneq_stress<Lattice>(f_in.data(), state.value, state.u.data_ptr());
                    const core::real_t base_tau = core::real_t(1) / relax_op.base_omega();
                    const core::Tensor2<Lattice::D, core::real_t> strain =
                        strain_rate_from_stress<Lattice::D>(stress, state.value, Lattice::cs_sq,
                                                            base_tau);
                    for (int row = 0; row < Lattice::D; ++row)
                        for (int column = 0; column < Lattice::D; ++column)
                            local.velocity_gradient(row, column) = strain(row, column);
                }
                viscosity = evaluate_material_property(property, local);
            }

            const core::real_t omega = omega_from_viscosity(viscosity);
            return relax_op.relax_with_omega(f_in, state.value, state.u, force, idx, extra, omega);
        }
    };

    // ============================================================================
    // Shared collapse phase — macro writer → guard → relax → write next parity.
    // Kept separate from the gather so the safe and offset gather paths share one
    // implementation of the physics and of the guard bit contract.
    // ============================================================================
    template <typename Lattice, typename MacroWriter, typename GuardPolicy, typename Collapse>
    inline void collapse_after_gather(
        opencal::representation::pdf::PdfView<Lattice> &pdfs, core::Index idx, int next_parity,
        const std::array<core::real_t, Lattice::Q> &f_in, const MacroWriter &macro_writer,
        const GuardPolicy &guard_policy, const Collapse &collapse, std::uint64_t &err_mask,
        const core::Vector<core::real_t, Lattice::D> &force, const ChannelStorage *extra)
    {
        const MacroState<Lattice::D> state = macro_writer(f_in, idx, extra, force);

        err_mask |= guard_policy(state.value, state.u.norm_sq(), idx);

        const std::array<core::real_t, Lattice::Q> f_out = collapse(f_in, state, idx, extra, force);

        constexpr int Q = Lattice::Q;
        for (int i = 0; i < Q; ++i)
            pdfs.write(idx, i, next_parity) = f_out[i];
    }

    /**
     * @brief Collapse kernel with pluggable macro/guard/collapse strategies.
     *
     * STREAMING：单缓冲布局下，对向方向在奇偶切换时交换槽位，流式结果已经
     * 写入本节点的目标槽位；这里直接按 1-parity 读取本节点即可，不可用邻居的
     * 半程反弹同样在流式阶段保留了反向分布。
     *
     * COLLAPSE：宏量写出策略把 f_in 转为 MacroState，守卫策略将稳定性位或入
     * err_mask，坍缩策略产生 f_out 并写回同一槽位。
     *
     * A caller supplies the three strategies as self-contained value types; the
     * kernel owns no distribution-specific knowledge.  This is what lets the
     * thermal ADE solver share the streaming and parity contract with the fluid
     * solver while keeping its own scalar and guard semantics.
     *
     * @param pdfs         Population view (streamed values live at 1-parity).
     * @param idx          Current node flat index.
     * @param parity       Current time-step parity; data is read/written at 1-parity.
     * @param macro_writer Callable (f_in, idx, extra, force) -> MacroState<D>.
     * @param guard_policy Callable (scalar, |u|², idx) -> stability bitmask.
     * @param collapse     Callable (f_in, state, idx, extra, force) -> f_out.
     * @param[out] err_mask  Accumulated stability bitmask (OR-ed, not overwritten).
     * @param force        Per-node body force.
     * @param extra        Optional advection channel storage.
     */
    template <typename Lattice, typename MacroWriter, typename GuardPolicy, typename Collapse>
    inline void gather_then_collapse_custom(
        opencal::representation::pdf::PdfView<Lattice> &pdfs, core::Index idx, int parity,
        const MacroWriter &macro_writer, const GuardPolicy &guard_policy, const Collapse &collapse,
        std::uint64_t &err_mask, const core::Vector<core::real_t, Lattice::D> &force = {},
        const ChannelStorage *extra = nullptr, const domain::FlagField *flag_field = nullptr)
    {
        (void)flag_field;
        constexpr int Q = Lattice::Q;
        const int next_parity = 1 - parity;

        std::array<core::real_t, Q> f_in;
        for (int i = 0; i < Q; ++i)
            f_in[i] = pdfs.read(idx, i, next_parity);

        collapse_after_gather(pdfs, idx, next_parity, f_in, macro_writer, guard_policy, collapse,
                              err_mask, force, extra);
    }

    /**
     * @brief Fluid gather-then-collapse on the safe gather path.
     *
     * Thin wrapper that binds the collision operator to the macro/guard/collapse
     * strategies so the fluid path keeps its exact previous behaviour.
     */
    template <typename Lattice, typename RelaxOp>
    inline void gather_then_collapse(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                                     opencal::representation::pdf::MacroView &macro,
                                     core::Index idx, int parity, const RelaxOp &relax_op,
                                     uint64_t &err_mask,
                                     const core::Vector<core::real_t, Lattice::D> &force = {},
                                     const ChannelStorage *extra = nullptr,
                                     const domain::FlagField *flag_field = nullptr,
                                     const MaterialPropertyTable *material_properties = nullptr,
                                     const std::int16_t *material_ids = nullptr)
    {
        gather_then_collapse_custom<Lattice>(
            pdfs, idx, parity, FluidMacroWriter<Lattice, RelaxOp>{relax_op, macro},
            FluidGuardPolicy<Lattice, RelaxOp>{},
            FluidCollapse<Lattice, RelaxOp>{relax_op, material_properties, material_ids}, err_mask,
            force, extra, flag_field);
    }

    // ============================================================================
    // Fast-path overload for inner nodes — NeighborOffsets precomputed offsets
    // ============================================================================

    /**
     * @brief Fluid collapse using the same streamed-input contract.
     *
     * Kept as a separate overload for callers that still hold neighbour offsets;
     * with streamed values already written to each node's target slots the
     * offsets are no longer consulted, and both paths read identical inputs.
     */
    template <typename Lattice, typename RelaxOp>
    inline void gather_then_collapse(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                                     opencal::representation::pdf::MacroView &macro,
                                     core::Index idx, int parity,
                                     const domain::NeighborOffsets<Lattice> &offsets,
                                     const RelaxOp &relax_op, uint64_t &err_mask,
                                     const core::Vector<core::real_t, Lattice::D> &force = {},
                                     const ChannelStorage *extra = nullptr,
                                     const MaterialPropertyTable *material_properties = nullptr,
                                     const std::int16_t *material_ids = nullptr)
    {
        (void)offsets;
        constexpr int Q = Lattice::Q;
        const int next_parity = 1 - parity;

        std::array<core::real_t, Q> f_in;
        for (int i = 0; i < Q; ++i)
            f_in[i] = pdfs.read(idx, i, next_parity);

        collapse_after_gather(
            pdfs, idx, next_parity, f_in, FluidMacroWriter<Lattice, RelaxOp>{relax_op, macro},
            FluidGuardPolicy<Lattice, RelaxOp>{},
            FluidCollapse<Lattice, RelaxOp>{relax_op, material_properties, material_ids}, err_mask,
            force, extra);
    }

    /// Scalar BGK collapse over one contiguous x-run `[begin, begin + count)`.
    ///
    /// Matches `gather_then_collapse` operation order so SIMD tails and scalar
    /// builds stay bitwise identical.
    template <typename Lattice>
    inline void bgk_collapse_contiguous_scalar(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                                               opencal::representation::pdf::MacroView &macro,
                                               core::Index begin, core::Index count,
                                               int next_parity, core::real_t omega,
                                               std::uint64_t &err_mask)
    {
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;
        core::real_t *slots[Q];
        for (int q = 0; q < Q; ++q)
            slots[q] = pdfs.slot_data(q, next_parity) + begin;

        core::real_t *rho_ptr = macro.rho_data() + begin;
        core::real_t *ux_ptr = macro.ux_data() + begin;
        core::real_t *uy_ptr = D >= 2 ? macro.uy_data() + begin : nullptr;
        core::real_t *uz_ptr = D >= 3 ? macro.uz_data() + begin : nullptr;

        for (core::Index offset = 0; offset < count; ++offset)
        {
            core::real_t f_in[Q];
            core::real_t rho = core::real_t(0);
            core::real_t momentum[D] = {};
            for (int q = 0; q < Q; ++q)
            {
                const core::real_t value = slots[q][offset];
                f_in[q] = value;
                rho += value;
                for (int d = 0; d < D; ++d)
                    momentum[d] += value * static_cast<core::real_t>(Lattice::c_at(q, d));
            }
            const core::real_t inv_rho = core::real_t(1) / rho;
            core::real_t velocity[D];
            core::real_t velocity_squared = core::real_t(0);
            for (int d = 0; d < D; ++d)
            {
                velocity[d] = momentum[d] * inv_rho;
                velocity_squared += velocity[d] * velocity[d];
            }
            rho_ptr[offset] = rho;
            ux_ptr[offset] = velocity[0];
            if constexpr (D >= 2)
                uy_ptr[offset] = velocity[1];
            if constexpr (D >= 3)
                uz_ptr[offset] = velocity[2];

            err_mask |= core::stability_mask(rho, velocity_squared, Lattice::cs_sq);

            for (int q = 0; q < Q; ++q)
            {
                core::real_t cu = core::real_t(0);
                core::real_t u2 = core::real_t(0);
                for (int d = 0; d < D; ++d)
                {
                    const core::real_t component = velocity[d];
                    cu += static_cast<core::real_t>(Lattice::c_at(q, d)) * component;
                    u2 += component * component;
                }
                const core::real_t feq =
                    rules::equilibrium_from<Lattice, core::real_t>(q, rho, cu, u2);
                slots[q][offset] = f_in[q] - omega * (f_in[q] - feq);
            }
        }
    }

    /// Vectorized BGK collapse over one contiguous x-run `[begin, begin + count)`.
    ///
    /// Uses unit-stride AVX2 loads/stores without FMA contraction so every lane
    /// matches `gather_then_collapse` bit-for-bit on x86-64 AVX2 hosts.
    template <typename Lattice>
    inline void bgk_collapse_contiguous_run(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                                            opencal::representation::pdf::MacroView &macro,
                                            core::Index begin, core::Index count, int next_parity,
                                            core::real_t omega, std::uint64_t &err_mask)
    {
#if defined(__AVX2__)
        using real_t = core::real_t;
        using LaneT = Lane<real_t>;
        using RegT = SimdRegister<real_t>;
        constexpr int W = LaneT::width;
        constexpr int Q = Lattice::Q;
        constexpr int D = Lattice::D;

        core::Index offset = 0;
        if (count >= static_cast<core::Index>(W))
        {
            real_t *slots[Q];
            for (int q = 0; q < Q; ++q)
                slots[q] = pdfs.slot_data(q, next_parity) + begin;

            real_t *rho_ptr = macro.rho_data() + begin;
            real_t *ux_ptr = macro.ux_data() + begin;
            real_t *uy_ptr = D >= 2 ? macro.uy_data() + begin : nullptr;
            real_t *uz_ptr = D >= 3 ? macro.uz_data() + begin : nullptr;
            const LaneT one(real_t(1));
            const LaneT omega_v(omega);
            const typename RegT::type cs_sq_v = RegT::set1(Lattice::cs_sq);

            for (; offset + static_cast<core::Index>(W) <= count; offset += W)
            {
                LaneT f_in[Q];
                LaneT rho;
                LaneT momentum[D];

                for (int q = 0; q < Q; ++q)
                {
                    const LaneT value = LaneT::load(slots[q] + offset);
                    f_in[q] = value;
                    rho += value;
                    for (int d = 0; d < D; ++d)
                    {
                        const int c_qd = Lattice::c_at(q, d);
                        if (c_qd == 1)
                            momentum[d] += value;
                        else if (c_qd == -1)
                            momentum[d] -= value;
                        else if (c_qd != 0)
                            momentum[d] += value * static_cast<real_t>(c_qd);
                    }
                }

                const LaneT inv_rho = one / rho;
                LaneT velocity[D];
                LaneT velocity_squared;
                for (int d = 0; d < D; ++d)
                {
                    velocity[d] = momentum[d] * inv_rho;
                    velocity_squared += velocity[d] * velocity[d];
                }

                LaneT::store(rho_ptr + offset, rho);
                LaneT::store(ux_ptr + offset, velocity[0]);
                if constexpr (D >= 2)
                    LaneT::store(uy_ptr + offset, velocity[1]);
                if constexpr (D >= 3)
                    LaneT::store(uz_ptr + offset, velocity[2]);

                if (RegT::any_le_zero(rho.v))
                    err_mask |= core::kStabilityBitNegativeDensity;
                if (RegT::any_nan(rho.v))
                    err_mask |= core::kStabilityBitNotANumber;
                if (RegT::any_ge(velocity_squared.v, cs_sq_v))
                    err_mask |= core::kStabilityBitMachExceeded;

                for (int q = 0; q < Q; ++q)
                {
                    LaneT cu;
                    for (int d = 0; d < D; ++d)
                    {
                        const int c_qd = Lattice::c_at(q, d);
                        if (c_qd == 1)
                            cu += velocity[d];
                        else if (c_qd == -1)
                            cu -= velocity[d];
                        else if (c_qd != 0)
                            cu += velocity[d] * static_cast<real_t>(c_qd);
                    }
                    const LaneT feq =
                        rules::equilibrium_from<Lattice, LaneT>(q, rho, cu, velocity_squared);
                    const LaneT f_out = f_in[q] - omega_v * (f_in[q] - feq);
                    LaneT::store(slots[q] + offset, f_out);
                }
            }
        }
        if (offset < count)
        {
            bgk_collapse_contiguous_scalar<Lattice>(pdfs, macro, begin + offset, count - offset,
                                                    next_parity, omega, err_mask);
        }
#else
        bgk_collapse_contiguous_scalar<Lattice>(pdfs, macro, begin, count, next_parity, omega,
                                                err_mask);
#endif
    }

} // namespace opencal::dynamics::relaxation
