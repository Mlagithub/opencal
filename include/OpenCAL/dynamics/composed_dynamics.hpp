#pragma once
// ============================================================================
//  composed_dynamics.hpp — ComposedDynamics (IDynamics 包装器)
// ============================================================================
//  将组合子类型 (BgkCollision, AddForce<...>, AddSGS<...>, ...) 包装为
//  IDynamics 接口, 供 Simulation / Scheduler 使用。
//
//  模板参数:
//    Lattice                格点类型 (D2Q9, D3Q19, ...)
//    ComposedCollision       组合后的碰撞类型 (满足 CollisionOp 概念)
//    MultiphaseInteraction   多相流相互作用策略 (默认 NoMultiphase)
// ============================================================================

#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/dynamics/relaxation/relaxation_kernel.hpp>
#include <OpenCAL/dynamics/multiphase/no_multiphase.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/neighbor_index.hpp>

#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_dynamics.hpp>
#endif

#include <array>
#include <cstdint>
#include <type_traits>

namespace opencal::dynamics {

template <typename Lattice, typename ComposedCollision,
          typename MultiphaseInteraction = NoMultiphase>
class ComposedDynamics : public core::IDynamics
#ifdef OPENCAL_ENABLE_CUDA
                       , public backend::IDeviceSyncable
#endif
{
public:
    using CollisionType = ComposedCollision;
    using ParamType = typename ComposedCollision::param_type;

    ComposedDynamics() = delete;
    ComposedDynamics(domain::PdfView<Lattice>& pdfs,
                     domain::MacroView& macro,
                     core::real_t omega,
                     MultiphaseInteraction interaction = {})
        : pdfs_(pdfs), macro_(macro), omega_(omega),
          collision_(omega),
          multiphase_(interaction)
    {}

    // ---- Collapse-phase contract: 桥接 gather_then_collapse 的 relax() 调用 ----
    std::array<core::real_t, Lattice::Q>
    relax(const std::array<core::real_t, Lattice::Q>& f_in, core::real_t rho,
          const core::Vector<core::real_t, Lattice::D>& u,
          const core::Vector<core::real_t, Lattice::D>& force) const
    {
        std::array<core::real_t, Lattice::Q> f_out{};

        ParamType params = CollisionType::make_device_params(omega_, body_force_);

        core::real_t u_eff[Lattice::D];
        for (int d = 0; d < Lattice::D; ++d) u_eff[d] = u[d];

        // Force is handled internally by AddForce combinator via the
        // unified 6-parameter operator() signature. No external macro shift.
        collision_(f_in.data(), rho, u_eff, force.data_ptr(),
                   &params, f_out.data());
        return f_out;
    }

    // ---- IDynamics: Level 1 ----
    void collide_and_stream_batch(
        core::span<const core::Index> indices, int current_parity) override
    {
        err_mask_ = 0;

        if (offsets_) {
            for (core::Index idx : indices) {
                core::Vector<core::real_t, Lattice::D> force{};
                if (force_field_) {
                    auto fv = force_field_->force(idx);
                    for (int d = 0; d < Lattice::D; ++d) force[d] = fv[d];
                } else {
                    for (int d = 0; d < Lattice::D; ++d) force[d] = body_force_[d];
                }
                relaxation::gather_then_collapse<Lattice>(
                    pdfs_, macro_, idx, current_parity, *offsets_,
                    *this, err_mask_, force);
            }
        } else {
            for (core::Index idx : indices) {
                core::Vector<core::real_t, Lattice::D> force{};
                if (force_field_) {
                    auto fv = force_field_->force(idx);
                    for (int d = 0; d < Lattice::D; ++d) force[d] = fv[d];
                } else {
                    for (int d = 0; d < Lattice::D; ++d) force[d] = body_force_[d];
                }
                relaxation::gather_then_collapse<Lattice>(
                    pdfs_, macro_, idx, current_parity,
                    *this, err_mask_, force);
            }
        }
    }

    uint64_t last_error_mask() const override { return err_mask_; }

    void set_body_force(const core::Vector<core::real_t, 3>& F) override {
        for (int d = 0; d < Lattice::D; ++d) body_force_[d] = F[d];
    }
    void set_force_field(const domain::ForceView* fv) override {
        force_field_ = fv;
    }
    void set_offsets(const domain::NeighborOffsets<Lattice>* off) {
        offsets_ = off;
    }

    // ---- Pre-collision hook (多相流) ----
    bool needs_pre_collision_hook() const override {
        return !std::is_same_v<MultiphaseInteraction, NoMultiphase>;
    }
    void pre_collision_hook(core::span<const core::Index> indices,
                            int /*parity*/) override
    {
        if constexpr (!std::is_same_v<MultiphaseInteraction, NoMultiphase>) {
            for (core::Index idx : indices) {
                multiphase_.compute_node_force(pdfs_, *force_field_, idx);
            }
        }
    }

#ifdef OPENCAL_ENABLE_CUDA
    ParamType device_params() const {
        return CollisionType::make_device_params(omega_, body_force_);
    }
    bool device_params_dirty() const override { return params_dirty_; }
    void clear_device_params_dirty() override { params_dirty_ = false; }
#endif

private:
    domain::PdfView<Lattice>& pdfs_;
    domain::MacroView& macro_;
    core::real_t omega_;
    ComposedCollision collision_;
    MultiphaseInteraction multiphase_;
    core::Vector<core::real_t, 3> body_force_{};
    const domain::ForceView* force_field_ = nullptr;
    const domain::NeighborOffsets<Lattice>* offsets_ = nullptr;
    uint64_t err_mask_ = 0;
    mutable bool params_dirty_ = false;
};

} // namespace opencal::dynamics
