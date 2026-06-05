#pragma once

#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/dynamics/macroscopic.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/relaxation/relaxation_kernel.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/neighbor_offsets.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#include <array>
#include <span>
#include <cstdint>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::dynamics::relaxation {

/**
 * @brief Bhatnagar-Gross-Krook (BGK) Single Relaxation Time collision operator.
 *
 * Implements the Pull (gather) streaming pattern with conflict-free
 * parallel execution.  The Gather phase is provided by the shared
 * gather_then_collapse<> kernel; only the relax() method is BGK-specific.
 *
 * The class stores grid dimensions for the safe-path neighbor lookup.
 * The inner-node fast path (NeighborOffsets) is enabled by the Scheduler
 * via inner/outer node list separation.
 *
 * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, D3Q27).
 */
template <typename Lattice>
class BgkDynamics : public core::IDynamics {
public:
    /**
     * @param pdfs   Distribution function field.
     * @param macro  Macroscopic field.
     * @param omega  Relaxation frequency (1 / tau).
     * @param Nx,Ny,Nz  Grid dimensions (for neighbor_index lookup).
     */
    BgkDynamics(domain::PdfField<Lattice>& pdfs,
                domain::MacroField& macro,
                core::real_t omega,
                core::Index Nx, core::Index Ny, core::Index Nz = 1,
                bool per_x = false, bool per_y = false, bool per_z = false,
                core::Vector<core::real_t, Lattice::D> body_force = {})
        : pdfs_(pdfs), macro_(macro), omega_(omega),
          Nx_(Nx), Ny_(Ny), Nz_(Nz),
          per_x_(per_x), per_y_(per_y), per_z_(per_z),
          body_force_(body_force)
    {}

    // =========================================================================
    // Level 1: Core fused collide-and-stream
    // =========================================================================

    void collide_and_stream_batch(
        std::span<const core::Index> indices, int current_parity) override
    {
        err_mask_ = 0;
        for (core::Index idx : indices) collide_one(idx, current_parity);
    }

    /// Per-node collision — uses fast path (NeighborOffsets) when available.
    void collide_one(core::Index idx, int current_parity) override {
        core::Vector<core::real_t, Lattice::D> F;
        if (force_field_ && force_field_->active()) {
            auto F3 = force_field_->force(idx);
            for (int d = 0; d < Lattice::D; ++d) F[d] = F3[d];
        } else {
            for (int d = 0; d < Lattice::D; ++d) F[d] = body_force_[d];
        }
        if (offsets_) {
            gather_then_collapse<Lattice>(
                pdfs_, macro_, idx, current_parity, *offsets_, *this, err_mask_, F);
        } else {
            gather_then_collapse<Lattice>(
                pdfs_, macro_, idx, current_parity,
                Nx_, Ny_, Nz_, *this, err_mask_, F,
                per_x_, per_y_, per_z_);
        }
    }

    // =========================================================================
    // Collapse-phase contract: f_in, rho, u, force → f_out
    // =========================================================================

    /**
     * @brief BGK relaxation: f_out[i] = f_in[i] − ω·(f_in[i] − f_i^eq).
     *
     * Force is applied via Guo velocity shift: u_eq = u + τ·F/ρ.
     */
    std::array<core::real_t, Lattice::Q> relax(
        const std::array<core::real_t, Lattice::Q>& f_in,
        core::real_t rho,
        const core::Vector<core::real_t, Lattice::D>& u,
        const core::Vector<core::real_t, Lattice::D>& force) const
    {
        core::Vector<core::real_t, Lattice::D> u_eq = u;
        core::real_t tau = 1.0 / omega_;
        for (int d = 0; d < Lattice::D; ++d)
            u_eq[d] += tau * force[d] / rho;

        std::array<core::real_t, Lattice::Q> f_out;
        for (int i = 0; i < Lattice::Q; ++i) {
            core::real_t feq = compute_feq<Lattice>(i, rho, u_eq);
            f_out[i] = f_in[i] - omega_ * (f_in[i] - feq);
        }
        return f_out;
    }

    // =========================================================================
    // Stability guard reporting
    // =========================================================================

    uint64_t last_error_mask() const override { return err_mask_; }

    /// Set the global body force vector (e.g., for Boussinesq buoyancy).
    void set_body_force(const core::Vector<core::real_t, Lattice::D>& F) {
        body_force_ = F;
    }

    /// Set the per-node ForceField (used in preference to body_force_).
    void set_force_field(const domain::ForceField* ff) {
        force_field_ = ff;
    }

    /// Set precomputed NeighborOffsets for inner-node fast path.
    void set_offsets(const domain::NeighborOffsets<Lattice>* off) {
        offsets_ = off;
    }

    // 自注册
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IDynamics,
            domain::PdfField<Lattice>&, domain::MacroField&,
            core::real_t,
            core::Index, core::Index, core::Index
        >::instance().regist("BGK", [](auto& p, auto& m, auto omega, auto Nx, auto Ny, auto Nz) {
            return std::make_unique<BgkDynamics>(p, m, omega, Nx, Ny, Nz);
        });
    }();

private:
    domain::PdfField<Lattice>& pdfs_;
    domain::MacroField& macro_;
    core::real_t omega_;
    core::Index Nx_, Ny_, Nz_;
    bool per_x_ = false, per_y_ = false, per_z_ = false;
    core::Vector<core::real_t, Lattice::D> body_force_{};
    const domain::ForceField* force_field_ = nullptr;
    const domain::NeighborOffsets<Lattice>* offsets_ = nullptr;
    uint64_t err_mask_ = 0;
};

} // namespace opencal::dynamics::relaxation
