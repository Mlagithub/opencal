#pragma once

#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/dynamics/macroscopic.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/relaxation/relaxation_kernel.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#include <array>
#include <span>
#include <cstdint>

namespace opencal::lbm::dynamics::relaxation {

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

        for (core::Index idx : indices) {
            // Fetch per-node force from ForceField (if active)
            if (force_field_ && force_field_->active()) {
                auto F3 = force_field_->force(idx);
                for (int d = 0; d < Lattice::D; ++d)
                    current_force_[d] = F3[d];
            } else {
                for (int d = 0; d < Lattice::D; ++d)
                    current_force_[d] = body_force_[d];
            }

            gather_then_collapse<Lattice>(
                pdfs_, macro_, idx, current_parity,
                Nx_, Ny_, Nz_, *this, err_mask_,
                per_x_, per_y_, per_z_);
        }
    }

    // =========================================================================
    // Collapse-phase contract: f_in, rho, u → f_out
    // =========================================================================

    /**
     * @brief BGK relaxation: f_out[i] = f_in[i] - ω * (f_in[i] - f_i^eq).
     *
     * The signature matches the RelaxOp contract expected by
     * gather_then_collapse<>.
     */
    std::array<core::real_t, Lattice::Q> relax(
        const std::array<core::real_t, Lattice::Q>& f_in,
        core::real_t rho,
        const core::Vector<core::real_t, Lattice::D>& u) const
    {
        // Velocity shift for body force: u_eq = u + τ * F / ρ
        // Uses per-node force (from ForceField) or global body_force_
        core::Vector<core::real_t, Lattice::D> u_eq = u;
        core::real_t tau = 1.0 / omega_;
        for (int d = 0; d < Lattice::D; ++d)
            u_eq[d] += tau * current_force_[d] / rho;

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

private:
    domain::PdfField<Lattice>& pdfs_;
    domain::MacroField& macro_;
    core::real_t omega_;
    core::Index Nx_, Ny_, Nz_;
    bool per_x_ = false, per_y_ = false, per_z_ = false;
    core::Vector<core::real_t, Lattice::D> body_force_{};
    const domain::ForceField* force_field_ = nullptr;
    mutable core::Vector<core::real_t, Lattice::D> current_force_{};
    uint64_t err_mask_ = 0;
};

} // namespace opencal::lbm::dynamics::relaxation
