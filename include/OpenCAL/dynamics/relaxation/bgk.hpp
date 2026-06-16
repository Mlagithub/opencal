#pragma once

#include <OpenCAL/core/component_factory.hpp>
#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/neighbor_offsets.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/macroscopic.hpp>
#include <OpenCAL/dynamics/relaxation/relaxation_kernel.hpp>
#include <OpenCAL/dynamics/relaxation/bgk_relax_op.hpp>
#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_dynamics.hpp>
#endif
#include <array>
#include <cstdint>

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
class BgkDynamics : public core::IDynamics
#ifdef OPENCAL_ENABLE_CUDA
                  , public backend::IDeviceSyncable
#endif
{
public:
  /**
   * @param pdfs   Distribution function field (carries grid dims &
   * periodicity).
   * @param macro  Macroscopic field.
   * @param omega  Relaxation frequency (1 / tau).
   */
  BgkDynamics(domain::PdfView<Lattice> &pdfs, domain::MacroView &macro,
              core::real_t omega,
              core::Vector<core::real_t, Lattice::D> body_force = {})
      : pdfs_(pdfs), macro_(macro), omega_(omega), body_force_(body_force) {}

  // =========================================================================
  // Level 1: Core fused collide-and-stream
  // =========================================================================

  void collide_and_stream_batch(core::span<const core::Index> indices,
                                int current_parity) override {
    err_mask_ = 0;
    for (core::Index idx : indices)
      collide_one(idx, current_parity);
  }

  /// Per-node collision — uses fast path (NeighborOffsets) when available.
  void collide_one(core::Index idx, int current_parity) override {
    core::Vector<core::real_t, Lattice::D> F;
    if (force_field_) {
      auto F3 = force_field_->force(idx);
      for (int d = 0; d < Lattice::D; ++d)
        F[d] = F3[d];
    } else {
      for (int d = 0; d < Lattice::D; ++d)
        F[d] = body_force_[d];
    }
    if (offsets_) {
      gather_then_collapse<Lattice>(pdfs_, macro_, idx, current_parity,
                                    *offsets_, *this, err_mask_, F);
    } else {
      gather_then_collapse<Lattice>(pdfs_, macro_, idx, current_parity, *this,
                                    err_mask_, F);
    }
  }

  // =========================================================================
  // Collapse-phase contract: f_in, rho, u, force → f_out
  // =========================================================================

  /**
   * @brief BGK relaxation: f_out[i] = f_in[i] − ω·(f_in[i] − f_i^eq).
   *
   * Force is applied via Guo velocity shift: u_eq = u + τ·F/ρ,
   * then delegates to the shared BgkRelaxOp (Phase 1 unified path).
   */
  std::array<core::real_t, Lattice::Q>
  relax(const std::array<core::real_t, Lattice::Q> &f_in, core::real_t rho,
        const core::Vector<core::real_t, Lattice::D> &u,
        const core::Vector<core::real_t, Lattice::D> &force) const {
    // Guo force shift
    core::Vector<core::real_t, Lattice::D> u_eq = u;
    core::real_t tau = 1.0 / omega_;
    for (int d = 0; d < Lattice::D; ++d)
      u_eq[d] += tau * force[d] / rho;

    backend::DeviceBgkParams params{omega_};
    std::array<core::real_t, Lattice::Q> f_out;
    BgkRelaxOp<Lattice>{}(f_in.data(), rho, u_eq.data_ptr(), &params, f_out.data());
    return f_out;
  }

  // =========================================================================
  // Stability guard reporting
  // =========================================================================

  uint64_t last_error_mask() const override { return err_mask_; }

  /// Set the global body force vector (e.g., for Boussinesq buoyancy).
  void set_body_force(const core::Vector<core::real_t, 3> &F) override {
    for (int d = 0; d < Lattice::D; ++d)
      body_force_[d] = F[d];
    params_dirty_ = true;
  }

  // ── IDeviceSyncable ──
#ifdef OPENCAL_ENABLE_CUDA
  bool device_params_dirty() const override { return params_dirty_; }
  void clear_device_params_dirty() override { params_dirty_ = false; }

  /// Return POD struct for GPU upload.
  backend::DeviceBgkParams device_params() const {
      backend::DeviceBgkParams p{};
      p.omega = omega_;
      p.tau = core::real_t(1.0) / omega_;
      for (int d = 0; d < 3; ++d)
          p.body_force[d] = (d < Lattice::D) ? body_force_[d] : core::real_t(0);
      return p;
  }
#endif

  /// Set the per-node ForceView (used in preference to body_force_).
  void set_force_field(const domain::ForceView *ff) override {
    force_field_ = ff;
  }

  /// Set precomputed NeighborOffsets for inner-node fast path.
  void set_offsets(const domain::NeighborOffsets<Lattice> *off) {
    offsets_ = off;
  }

private:
  domain::PdfView<Lattice> &pdfs_;
  domain::MacroView &macro_;
  core::real_t omega_;
  core::Vector<core::real_t, Lattice::D> body_force_{};
  const domain::ForceView *force_field_ = nullptr;
  const domain::NeighborOffsets<Lattice> *offsets_ = nullptr;
  uint64_t err_mask_ = 0;
  mutable bool params_dirty_ = false;
};

// ── Self-registration ────────────────────────────────────────────────
// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER(core::IDynamics, BgkDynamics, core::lattice::D2Q5,
                 (domain::PdfView<core::lattice::D2Q5> &, domain::MacroView &,
                  core::real_t),
                 "BGK", bgk_d2q5);
OPENCAL_REGISTER(core::IDynamics, BgkDynamics, core::lattice::D2Q9,
                 (domain::PdfView<core::lattice::D2Q9> &, domain::MacroView &,
                  core::real_t),
                 "BGK", bgk_d2q9);
OPENCAL_REGISTER(core::IDynamics, BgkDynamics, core::lattice::D3Q7,
                 (domain::PdfView<core::lattice::D3Q7> &, domain::MacroView &,
                  core::real_t),
                 "BGK", bgk_d3q7);
OPENCAL_REGISTER(core::IDynamics, BgkDynamics, core::lattice::D3Q19,
                 (domain::PdfView<core::lattice::D3Q19> &, domain::MacroView &,
                  core::real_t),
                 "BGK", bgk_d3q19);
OPENCAL_REGISTER(core::IDynamics, BgkDynamics, core::lattice::D3Q27,
                 (domain::PdfView<core::lattice::D3Q27> &, domain::MacroView &,
                  core::real_t),
                 "BGK", bgk_d3q27);
// NOLINTEND(cert-err58-cpp)

} // namespace opencal::dynamics::relaxation
