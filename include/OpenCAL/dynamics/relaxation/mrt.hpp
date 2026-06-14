#pragma once

#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/dynamics/moment_transform.hpp>
#include <OpenCAL/dynamics/relaxation/relaxation_kernel.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/core/math/vector.hpp>
#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_dynamics.hpp>
#endif
#include <array>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::dynamics::relaxation {

/**
 * @brief Multiple Relaxation Time (MRT) collision operator for D2Q9.
 *
 * Collision is performed in moment space using the D'Humières
 * orthogonal basis. Each moment relaxes toward equilibrium with
 * its own rate s[k]:
 *
 *   m[k]* = m[k] - s[k] * (m[k] - m_eq[k])
 *
 * Conserved moments (ρ, jx, jy) use s=0.
 * The shear viscosity is: ν = cs²(1/s_ν - 1/2)
 *
 * @tparam Lattice  Lattice descriptor (D2Q9).
 */
template <typename Lattice>
class MrtDynamics : public core::IDynamics
#ifdef OPENCAL_ENABLE_CUDA
                  , public backend::IDeviceSyncable
#endif
{
public:
    /**
     * @param pdfs, macro  Fields.
     * @param tau          Relaxation time (for shear viscosity).
     *
     * Other relaxation rates are set to standard values:
     *   s_e=1.19, s_ε=1.4, s_q = 8(2-s_ν)/(8-s_ν)
     */
    MrtDynamics(domain::PdfView<Lattice>& pdfs,
                domain::MacroView& macro,
                core::real_t omega)
        : pdfs_(pdfs), macro_(macro)
    {
        core::real_t s_nu = omega;
        s_[0] = 0.0;         // ρ — conserved
        s_[1] = 1.19;        // e — bulk viscosity
        s_[2] = 1.4;         // ε
        s_[3] = 0.0;         // jx — conserved
        s_[4] = s_q(s_nu);   // qx — energy flux
        s_[5] = 0.0;         // jy — conserved
        s_[6] = s_[4];       // qy
        s_[7] = s_nu;        // pxx — shear viscosity
        s_[8] = s_nu;        // pxy — shear viscosity
    }

    void collide_and_stream_batch(
        core::span<const core::Index> indices, int current_parity) override
    {
        err_mask_ = 0;
        for (core::Index idx : indices) {
            gather_then_collapse<Lattice>(
                pdfs_, macro_, idx, current_parity,
                *this, err_mask_);
        }
    }

    /// MRT relax in moment space.
    std::array<core::real_t, Lattice::Q> relax(
        const std::array<core::real_t, Lattice::Q>& f_in,
        core::real_t rho,
        const core::Vector<core::real_t, Lattice::D>& u, [[maybe_unused]] const core::Vector<core::real_t, Lattice::D>& force) const
    {
        using MT = MomentTransform<Lattice>;

        auto m = MT::to_moments(f_in);
        decltype(m) m_eq;
        if constexpr (Lattice::D == 2) {
            m_eq = MT::equilibrium(rho, rho*u[0], rho*u[1]);
        } else {
            m_eq = MT::equilibrium(rho, rho*u[0], rho*u[1], rho*u[2]);
        }

        for (int k = 0; k < Lattice::Q; ++k)
            m[k] -= s_[k] * (m[k] - m_eq[k]);

        return MT::to_populations(m);
    }

    uint64_t last_error_mask() const override { return err_mask_; }

    // ── IDeviceSyncable ──
#ifdef OPENCAL_ENABLE_CUDA
    bool device_params_dirty() const override { return params_dirty_; }
    void clear_device_params_dirty() override { params_dirty_ = false; }

    backend::DeviceMrtParams device_params() const {
        backend::DeviceMrtParams p{};
        for (int k = 0; k < Lattice::Q; ++k) p.s[k] = s_[k];
        return p;
    }
#endif

    void set_body_force(const core::Vector<core::real_t, 3>& /*F*/) override {
        params_dirty_ = true;
    }

private:
    static core::real_t s_q(core::real_t s_nu) {
        return 8.0 * (2.0 - s_nu) / (8.0 - s_nu);
    }

    domain::PdfView<Lattice>& pdfs_;
    domain::MacroView& macro_;
    core::real_t s_[Lattice::Q];
    uint64_t err_mask_ = 0;
    mutable bool params_dirty_ = false;
};

// ── Self-registration ────────────────────────────────────────────────
// NOLINTBEGIN(cert-err58-cpp)
OPENCAL_REGISTER(core::IDynamics, MrtDynamics, core::lattice::D2Q9,
                 (domain::PdfView<core::lattice::D2Q9>&, domain::MacroView&, core::real_t),
                 "MRT", mrt_d2q9);
// NOLINTEND(cert-err58-cpp)

} // namespace opencal::dynamics::relaxation
