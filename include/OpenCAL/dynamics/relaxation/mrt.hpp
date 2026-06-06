#pragma once

#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/dynamics/moment_transform.hpp>
#include <OpenCAL/dynamics/relaxation/relaxation_kernel.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <array>
#include <span>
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
class MrtDynamics : public core::IDynamics {
public:
    /**
     * @param pdfs, macro  Fields.
     * @param tau          Relaxation time (for shear viscosity).
     * @param Nx,Ny,Nz     Grid dimensions.
     *
     * Other relaxation rates are set to standard values:
     *   s_e=1.19, s_ε=1.4, s_q = 8(2-s_ν)/(8-s_ν)
     */
    MrtDynamics(domain::PdfView<Lattice>& pdfs,
                domain::MacroView& macro,
                core::real_t tau,
                core::Index Nx, core::Index Ny, core::Index Nz = 1)
        : pdfs_(pdfs), macro_(macro),
          Nx_(Nx), Ny_(Ny), Nz_(Nz)
    {
        core::real_t s_nu = 1.0 / tau;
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
        std::span<const core::Index> indices, int current_parity) override
    {
        err_mask_ = 0;
        for (core::Index idx : indices) {
            gather_then_collapse<Lattice>(
                pdfs_, macro_, idx, current_parity,
                Nx_, Ny_, Nz_, *this, err_mask_);
        }
    }

    /// MRT relax in moment space.
    std::array<core::real_t, Lattice::Q> relax(
        const std::array<core::real_t, Lattice::Q>& f_in,
        core::real_t rho,
        const core::Vector<core::real_t, Lattice::D>& u, [[maybe_unused]] const core::Vector<core::real_t, Lattice::D>& force) const
    {
        using MT = MomentTransform<Lattice>;

        auto m    = MT::to_moments(f_in);
        auto m_eq = MT::equilibrium(rho, rho*u[0], rho*u[1]);

        for (int k = 0; k < Lattice::Q; ++k)
            m[k] -= s_[k] * (m[k] - m_eq[k]);

        return MT::to_populations(m);
    }

    uint64_t last_error_mask() const override { return err_mask_; }

    // 自注册
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IDynamics,
            domain::PdfView<Lattice>&, domain::MacroView&,
            core::real_t,
            core::Index, core::Index, core::Index
        >::instance().regist("MRT", [](auto& p, auto& m, auto omega, auto Nx, auto Ny, auto Nz) {
            return std::make_unique<MrtDynamics>(p, m, 1.0 / omega, Nx, Ny, Nz);
        });
    }();

private:
    static core::real_t s_q(core::real_t s_nu) {
        return 8.0 * (2.0 - s_nu) / (8.0 - s_nu);
    }

    domain::PdfView<Lattice>& pdfs_;
    domain::MacroView& macro_;
    core::Index Nx_, Ny_, Nz_;
    core::real_t s_[Lattice::Q];
    uint64_t err_mask_ = 0;
};

} // namespace opencal::dynamics::relaxation
