#pragma once

#include <OpenCAL/core/interfaces/IDynamics.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/relaxation/relaxation_kernel.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <array>
#include <span>
#include <OpenCAL/core/component_factory.hpp>

namespace opencal::dynamics::relaxation {

/**
 * @brief Two Relaxation Time (TRT) collision operator.
 *
 * Splits populations into symmetric (f⁺) and anti-symmetric (f⁻)
 * parts, relaxing each with its own rate:
 *
 *   f⁺[i] = (f[i] + f[opp[i]]) / 2   → relaxed with ω⁺
 *   f⁻[i] = (f[i] - f[opp[i]]) / 2   → relaxed with ω⁻
 *
 *   f_out[i] = f[i] - ω⁺(f⁺[i] - f^{eq,+}[i]) - ω⁻(f⁻[i] - f^{eq,-}[i])
 *
 * The shear viscosity is determined by Λ = (1/ω⁺ - 1/2)(1/ω⁻ - 1/2):
 *   ν = cs²(1/ω⁺ - 1/2)
 *   Λ = (1/ω⁺ - 1/2)(1/ω⁻ - 1/2)
 *
 * The "magic" parameter Λ = 3/16 eliminates the wall slip error
 * (Ginzburg & d'Humières 2003).
 *
 * @tparam Lattice  Lattice descriptor.
 */
template <typename Lattice>
class TrtDynamics : public core::IDynamics {
public:
    /**
     * @param pdfs, macro  Fields.
     * @param tau          Relaxation time (for shear viscosity, ω⁺ = 1/τ).
     * @param lambda       Magic parameter Λ. Default 3/16 for no-slip.
     * @param Nx,Ny,Nz     Grid dimensions.
     */
    TrtDynamics(domain::PdfView<Lattice>& pdfs,
                domain::MacroView& macro,
                core::real_t tau,
                core::Index Nx, core::Index Ny, core::Index Nz = 1,
                core::real_t lambda = 3.0 / 16.0)
        : pdfs_(pdfs), macro_(macro),
          Nx_(Nx), Ny_(Ny), Nz_(Nz)
    {
        omega_plus_  = 1.0 / tau;
        // ω⁻ from Λ: Λ = (1/ω⁺ - 1/2)(1/ω⁻ - 1/2)
        core::real_t tau_plus = tau;
        core::real_t tau_minus = 0.5 + lambda / (tau_plus - 0.5);
        omega_minus_ = 1.0 / tau_minus;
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

    std::array<core::real_t, Lattice::Q> relax(
        const std::array<core::real_t, Lattice::Q>& f_in,
        core::real_t rho,
        const core::Vector<core::real_t, Lattice::D>& u, [[maybe_unused]] const core::Vector<core::real_t, Lattice::D>& force) const
    {
        constexpr int Q = Lattice::Q;
        std::array<core::real_t, Q> f_out;

        for (int i = 0; i < Q; ++i) {
            int o = Lattice::opp[i];

            core::real_t f_plus  = 0.5 * (f_in[i] + f_in[o]);
            core::real_t f_minus = 0.5 * (f_in[i] - f_in[o]);

            core::real_t feq_i = compute_feq<Lattice>(i, rho, u);
            core::real_t feq_o = compute_feq<Lattice>(o, rho, u);
            core::real_t feq_plus  = 0.5 * (feq_i + feq_o);
            core::real_t feq_minus = 0.5 * (feq_i - feq_o);

            f_out[i] = f_in[i]
                     - omega_plus_  * (f_plus  - feq_plus)
                     - omega_minus_ * (f_minus - feq_minus);
        }

        return f_out;
    }

    uint64_t last_error_mask() const override { return err_mask_; }

    // 自注册
    inline static const bool _registered = [] {
        return core::ComponentFactory<core::IDynamics,
            domain::PdfView<Lattice>&, domain::MacroView&,
            core::real_t,
            core::Index, core::Index, core::Index
        >::instance().regist("TRT", [](auto& p, auto& m, auto omega, auto Nx, auto Ny, auto Nz) {
            return std::make_unique<TrtDynamics>(p, m, 1.0 / omega, Nx, Ny, Nz);
        });
    }();

private:
    domain::PdfView<Lattice>& pdfs_;
    domain::MacroView& macro_;
    core::Index Nx_, Ny_, Nz_;
    core::real_t omega_plus_, omega_minus_;
    uint64_t err_mask_ = 0;
};

} // namespace opencal::dynamics::relaxation
