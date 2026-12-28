#pragma once
// ============================================================================
//  moment_math.hpp — host/device shared math primitives for the Moment state
// ============================================================================
//
//  Every expression here operates only on scalars, small fixed-size arrays and
//  core types, so the same definition compiles for the host kernel and the
//  CUDA kernels.  Keeping one copy is what guarantees both paths evaluate the
//  reconstruction in the same order and round to the same bits; the arithmetic
//  order below therefore must not be rearranged.

#include <OpenCAL/core/lattice/lattice_macros.hpp>
#include <OpenCAL/core/math/tensor.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/noneq_stress.hpp>
#include <OpenCAL/dynamics/rules/bgk_rule.hpp>
#include <OpenCAL/representation/moment/storage.hpp>

namespace opencal::dynamics::moment_math
{

    /// Node-local inputs of the reconstruction.  `S` is real_t for a single node
    /// and a lane type for a batched host kernel, so one definition serves both.
    template <int D, class S> struct MomentTerms
    {
        static constexpr int dim = D;
        static constexpr int n_pi = D * (D + 1) / 2;
        static constexpr int n_t3 = (D == 2) ? 2 : 7;
        using value_type = S;

        S rho{};
        S u2{};
        S u[D]{};
        S pi[n_pi]{};
        S t3[n_t3]{};
        bool third_order{false};
    };

    /// Third-order tensor from the total second moment S = u u + Pi / rho.
    /// One reciprocal is reused for every component; the host and device kernels
    /// share this exact evaluation order.
    template <int D, class S>
    OPENCAL_HD_FORCEINLINE void compute_third_order(S rho, const S *u, const S *pi, S *t3)
    {
        using layout = opencal::representation::moment::MomentLayout<D>;
        const S inv_rho = core::real_t(1) / rho;
        const auto S2 = [&](int a, int b) -> S
        { return u[a] * u[b] + pi[layout::pi_index(a, b)] * inv_rho; };
        const S S00 = S2(0, 0);
        const S S01 = S2(0, 1);
        const S S11 = S2(1, 1);

        t3[0] = S00 * u[1] + core::real_t(2) * S01 * u[0] - core::real_t(2) * u[0] * u[0] * u[1];
        t3[1] = S11 * u[0] + core::real_t(2) * S01 * u[1] - core::real_t(2) * u[0] * u[1] * u[1];
        if constexpr (D >= 3)
        {
            const S S02 = S2(0, 2);
            const S S12 = S2(1, 2);
            const S S22 = S2(2, 2);

            t3[2] =
                S00 * u[2] + core::real_t(2) * S02 * u[0] - core::real_t(2) * u[0] * u[0] * u[2];
            t3[3] =
                S22 * u[0] + core::real_t(2) * S02 * u[2] - core::real_t(2) * u[0] * u[2] * u[2];
            t3[4] =
                S22 * u[1] + core::real_t(2) * S12 * u[2] - core::real_t(2) * u[1] * u[2] * u[2];
            t3[5] =
                S11 * u[2] + core::real_t(2) * S12 * u[1] - core::real_t(2) * u[1] * u[1] * u[2];
            t3[6] = S02 * u[1] + S12 * u[0] + S01 * u[2] - core::real_t(2) * u[0] * u[1] * u[2];
        }
    }

    /// Second-order Hermite projection of the relaxed Pi onto c c - cs^2 I.  Only
    /// the stored upper triangle is read, so an off-diagonal pair is counted twice.
    template <class Lattice, class S>
    OPENCAL_HD_FORCEINLINE S pi_projection(const S *pi, core::real_t c0, core::real_t c1,
                                           core::real_t c2)
    {
        constexpr int D = Lattice::D;
        using layout = opencal::representation::moment::MomentLayout<D>;
        constexpr core::real_t cs2 = Lattice::cs_sq;
        S ne = pi[layout::pi_index(0, 0)] * (c0 * c0 - cs2);
        if constexpr (D >= 2)
        {
            ne += core::real_t(2) * pi[layout::pi_index(0, 1)] * c0 * c1;
            ne += pi[layout::pi_index(1, 1)] * (c1 * c1 - cs2);
        }
        if constexpr (D >= 3)
        {
            ne += core::real_t(2) * pi[layout::pi_index(0, 2)] * c0 * c2;
            ne += core::real_t(2) * pi[layout::pi_index(1, 2)] * c1 * c2;
            ne += pi[layout::pi_index(2, 2)] * (c2 * c2 - cs2);
        }
        return ne;
    }

    /// Projection of the third-order tensor onto H_abc = c_a c_b c_c
    /// - (c_a d_bc + c_b d_ac + c_c d_ab) / 3.
    template <int D, class S>
    OPENCAL_HD_FORCEINLINE S third_projection(const S *t3, core::real_t c0, core::real_t c1,
                                              core::real_t c2)
    {
        if constexpr (D == 2)
        {
            const core::real_t H_xxy = c0 * c0 * c1 - c1 / core::real_t(3);
            const core::real_t H_xyy = c0 * c1 * c1 - c0 / core::real_t(3);
            return H_xxy * t3[0] + H_xyy * t3[1];
        }
        else
        {
            const core::real_t c[3] = {c0, c1, c2};
            const auto H = [&](int a, int b, int e) -> core::real_t
            {
                return c[a] * c[b] * c[e] - (c[a] * (b == e ? 1 : 0) + c[b] * (a == e ? 1 : 0) +
                                             c[e] * (a == b ? 1 : 0)) /
                                                core::real_t(3);
            };
            return H(0, 0, 1) * t3[0] + H(0, 1, 1) * t3[1] + H(0, 0, 2) * t3[2] +
                   H(0, 2, 2) * t3[3] + H(1, 2, 2) * t3[4] + H(1, 1, 2) * t3[5] +
                   H(0, 1, 2) * t3[6];
        }
    }

    /// Equilibrium and non-equilibrium parts along one direction with the lattice
    /// vector and weight already resolved.  Keeping them separate lets the wall
    /// force report the equilibrium part as pressure and the relaxed stress as the
    /// viscous part.
    template <class Lattice, class Terms, class S>
    OPENCAL_HD_FORCEINLINE void post_value_parts(const Terms &t, int i, core::real_t c0,
                                                 core::real_t c1, core::real_t c2, core::real_t w,
                                                 S &feq_out, S &neq_out)
    {
        constexpr int D = Lattice::D;
        S cu = c0 * t.u[0];
        if constexpr (D >= 2)
            cu += c1 * t.u[1];
        if constexpr (D >= 3)
            cu += c2 * t.u[2];

        const S feq = rules::equilibrium_from<Lattice>(i, t.rho, cu, t.u2);
        S neq = core::real_t(4.5) * w * pi_projection<Lattice>(t.pi, c0, c1, c2);
        if (t.third_order)
            neq += w * t.rho * core::real_t(13.5) * third_projection<D>(t.t3, c0, c1, c2);

        feq_out = feq;
        neq_out = neq;
    }

    /// Same decomposition with the direction's lattice vector and weight looked up
    /// from the lattice table.
    template <class Lattice, class Terms, class S>
    OPENCAL_HD_FORCEINLINE void post_value_parts(const Terms &t, int i, S &feq_out, S &neq_out)
    {
        constexpr int D = Lattice::D;
        const core::real_t c0 = static_cast<core::real_t>(Lattice::c_at(i, 0));
        const core::real_t c1 =
            D >= 2 ? static_cast<core::real_t>(Lattice::c_at(i, 1)) : core::real_t(0);
        const core::real_t c2 =
            D >= 3 ? static_cast<core::real_t>(Lattice::c_at(i, 2)) : core::real_t(0);
        const core::real_t w = static_cast<core::real_t>(Lattice::w_at(i));
        post_value_parts<Lattice>(t, i, c0, c1, c2, w, feq_out, neq_out);
    }

    /// Post-collision value along direction i.
    template <class Lattice, class Terms>
    OPENCAL_HD_FORCEINLINE typename Terms::value_type post_value(const Terms &t, int i)
    {
        using S = typename Terms::value_type;
        S feq{};
        S neq{};
        post_value_parts<Lattice>(t, i, feq, neq);
        return feq + neq;
    }

    /// Assemble the node-local reconstruction inputs.  `third_order` is decided
    /// by the caller because a batched host lane has no scalar positivity test.
    template <int D, class S>
    OPENCAL_HD_FORCEINLINE MomentTerms<D, S> make_moment_terms(S rho, const S *u, const S *pi,
                                                               bool third_order)
    {
        MomentTerms<D, S> t;
        t.rho = rho;
        for (int d = 0; d < D; ++d)
            t.u[d] = u[d];

        t.u2 = S(0);
        for (int d = 0; d < D; ++d)
            t.u2 += t.u[d] * t.u[d];

        for (int c = 0; c < MomentTerms<D, S>::n_pi; ++c)
            t.pi[c] = pi[c];

        t.third_order = third_order;
        if (t.third_order)
            compute_third_order<D>(t.rho, t.u, t.pi, t.t3);
        return t;
    }

    /// Effective relaxation rate of one node under a subgrid model.
    ///
    /// `SgsModel` is a policy with `compute_nu_t(S)`; `HasSgs == false` makes
    /// the subgrid branch disappear and returns the molecular rate verbatim.
    /// A node whose density is not positive keeps the molecular rate, and a
    /// zero eddy viscosity also returns it bit for bit instead of going
    /// through 1 / tau0.  The host relaxation-rate pass and the device
    /// collision kernel both call this, so the strain-rate estimate, the
    /// eddy-viscosity clamp and the evaluation order have one definition.
    template <class Lattice, class SgsModel, bool HasSgs>
    OPENCAL_HD_FORCEINLINE core::real_t effective_omega(
        core::real_t rho, const core::Tensor2<Lattice::D, core::real_t> &pi, core::real_t omega,
        const SgsModel &sgs)
    {
        if constexpr (!HasSgs)
        {
            (void)rho;
            (void)pi;
            (void)sgs;
            return omega;
        }
        else
        {
            if (!(rho > core::real_t(0)))
                return omega;
            const core::real_t tau0 = core::real_t(1) / omega;
            const core::Tensor2<Lattice::D, core::real_t> strain =
                strain_rate_from_stress<Lattice::D>(pi, rho, Lattice::cs_sq, tau0);
            const core::real_t nu_t = sgs.compute_nu_t(strain);
            if (nu_t == core::real_t(0))
                return omega;
            core::real_t tau_eff = tau0 + core::real_t(3) * nu_t;
            tau_eff = tau_eff < core::real_t(0.5001)
                          ? core::real_t(0.5001)
                          : (core::real_t(100) < tau_eff ? core::real_t(100) : tau_eff);
            return core::real_t(1) / tau_eff;
        }
    }

} // namespace opencal::dynamics::moment_math
