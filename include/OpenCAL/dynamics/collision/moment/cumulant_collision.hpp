#pragma once
// ============================================================================
//  cumulant_collision.hpp — cumulant relaxation in closed form (3D only)
// ============================================================================
//
//  Relaxing second-order cumulants and transforming back is polynomial in the
//  velocity; the diagonal update therefore carries 1/tau, 1/tau^2 and constant
//  groups, while the shear components coincide with the central-moment rule.
//  The expression is written for a cyclic axis triple (a, b, c), which covers
//  the three diagonals of a symmetric tensor.  Body forces are not included,
//  matching the force-free validation cases.
//
//  Paper App. D.

#include <OpenCAL/dynamics/collision/moment/common.hpp>

namespace opencal::dynamics::moment {

template <class Lattice, class MacroT, class PiT, class SgsModel, bool HasSgs>
struct CumulantCollision
{
    static constexpr int dim = Lattice::D;
    static_assert(dim == 3, "CumulantCollision closed form is 3D only");

    using view_t = opencal::representation::moment::MomentView<dim, MacroT, PiT>;
    using layout = opencal::representation::moment::MomentLayout<dim>;
    using real_t = core::real_t;

    CumulantCollision(real_t omega, SgsModel sgs,
                      core::span<const std::uint8_t> solid)
        : omega_(omega), sgs_(std::move(sgs)), solid_(solid) {}

    static constexpr const char *name() { return "Cumulant"; }

    void prepare(const view_t &cur,
                 real_t *pi_post,
                 real_t *omega_eff,
                 backend::BackendKind backend) const
    {
        detail::fill_relaxation_rates<HasSgs, Lattice>(
            cur, solid_, omega_, sgs_, omega_eff, backend);

        const core::Index count = cur.num_nodes();
        const int n_pi = layout::n_pi;

        auto relax_node = [&](core::Index n) {
            const real_t rho = cur.rho(n);
            const real_t inv_tau = omega_eff[n];
            const real_t inv_tau2 = inv_tau * inv_tau;

            std::array<real_t, 3> u{cur.u(n, 0), cur.u(n, 1), cur.u(n, 2)};

            // Total deviatoric second moment S = u u + Pi / rho.
            std::array<std::array<real_t, 3>, 3> S{};
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b)
                {
                    const real_t off =
                        cur.pi(n, layout::pi_index(a, b)) /
                        (rho > real_t(0) ? rho : real_t(1));
                    S[a][b] = u[a] * u[b] + off;
                }

            for (int k = 0; k < 3; ++k)
            {
                const int a = k, b = (k + 1) % 3, c = (k + 2) % 3;
                const real_t ua = u[a], ub = u[b], uc = u[c];
                const real_t ua2 = ua * ua, ub2 = ub * ub, uc2 = uc * uc;
                const real_t ua4 = ua2 * ua2, ub4 = ub2 * ub2, uc4 = uc2 * uc2;
                const real_t Saa = S[a][a], Sbb = S[b][b], Scc = S[c][c];
                const real_t d = real_t(2) * Saa - Sbb - Scc;
                const real_t trace = Saa + Sbb + Scc;

                const real_t t1 =
                    ua4 - real_t(0.5) * ub4 - real_t(0.5) * uc4 -
                    real_t(0.25) * ua2 * ub2 - real_t(0.25) * ua2 * uc2 +
                    real_t(0.5) * ub2 * uc2 -
                    real_t(0.5) * ua2 * d +
                    real_t(0.25) * ub2 * (real_t(2) * Sbb - Saa - Scc) +
                    real_t(0.25) * uc2 * (real_t(2) * Scc - Saa - Sbb);

                const real_t t2 =
                    -real_t(2) * ua4 + real_t(0.25) * ub4 +
                    real_t(0.25) * uc4 + real_t(1.25) * ua2 * ub2 +
                    real_t(1.25) * ua2 * uc2 - ub2 * uc2 +
                    (real_t(2) / real_t(3)) * ua2 -
                    (real_t(1) / real_t(3)) * ub2 -
                    (real_t(1) / real_t(3)) * uc2 +
                    real_t(0.25) * ua2 *
                        (real_t(8) * Saa - real_t(7) * Sbb - real_t(7) * Scc) +
                    real_t(0.25) * ub2 * (real_t(2) * Saa - Sbb + real_t(2) * Scc) +
                    real_t(0.25) * uc2 * (real_t(2) * Saa + real_t(2) * Sbb - Scc) -
                    (real_t(1) / real_t(3)) * d;

                const real_t t3 =
                    -real_t(1.25) * ua4 + real_t(0.25) * ub4 +
                    real_t(0.25) * uc4 - ua2 * ub2 - ua2 * uc2 +
                    real_t(0.5) * ub2 * uc2 +
                    (real_t(1) / real_t(3)) * (ua2 + ub2 + uc2) +
                    (real_t(1.25) * ua2 - real_t(0.25) * ub2 -
                     real_t(0.25) * uc2) *
                        trace +
                    (real_t(1) / real_t(3)) * d;

                const real_t s_new = inv_tau2 * t1 + inv_tau * t2 + t3;
                const int idx = n * n_pi + layout::pi_index(a, a);
                pi_post[idx] = rho * (s_new - ua2);
            }

            const int cross_a[3] = {0, 0, 1};
            const int cross_b[3] = {1, 2, 2};
            for (int k = 0; k < 3; ++k)
            {
                const int comp = layout::pi_index(cross_a[k], cross_b[k]);
                pi_post[n * n_pi + comp] =
                    (real_t(1) - inv_tau) * cur.pi(n, comp);
            }
        };

        backend::run_range(backend, 0, count, relax_node);
    }

private:
    real_t omega_;
    SgsModel sgs_;
    core::span<const std::uint8_t> solid_;
};

} // namespace opencal::dynamics::moment
