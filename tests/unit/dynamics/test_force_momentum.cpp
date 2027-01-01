#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/dynamics/registered_models.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>
#include <OpenCAL/representation/moment/storage.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace opencal
{
    namespace
    {

        using core::real_t;

        constexpr real_t kEqTol = real_t(1024) * std::numeric_limits<real_t>::epsilon();

        template <class Lattice>
        void compute_moments(const std::array<real_t, Lattice::Q> &f, real_t &rho,
                             std::array<real_t, Lattice::D> &u)
        {
            constexpr int D = Lattice::D;
            constexpr int Q = Lattice::Q;
            rho = real_t(0);
            u = {};
            for (int i = 0; i < Q; ++i)
            {
                rho += f[i];
                for (int d = 0; d < D; ++d)
                    u[d] += f[i] * static_cast<real_t>(Lattice::c_at(i, d));
            }
            for (int d = 0; d < D; ++d)
                u[d] /= rho;
        }

        /// Uniform body force on a single periodic node.  The raw velocity starts at
        /// -F/(2 rho) so the physical velocity starts at zero; after N steps the
        /// half-force definition has to report exactly N F/rho.
        template <class Lattice, class Op>
        void check_pdf_body_force(const char *label, real_t force_x, real_t omega, int steps)
        {
            SCOPED_TRACE(label);
            constexpr int D = Lattice::D;
            constexpr int Q = Lattice::Q;

            const real_t rho0 = real_t(1.0);
            std::array<real_t, D> force{};
            force[0] = force_x;
            std::array<real_t, D> u0{};
            u0[0] = -force_x / (real_t(2) * rho0);

            std::array<real_t, Q> f{};
            std::array<real_t, Q> f_next{};
            dynamics::rules::equilibrium<Lattice>(rho0, u0.data(), f.data());

            Op op(omega);
            real_t rho = rho0;
            std::array<real_t, D> u = u0;
            for (int step = 0; step < steps; ++step)
            {
                op(f.data(), rho, u.data(), force.data(), nullptr, f_next.data());
                f = f_next;
                compute_moments<Lattice>(f, rho, u);
            }

            real_t mass = real_t(0);
            for (int i = 0; i < Q; ++i)
                mass += f[i];
            EXPECT_NEAR(mass, rho0, kEqTol);

            std::array<real_t, D> u_phys{};
            dynamics::rules::macro_velocity<Lattice>(rho, u.data(), force.data(), u_phys.data());
            const real_t expected = static_cast<real_t>(steps) * force_x / rho0;
            const real_t scale = std::max(real_t(1), std::abs(expected));
            EXPECT_NEAR(u_phys[0], expected, kEqTol * scale);
            // The transverse components stay at rest.
            for (int d = 1; d < D; ++d)
                EXPECT_NEAR(u_phys[d], real_t(0), kEqTol * scale);
        }

        template <class Lattice> void run_pdf_body_force_suite()
        {
            const real_t force = real_t(2.0e-5);
            const real_t omega = real_t(1.2);
            const int steps = 64;

            check_pdf_body_force<Lattice, dynamics::BgkSource<Lattice>>("BGK", force, omega, steps);
            check_pdf_body_force<Lattice, dynamics::MrtForce<Lattice>>("MRT", force, omega, steps);
            check_pdf_body_force<Lattice, dynamics::TrtForce<Lattice>>("TRT", force, omega, steps);
            check_pdf_body_force<Lattice, dynamics::RegularizedForce<Lattice>>("Regularized", force,
                                                                               omega, steps);
            check_pdf_body_force<Lattice, dynamics::CentralMomentForce<Lattice>>(
                "CentralMoment", force, omega, steps);
            check_pdf_body_force<Lattice, dynamics::CumulantForce<Lattice>>("Cumulant", force,
                                                                            omega, steps);
        }

        /// Moment uniform force test.  The kernel advances (rho, u, Pi) on a one-node
        /// periodic grid; the physical velocity is the stored raw u plus the
        /// half-force correction.
        template <class Lattice>
        void check_moment_body_force(const std::string &rule, real_t force_x, real_t omega,
                                     int steps)
        {
            constexpr int D = Lattice::D;
            using storage_t = opencal::representation::moment::MomentStorage<D>;
            using view_t = opencal::representation::moment::MomentView<D>;

            const real_t rho0 = real_t(1.0);
            std::array<real_t, D> force{};
            force[0] = force_x;
            std::array<real_t, D> u0{};
            u0[0] = -force_x / (real_t(2) * rho0);

            std::vector<std::uint8_t> solid(1, 0);
            typename dynamics::relaxation::MomentRelaxationKernel<Lattice>::Grid grid{};
            grid.nx = 1;
            grid.ny = 1;
            grid.nz = 1;
            grid.periodic = {true, true, true};

            dynamics::relaxation::MomentRelaxationKernel<Lattice> kernel(
                grid, core::span<const std::uint8_t>(solid), omega);
            if (rule != "BGK")
            {
                kernel.set_collision(
                    dynamics::make_moment_collision<Lattice, real_t, real_t,
                                                    dynamics::relaxation::NoSgs, false>(
                        rule, omega, dynamics::relaxation::NoSgs{},
                        core::span<const std::uint8_t>(solid)),
                    rule);
            }
            kernel.set_body_force(force);

            storage_t storage(1, 1);
            {
                view_t cur(storage.current());
                cur.set_rho(0, rho0);
                for (int d = 0; d < D; ++d)
                    cur.set_u(0, d, u0[d]);
                for (int c = 0; c < view_t::layout::n_pi; ++c)
                    cur.set_pi(0, c, real_t(0));
            }

            std::array<core::Index, 1> nodes{0};
            for (int step = 0; step < steps; ++step)
            {
                view_t cur(storage.current());
                view_t nxt(storage.next());
                kernel.stage_i_collide(cur);
                kernel.stage_ii_gather(cur, nxt, core::span<const core::Index>(nodes));
                storage.swap();
            }

            view_t fin(storage.current());
            const real_t rho = fin.rho(0);
            std::array<real_t, D> u{};
            for (int d = 0; d < D; ++d)
                u[d] = fin.u(0, d);
            std::array<real_t, D> u_phys{};
            dynamics::rules::macro_velocity<Lattice>(rho, u.data(), force.data(), u_phys.data());

            EXPECT_NEAR(rho, rho0, kEqTol);
            const real_t expected = static_cast<real_t>(steps) * force_x / rho0;
            const real_t scale = std::max(real_t(1), std::abs(expected));
            EXPECT_NEAR(u_phys[0], expected, kEqTol * scale) << rule;
            for (int d = 1; d < D; ++d)
                EXPECT_NEAR(u_phys[d], real_t(0), kEqTol * scale) << rule;
        }

        /// The distribution-space Guo update and the moment Guo update describe the
        /// same collision: reconstructing the moment state must reproduce the PDF
        /// output point by point.
        template <class Lattice> void check_pdf_moment_equivalence()
        {
            constexpr int D = Lattice::D;
            constexpr int Q = Lattice::Q;
            using layout = opencal::representation::moment::MomentLayout<D>;
            using storage_t = opencal::representation::moment::MomentStorage<D>;
            using view_t = opencal::representation::moment::MomentView<D>;

            std::mt19937_64 rng(0x51ee7u);
            std::uniform_real_distribution<real_t> rho_dist(real_t(0.85), real_t(1.15));
            std::uniform_real_distribution<real_t> u_dist(real_t(-0.05), real_t(0.05));
            std::uniform_real_distribution<real_t> force_dist(real_t(-3.0e-4), real_t(3.0e-4));
            std::uniform_real_distribution<real_t> pi_dist(real_t(-2.0e-3), real_t(2.0e-3));
            std::uniform_real_distribution<real_t> omega_dist(real_t(0.7), real_t(1.5));

            for (int sample = 0; sample < 6; ++sample)
            {
                const real_t rho = rho_dist(rng);
                const real_t omega = omega_dist(rng);
                std::array<real_t, D> u{};
                std::array<real_t, D> force{};
                for (int d = 0; d < D; ++d)
                {
                    u[d] = u_dist(rng);
                    force[d] = force_dist(rng);
                }
                std::array<real_t, layout::n_pi> pi{};
                for (int a = 0; a < D; ++a)
                    for (int b = a; b < D; ++b)
                        pi[layout::pi_index(a, b)] = pi_dist(rng);

                // Build the second-order closed distribution that stores this state.
                std::array<real_t, Q> feq{};
                dynamics::rules::equilibrium<Lattice>(rho, u.data(), feq.data());
                std::array<real_t, Q> f{};
                for (int i = 0; i < Q; ++i)
                {
                    real_t ne = real_t(0);
                    for (int a = 0; a < D; ++a)
                    {
                        const real_t ca = static_cast<real_t>(Lattice::c_at(i, a));
                        for (int b = 0; b < D; ++b)
                        {
                            const real_t cb = static_cast<real_t>(Lattice::c_at(i, b));
                            ne += pi[layout::pi_index(a, b)] *
                                  (ca * cb - (a == b ? Lattice::cs_sq : real_t(0)));
                        }
                    }
                    f[i] = feq[i] + real_t(4.5) * Lattice::w_at(i) * ne;
                }

                dynamics::BgkSource<Lattice> pdf_op(omega);
                std::array<real_t, Q> f_pdf{};
                pdf_op(f.data(), rho, u.data(), force.data(), nullptr, f_pdf.data());

                std::vector<std::uint8_t> solid(1, 0);
                typename dynamics::relaxation::MomentRelaxationKernel<Lattice>::Grid grid{};
                grid.nx = 1;
                grid.ny = 1;
                grid.nz = 1;
                grid.periodic = {true, true, true};
                dynamics::relaxation::MomentRelaxationKernel<Lattice> kernel(
                    grid, core::span<const std::uint8_t>(solid), omega);
                kernel.set_body_force(force);

                storage_t storage(1, 1);
                view_t cur(storage.current());
                cur.set_rho(0, rho);
                for (int d = 0; d < D; ++d)
                    cur.set_u(0, d, u[d]);
                for (int c = 0; c < layout::n_pi; ++c)
                    cur.set_pi(0, c, pi[c]);

                kernel.stage_i_collide(cur);
                std::array<real_t, Q> f_moment{};
                for (int i = 0; i < Q; ++i)
                    f_moment[i] = kernel.reconstruct_post(cur, 0, i);

                for (int i = 0; i < Q; ++i)
                {
                    const real_t scale =
                        std::max(real_t(1), std::max(std::abs(f_pdf[i]), std::abs(f_moment[i])));
                    EXPECT_NEAR(f_moment[i], f_pdf[i], kEqTol * scale)
                        << "sample " << sample << " direction " << i;
                }
            }
        }

        TEST(ForceMomentum, PdfBodyForceD2Q9)
        {
            run_pdf_body_force_suite<core::lattice::D2Q9>();
        }

        TEST(ForceMomentum, MomentBodyForceD2Q9)
        {
            const real_t force = real_t(2.0e-5);
            const real_t omega = real_t(1.2);
            check_moment_body_force<core::lattice::D2Q9>("BGK", force, omega, 64);
            check_moment_body_force<core::lattice::D2Q9>("CentralMoment", force, omega, 64);
        }

        TEST(ForceMomentum, MomentBodyForceD3Q19)
        {
            const real_t force = real_t(2.0e-5);
            const real_t omega = real_t(1.2);
            check_moment_body_force<core::lattice::D3Q19>("BGK", force, omega, 64);
            check_moment_body_force<core::lattice::D3Q19>("CentralMoment", force, omega, 64);
            check_moment_body_force<core::lattice::D3Q19>("Cumulant", force, omega, 64);
        }

        TEST(ForceMomentum, PdfMomentEquivalenceD2Q9)
        {
            check_pdf_moment_equivalence<core::lattice::D2Q9>();
        }

        TEST(ForceMomentum, PdfMomentEquivalenceD3Q19)
        {
            check_pdf_moment_equivalence<core::lattice::D3Q19>();
        }

        TEST(ForceMomentum, PdfMomentEquivalenceD3Q27)
        {
            check_pdf_moment_equivalence<core::lattice::D3Q27>();
        }

    } // namespace
} // namespace opencal
