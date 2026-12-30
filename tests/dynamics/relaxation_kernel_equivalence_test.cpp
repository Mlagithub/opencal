#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/domain/grid_classifier.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/domain/neighbor_offsets.hpp>
#include <OpenCAL/dynamics/collision/pdf/bgk_collision.hpp>
#include <OpenCAL/dynamics/composed_collision.hpp>
#include <OpenCAL/dynamics/relaxation/relaxation_kernel.hpp>
#include <OpenCAL/dynamics/rules/bgk_rule.hpp>
#include <OpenCAL/representation/pdf/streaming.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>

namespace opencal
{
    namespace
    {

        using Lattice = core::lattice::D2Q9;
        using PdfView = opencal::representation::pdf::PdfView<Lattice>;
        using MacroView = opencal::representation::pdf::MacroView;
        using RelaxOp = dynamics::ComposedCollision<Lattice, dynamics::BgkCollision<Lattice>>;

        constexpr int kQ = Lattice::Q;
        constexpr int kD = Lattice::D;
        using Force = core::Vector<core::real_t, kD>;

        template <typename L>
        domain::LinkTable make_test_links(core::Index nx, core::Index ny, bool periodic)
        {
            const domain::BlockDomain block(0, nx, ny, 1, 0, 0, 0, 0, 0, 0, 0, periodic, periodic,
                                            false);
            domain::FlagField flags(block.total_nodes());
            opencal::GridSpec spec;
            spec.Nx = nx;
            spec.Ny = ny;
            spec.Nz = 1;
            spec.per_x = periodic;
            spec.per_y = periodic;
            spec.per_z = false;
            auto result = domain::GridClassifier::classify_points(block, flags, spec);
            domain::GridClassifier::build_inner_outer<L>(result, nx, ny, 1);
            domain::GridClassifier::build_links<L>(result, block, spec);
            return std::move(result.link_table);
        }

        /// A small D2Q9 grid whose parity-0 buffer is seeded with a deterministic
        /// equilibrium plus a per-direction perturbation.  The seed depends only on
        /// (idx, i), so two independently constructed grids hold bit-identical input.
        struct Grid
        {
            core::Index nx;
            core::Index ny;
            core::Index n;
            domain::FieldStorage pdf_storage;
            domain::FieldStorage macro_storage;
            PdfView pdfs;
            MacroView macro;

            Grid(core::Index nx_, core::Index ny_, bool periodic)
                : nx(nx_), ny(ny_), n(nx_ * ny_), pdf_storage(n, kQ), macro_storage(n, 4),
                  pdfs(pdf_storage, nx_, ny_, 1, periodic, periodic, false),
                  macro(macro_storage, nx_, ny_, 1, periodic, periodic, false)
            {
                for (core::Index idx = 0; idx < n; ++idx)
                {
                    const core::real_t rho =
                        core::real_t(1) + core::real_t(1e-3) * static_cast<core::real_t>(
                                                                   static_cast<int>(idx % 7) - 3);
                    std::array<core::real_t, kD> u{};
                    u[0] = core::real_t(2e-2) *
                           static_cast<core::real_t>(static_cast<int>(idx % 5) - 2);
                    u[1] = core::real_t(1.5e-2) *
                           static_cast<core::real_t>(static_cast<int>(idx % 3) - 1);
                    std::array<core::real_t, kQ> feq{};
                    dynamics::rules::equilibrium<Lattice>(rho, u.data(), feq.data());
                    for (int i = 0; i < kQ; ++i)
                    {
                        const core::real_t wobble =
                            core::real_t(1) +
                            core::real_t(1e-4) * static_cast<core::real_t>((i % 3) - 1);
                        pdfs.f(idx, i, 0) = feq[i] * wobble;
                    }
                }
            }
        };

        /// Independent reference for the collapse contract: after the streaming pass
        /// the streamed populations live in the next parity slots of the same node.
        /// The operator writes the macro state, checks stability, relaxes and writes
        /// the result back to those slots.
        void reference_collapse(Grid &grid, core::Index idx, int parity, const RelaxOp &op,
                                const Force &force, std::uint64_t &err_mask)
        {
            std::array<core::real_t, kQ> f_in;
            const int next_parity = 1 - parity;
            for (int i = 0; i < kQ; ++i)
                f_in[i] = grid.pdfs.read(idx, i, next_parity);

            core::real_t rho = core::real_t(0);
            core::real_t u_arr[kD] = {};
            op.compute_and_write_macro(f_in.data(), idx, nullptr, rho, u_arr, grid.macro, force);

            Force u{};
            for (int d = 0; d < kD; ++d)
                u[d] = u_arr[d];

            err_mask |= ASSERT_LBM_STABLE_MASK(rho, u.norm_sq(), Lattice::cs_sq);

            const auto f_out = op.relax(f_in, rho, u, force, idx, nullptr);
            for (int i = 0; i < kQ; ++i)
                grid.pdfs.write(idx, i, next_parity) = f_out[i];
        }

        void expect_same_state(const Grid &a, const Grid &b)
        {
            EXPECT_EQ(a.n, b.n);
            for (core::Index idx = 0; idx < a.n; ++idx)
            {
                EXPECT_DOUBLE_EQ(a.macro.rho(idx), b.macro.rho(idx)) << "idx " << idx;
                EXPECT_DOUBLE_EQ(a.macro.ux(idx), b.macro.ux(idx)) << "idx " << idx;
                EXPECT_DOUBLE_EQ(a.macro.uy(idx), b.macro.uy(idx)) << "idx " << idx;
                for (int i = 0; i < kQ; ++i)
                {
                    EXPECT_DOUBLE_EQ(a.pdfs.f(idx, i, 1), b.pdfs.f(idx, i, 1))
                        << "idx " << idx << " dir " << i;
                }
            }
        }

        /// Runs the safe-path wrapper on one grid and the reference on another, then
        /// compares both the written populations and the macro state.
        void check_wrapper_matches_reference(core::Index nx, core::Index ny, bool periodic,
                                             const Force &force)
        {
            Grid wrapped(nx, ny, periodic);
            Grid reference(nx, ny, periodic);
            const RelaxOp op(core::real_t(1.7));

            const domain::LinkTable links = make_test_links<Lattice>(nx, ny, periodic);
            opencal::representation::pdf::stream_pdf_in_place<Lattice>(wrapped.pdfs, 0, links);
            opencal::representation::pdf::stream_pdf_in_place<Lattice>(reference.pdfs, 0, links);

            std::uint64_t wrapped_mask = 0;
            std::uint64_t reference_mask = 0;
            for (core::Index idx = 0; idx < wrapped.n; ++idx)
            {
                dynamics::relaxation::gather_then_collapse(wrapped.pdfs, wrapped.macro, idx, 0, op,
                                                           wrapped_mask, force, nullptr);
                reference_collapse(reference, idx, 0, op, force, reference_mask);
            }

            EXPECT_EQ(wrapped_mask, reference_mask);
            expect_same_state(wrapped, reference);
        }

        void check_offset_path_matches_safe_path(core::Index nx, core::Index ny, bool periodic,
                                                 const Force &force)
        {
            Grid safe(nx, ny, periodic);
            Grid fast(nx, ny, periodic);
            const RelaxOp op(core::real_t(1.7));
            const auto offsets = domain::NeighborOffsets<Lattice>::compute(nx, ny, 1);

            const domain::LinkTable links = make_test_links<Lattice>(nx, ny, periodic);
            opencal::representation::pdf::stream_pdf_in_place<Lattice>(safe.pdfs, 0, links);
            opencal::representation::pdf::stream_pdf_in_place<Lattice>(fast.pdfs, 0, links);

            std::uint64_t safe_mask = 0;
            std::uint64_t fast_mask = 0;
            // The offset path is only valid for nodes whose neighbours are in bounds,
            // so the comparison is restricted to the interior of the grid.
            for (core::Index y = 1; y + 1 < ny; ++y)
                for (core::Index x = 1; x + 1 < nx; ++x)
                {
                    const core::Index idx = x + y * nx;
                    dynamics::relaxation::gather_then_collapse(safe.pdfs, safe.macro, idx, 0, op,
                                                               safe_mask, force, nullptr);
                    dynamics::relaxation::gather_then_collapse(
                        fast.pdfs, fast.macro, idx, 0, offsets, op, fast_mask, force, nullptr);
                }

            EXPECT_EQ(safe_mask, fast_mask);
            expect_same_state(safe, fast);
        }

        /// A periodic 3x3 grid has a valid neighbour for every node, so the safe
        /// gather never falls back to bounce-back.
        TEST(RelaxationKernel, WrapperMatchesOwnStrategyCalls)
        {
            check_wrapper_matches_reference(3, 3, true, Force{});
        }

        TEST(RelaxationKernel, WrapperMatchesOwnStrategyCallsWithForce)
        {
            check_wrapper_matches_reference(3, 3, true, Force{1e-5, -2e-6});
        }

        /// A non-periodic grid exercises the half-way bounce-back fallback at the
        /// boundary, which the reference implements independently.
        TEST(RelaxationKernel, WrapperMatchesReferenceAtBounceBackBoundary)
        {
            check_wrapper_matches_reference(3, 3, false, Force{});
        }

        TEST(RelaxationKernel, OffsetPathMatchesSafePath)
        {
            check_offset_path_matches_safe_path(5, 5, true, Force{});
        }

        TEST(RelaxationKernel, OffsetPathMatchesSafePathWithForce)
        {
            check_offset_path_matches_safe_path(5, 5, true, Force{3e-6, 4e-6});
        }

    } // namespace
} // namespace opencal
