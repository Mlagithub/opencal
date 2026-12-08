#include <gtest/gtest.h>

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/observers/force_snapshot.hpp>

#include <vector>

namespace opencal {
namespace {

using Lattice = core::lattice::D2Q9;

TEST(ForceSnapshot, MatchesDirectPdfRead) {
    constexpr core::Index N = 4;
    domain::FieldStorage storage(N, 2 * Lattice::Q);
    opencal::representation::pdf::PdfView<Lattice> pdfs(storage, N, 1, 1);
    for (core::Index n = 0; n < N; ++n)
        for (int q = 0; q < Lattice::Q; ++q)
            for (int p = 0; p < 2; ++p)
                pdfs.f(n, q, p) = 0.1 * (q + 1) + 0.01 * n + 10.0 * p;

    const std::vector<core::Index> nodes{1, 3};
    const domain::AnyFieldView view(pdfs);
    const auto snapshot = observers::sample_momentum_exchange<Lattice>(
        view, core::span<const core::Index>(nodes.data(), nodes.size()), 1);

    ASSERT_TRUE(snapshot.node_force.size() == nodes.size());
    for (std::size_t k = 0; k < nodes.size(); ++k) {
        core::Vector<core::real_t, 3> expected{};
        const core::Index n = nodes[k];
        for (int i = 0; i < Lattice::Q; ++i) {
            const core::real_t diff = pdfs.f(n, i, 1) +
                                      pdfs.f(n, Lattice::opp[i], 1);
            for (int d = 0; d < Lattice::D; ++d)
                expected[d] += diff * static_cast<core::real_t>(Lattice::c[i][d]);
        }
        for (int d = 0; d < 3; ++d)
            EXPECT_DOUBLE_EQ(snapshot.node_force[k][d], expected[d]);
    }

    core::Vector<core::real_t, 3> summed{};
    for (const auto& f : snapshot.node_force)
        for (int d = 0; d < 3; ++d)
            summed[d] += f[d];
    const auto total = snapshot.total();
    for (int d = 0; d < 3; ++d)
        EXPECT_DOUBLE_EQ(total[d], summed[d]);
}

TEST(ForceSnapshot, EmptyBoundaryGivesZero) {
    constexpr core::Index N = 2;
    domain::FieldStorage storage(N, 2 * Lattice::Q);
    opencal::representation::pdf::PdfView<Lattice> pdfs(storage, N, 1, 1);
    const domain::AnyFieldView view(pdfs);

    const auto snapshot = observers::sample_momentum_exchange<Lattice>(
        view, core::span<const core::Index>(), 0);
    EXPECT_TRUE(snapshot.node_force.empty());
    const auto total = snapshot.total();
    EXPECT_DOUBLE_EQ(total[0], 0.0);
    EXPECT_DOUBLE_EQ(total[1], 0.0);
    EXPECT_DOUBLE_EQ(total[2], 0.0);
}

} // namespace
} // namespace opencal
