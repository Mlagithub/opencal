#include <gtest/gtest.h>

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/io/checkpoint.hpp>
#include <OpenCAL/io/checkpoint_codec_pdf.hpp>
#include <OpenCAL/pipeline/time_step_manager.hpp>

#include <filesystem>
#include <string>
#include <type_traits>

namespace
{
    /// Round-off budget of the build's compute precision.  The values on this
    /// path travel through core::real_t, so an exact comparison only holds in
    /// a double-precision build.
    constexpr double kRealTol =
        std::is_same_v<opencal::core::real_t, float> ? 1e-6 : 1e-12;

    template <class A, class B>
    void expect_close(A a, B b)
    {
        EXPECT_NEAR(a, b, kRealTol);
    }
} // namespace


namespace opencal {
namespace {

using Lattice = core::lattice::D2Q9;

struct Fixture {
    static constexpr core::Index nx = 3, ny = 2, nz = 1;
    static constexpr core::Index N = nx * ny * nz;

    domain::FieldStorage pdf_storage{N, 2 * Lattice::Q};
    opencal::representation::pdf::PdfView<Lattice> pdfs{pdf_storage, nx, ny, nz};
    domain::FieldStorage macro_storage{N, 4};
    opencal::representation::pdf::MacroView macro{macro_storage, nx, ny, nz};
    domain::FlagField flags{N};
    pipeline::TimeStepManager time_step;
};

void fill(Fixture& f) {
    for (core::Index i = 0; i < Fixture::N; ++i) {
        for (int q = 0; q < Lattice::Q; ++q)
            for (int p = 0; p < 2; ++p)
                f.pdfs.f(i, q, p) = 1000.0 * p + 100.0 * q + i + 0.5;
        f.macro.rho(i) = 1.0 + 0.1 * i;
        f.macro.ux(i) = 0.01 * i;
        f.macro.uy(i) = -0.02 * i;
        f.macro.uz(i) = 0.03 * i;
        f.flags.set_flag(i, (i % 2 == 0) ? NodeFlag::FLUID
                                         : NodeFlag::SOLID_BOUNCE_BACK);
    }
    for (int s = 0; s < 5; ++s) f.time_step.advance();
}

void clear(Fixture& f) {
    for (core::Index i = 0; i < Fixture::N; ++i) {
        for (int q = 0; q < Lattice::Q; ++q)
            for (int p = 0; p < 2; ++p)
                f.pdfs.f(i, q, p) = 0.0;
        f.macro.rho(i) = 0.0;
        f.macro.ux(i) = 0.0;
        f.macro.uy(i) = 0.0;
        f.macro.uz(i) = 0.0;
        f.flags.set_flag(i, NodeFlag::FLUID);
    }
    f.time_step = pipeline::TimeStepManager{};
}

std::string make_temp_dir(const std::string& name) {
    auto dir = std::filesystem::temp_directory_path() / ("opencal_" + name);
    std::filesystem::remove_all(dir);
    return dir.string();
}

TEST(CheckpointCodec, PdfRoundTrip) {
    const std::string dir = make_temp_dir("ckpt_pdf_roundtrip");
    Fixture source;
    fill(source);

    io::CheckpointManager manager(dir, 0);
    io::PdfCheckpointCodec<Lattice> writer(
        source.pdfs, source.macro, source.flags, source.time_step);
    ASSERT_TRUE(manager.save(source.time_step.step(), writer));
    ASSERT_TRUE(manager.list().size() == 1u);

    Fixture target;
    clear(target);
    io::PdfCheckpointCodec<Lattice> reader(
        target.pdfs, target.macro, target.flags, target.time_step);
    ASSERT_TRUE(manager.restore(reader));

    for (core::Index i = 0; i < Fixture::N; ++i) {
        for (int q = 0; q < Lattice::Q; ++q)
            for (int p = 0; p < 2; ++p)
                expect_close(target.pdfs.f(i, q, p),
                                 1000.0 * p + 100.0 * q + i + 0.5);
        expect_close(target.macro.rho(i), 1.0 + 0.1 * i);
        expect_close(target.macro.ux(i), 0.01 * i);
        expect_close(target.macro.uy(i), -0.02 * i);
        expect_close(target.macro.uz(i), 0.03 * i);
        EXPECT_EQ(target.flags.get_flag(i),
                  (i % 2 == 0) ? NodeFlag::FLUID
                               : NodeFlag::SOLID_BOUNCE_BACK);
    }
    EXPECT_EQ(target.time_step.step(), 5u);
    EXPECT_EQ(target.time_step.parity(), 1);

    std::filesystem::remove_all(dir);
}

TEST(CheckpointCodec, RestoreRejectsMismatchedGrid) {
    const std::string dir = make_temp_dir("ckpt_pdf_mismatch");
    Fixture source;
    fill(source);

    io::CheckpointManager manager(dir, 0);
    io::PdfCheckpointCodec<Lattice> writer(
        source.pdfs, source.macro, source.flags, source.time_step);
    ASSERT_TRUE(manager.save(source.time_step.step(), writer));

    // A field with a different node count must be refused, not partially filled.
    domain::FieldStorage other_pdf(7, 2 * Lattice::Q);
    opencal::representation::pdf::PdfView<Lattice> other_view(other_pdf, 7, 1, 1);
    domain::FieldStorage other_macro(7, 4);
    opencal::representation::pdf::MacroView other_macro_view(other_macro, 7, 1, 1);
    domain::FlagField other_flags(7);
    pipeline::TimeStepManager other_time;

    io::PdfCheckpointCodec<Lattice> reader(
        other_view, other_macro_view, other_flags, other_time);
    EXPECT_FALSE(manager.restore(reader));

    std::filesystem::remove_all(dir);
}

} // namespace
} // namespace opencal