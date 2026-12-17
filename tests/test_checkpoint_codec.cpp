#include <gtest/gtest.h>

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/io/async_export.hpp>
#include <OpenCAL/io/checkpoint.hpp>
#include <OpenCAL/io/checkpoint_codec_pdf.hpp>
#include <OpenCAL/pipeline/checkpoint.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/pipeline/time_step_manager.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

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

// ── 装配级快照：staging → 后台落盘 → 恢复 ─────────────────────────────
//
//  校验和、临时文件与 rename 交给后台任务，主线程只把整份快照序列化到内存。
//  这里固定住两条契约：staging 内容与流式写入同源；落盘文件可以恢复，被篡改
//  或截断的文件必须被拒绝。

using opencal::core::Index;

/// 与实现相同的 FNV-1a 参数，用来在测试里独立算出文件尾的校验和。
constexpr std::uint64_t kHashOffset = 1469598103934665603ULL;
constexpr std::uint64_t kHashPrime = 1099511628211ULL;

std::uint64_t checksum_of(const std::vector<char>& body)
{
    std::uint64_t hash = kHashOffset;
    for (unsigned char byte : body)
    {
        hash ^= byte;
        hash *= kHashPrime;
    }
    return hash;
}

SimulationAssembly make_assembly()
{
    SimulationAssembly sim;
    sim.blocks.emplace_back();
    sim.block().nx = 3;
    sim.block().ny = 2;
    sim.block().nz = 1;
    auto& d = sim.block().add_fluid_distribution(
        "f", LatticeTag::D2Q9, /*has_force=*/false, /*has_macro=*/true);
    auto& pdfs = *d.pdf_storage();
    for (Index c = 0; c < pdfs.num_components(); ++c)
    {
        auto* values = pdfs.component(c);
        for (Index i = 0; i < pdfs.padded_nodes(); ++i)
            values[i] = static_cast<core::real_t>(100.0 * c + i + 0.5);
    }
    auto& macro = *d.macro_storage;
    for (Index c = 0; c < macro.num_components(); ++c)
    {
        auto* values = macro.component(c);
        for (Index i = 0; i < macro.padded_nodes(); ++i)
            values[i] = static_cast<core::real_t>(c + 0.25 * i);
    }
    return sim;
}

TEST(AssemblyCheckpoint, StagedBodyMatchesStreamedPrefix) {
    auto sim = make_assembly();
    pipeline::AssemblyCheckpointCodec codec(sim, 42, 1);

    std::ostringstream streamed;
    codec.write(streamed);

    std::vector<char> body;
    codec.encode(body);

    const std::string bytes = streamed.str();
    // ASSERT_GT 在本测试里不可用：assertor 以同名宏提供三参数比较断言，
    // 它覆盖 gtest 的两参数版本；这里用显式比较避免宏名歧义。
    ASSERT_TRUE(bytes.size() > body.size());
    // 流式写入 = staging + 尾部校验和，前缀必须完全一致。
    EXPECT_EQ(bytes.compare(0, body.size(), body.data(), body.size()), 0);
    EXPECT_EQ(bytes.size(), body.size() + sizeof(std::uint64_t));
}

TEST(AssemblyCheckpoint, BackgroundWriteIsRestorable) {
    const std::string dir = make_temp_dir("ckpt_assembly_async");
    auto source = make_assembly();

    pipeline::AssemblyCheckpointCodec codec(source, 10, 0);
    std::vector<char> body;
    codec.encode(body);

    io::CheckpointManager manager(dir, 0);
    const std::string path = manager.path_for(10);

    auto payload = std::make_shared<std::vector<char>>(std::move(body));
    bool published = false;
    io::AsyncExportQueue queue(1, /*threshold_bytes=*/16);
    // 走生产用的发布函数，而不是测试里复刻一份落盘逻辑。
    queue.submit(10, payload->size(), [payload, path, &published]() {
        published = pipeline::publish_staged_snapshot(path, *payload);
    });
    ASSERT_TRUE(queue.drain());
    ASSERT_TRUE(published);

    auto target = make_assembly();
    pipeline::AssemblyCheckpointCodec reader(target, 0, 0);
    ASSERT_TRUE(manager.restore(reader));
    EXPECT_EQ(reader.summary().step, static_cast<Index>(10));

    std::filesystem::remove_all(dir);
}

TEST(AssemblyCheckpoint, PublishLeavesNoTemporaryFile) {
    const std::string dir = make_temp_dir("ckpt_publish");
    // make_temp_dir 只负责清空，不建目录；发布函数本身不创建目录。
    std::filesystem::create_directories(dir);
    const std::vector<char> body{'a', 'b', 'c'};

    // 目录不存在：必须显式失败，且不留下临时文件。
    const std::string missing = dir + "/nope/000000000001.ckpt";
    EXPECT_FALSE(pipeline::publish_staged_snapshot(missing, body));
    EXPECT_FALSE(std::filesystem::exists(missing));
    EXPECT_FALSE(std::filesystem::exists(missing + ".tmp"));

    // 正常发布：目标存在、临时文件被 rename 掉。
    const std::string path = dir + "/000000000002.ckpt";
    EXPECT_TRUE(pipeline::publish_staged_snapshot(path, body));
    EXPECT_TRUE(std::filesystem::exists(path));
    EXPECT_FALSE(std::filesystem::exists(path + ".tmp"));
    std::filesystem::remove_all(dir);
}

TEST(AssemblyCheckpoint, TamperedAndTruncatedFilesAreRejected) {
    const std::string dir = make_temp_dir("ckpt_assembly_reject");
    auto source = make_assembly();

    pipeline::AssemblyCheckpointCodec codec(source, 20, 0);
    std::vector<char> body;
    codec.encode(body);

    io::CheckpointManager manager(dir, 0);
    const std::string path = manager.path_for(20);

    // 一字节篡改：校验和必须拒绝。校验和保留原始 body 的值——若按篡改后的
    // 内容重算，文件仍然自洽，读取端无从分辨，测的就不是篡改检测了。
    auto tampered = body;
    tampered[tampered.size() / 2] ^= 0x01;
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out.write(tampered.data(), static_cast<std::streamsize>(tampered.size()));
        const std::uint64_t checksum = checksum_of(body);
        out.write(reinterpret_cast<const char*>(&checksum), sizeof(checksum));
        ASSERT_TRUE(out.good());
    }

    auto target = make_assembly();
    pipeline::AssemblyCheckpointCodec reader(target, 0, 0);
    EXPECT_FALSE(manager.restore(reader));

    // 截断：读取端必须报错而不是恢复到半份状态。
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(body.data(), static_cast<std::streamsize>(body.size() / 2));
    }
    EXPECT_FALSE(manager.restore(reader));

    std::filesystem::remove_all(dir);
}

} // namespace
} // namespace opencal