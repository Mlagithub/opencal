#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/io/artifact.hpp>
#include <OpenCAL/io/async_export.hpp>
#include <OpenCAL/io/checkpoint.hpp>
#include <OpenCAL/io/checkpoint_codec_pdf.hpp>
#include <OpenCAL/io/state_codec.hpp>
#include <OpenCAL/pipeline/checkpoint.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/pipeline/time_step_manager.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <gtest/gtest.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace
{
    /// Round-off budget of the build's compute precision.  The values on this
    /// path travel through core::real_t, so an exact comparison only holds in
    /// a double-precision build.
    constexpr double kRealTol = std::is_same_v<opencal::core::real_t, float> ? 1e-6 : 1e-12;

    template <class A, class B> void expect_close(A a, B b)
    {
        EXPECT_NEAR(a, b, kRealTol);
    }
} // namespace

namespace opencal::communication
{
    struct MpiGuardTestAccess
    {
        static void set(int rank, int size, bool enabled)
        {
            MpiGuard::instance().set(rank, size, enabled);
        }
    };
} // namespace opencal::communication

namespace opencal
{
    namespace
    {

        using Lattice = core::lattice::D2Q9;

        struct Fixture
        {
            static constexpr core::Index nx = 3, ny = 2, nz = 1;
            static constexpr core::Index N = nx * ny * nz;

            domain::FieldStorage pdf_storage{N, Lattice::Q};
            opencal::representation::pdf::PdfView<Lattice> pdfs{pdf_storage, nx, ny, nz};
            domain::FieldStorage macro_storage{N, 4};
            opencal::representation::pdf::MacroView macro{macro_storage, nx, ny, nz};
            domain::FlagField flags{N};
            pipeline::TimeStepManager time_step;
        };

        void fill(Fixture &f)
        {
            for (int s = 0; s < 5; ++s)
                f.time_step.advance();
            const int live_parity = f.time_step.parity();
            for (core::Index i = 0; i < Fixture::N; ++i)
            {
                for (int q = 0; q < Lattice::Q; ++q)
                    f.pdfs.write(i, q, live_parity) = 1000.0 * live_parity + 100.0 * q + i + 0.5;
                f.macro.rho(i) = 1.0 + 0.1 * i;
                f.macro.ux(i) = 0.01 * i;
                f.macro.uy(i) = -0.02 * i;
                f.macro.uz(i) = 0.03 * i;
                f.flags.set_flag(i, (i % 2 == 0) ? NodeFlag::FLUID : NodeFlag::SOLID_BOUNCE_BACK);
            }
        }

        void clear(Fixture &f)
        {
            for (core::Index i = 0; i < Fixture::N; ++i)
            {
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

        std::string make_temp_dir(const std::string &name)
        {
            auto dir = std::filesystem::temp_directory_path() / ("opencal_" + name);
            std::filesystem::remove_all(dir);
            return dir.string();
        }

        void append_bytes(std::vector<char> &out, const void *data, std::size_t size)
        {
            const auto *first = static_cast<const char *>(data);
            out.insert(out.end(), first, first + size);
        }

        template <class T> void append_value(std::vector<char> &out, T value)
        {
            append_bytes(out, &value, sizeof(T));
        }

        TEST(CheckpointCodec, PdfRoundTrip)
        {
            const std::string dir = make_temp_dir("ckpt_pdf_roundtrip");
            Fixture source;
            fill(source);

            io::CheckpointManager manager(dir, 0);
            io::PdfCheckpointCodec<Lattice> writer(source.pdfs, source.macro, source.flags,
                                                   source.time_step);
            ASSERT_TRUE(manager.save(source.time_step.step(), writer));
            ASSERT_TRUE(manager.list().size() == 1u);

            Fixture target;
            clear(target);
            io::PdfCheckpointCodec<Lattice> reader(target.pdfs, target.macro, target.flags,
                                                   target.time_step);
            ASSERT_TRUE(manager.restore(reader));

            for (core::Index i = 0; i < Fixture::N; ++i)
            {
                for (int q = 0; q < Lattice::Q; ++q)
                    expect_close(target.pdfs.read(i, q, 1), 1000.0 + 100.0 * q + i + 0.5);
                expect_close(target.macro.rho(i), 1.0 + 0.1 * i);
                expect_close(target.macro.ux(i), 0.01 * i);
                expect_close(target.macro.uy(i), -0.02 * i);
                expect_close(target.macro.uz(i), 0.03 * i);
                EXPECT_EQ(target.flags.get_flag(i),
                          (i % 2 == 0) ? NodeFlag::FLUID : NodeFlag::SOLID_BOUNCE_BACK);
            }
            EXPECT_EQ(target.time_step.step(), 5u);
            EXPECT_EQ(target.time_step.parity(), 1);

            std::filesystem::remove_all(dir);
        }

        TEST(CheckpointCodec, PdfLegacyVersionIsRejectedWithMigrationHint)
        {
            const std::string dir = make_temp_dir("ckpt_pdf_legacy");
            Fixture source;
            fill(source);

            io::CheckpointManager manager(dir, 0);
            io::PdfCheckpointCodec<Lattice> writer(source.pdfs, source.macro, source.flags,
                                                   source.time_step);
            ASSERT_TRUE(manager.save(source.time_step.step(), writer));
            const std::string path = manager.path_for(source.time_step.step());
            {
                std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
                ASSERT_TRUE(file.is_open());
                file.seekp(8, std::ios::beg);
                const std::uint32_t legacy_version = 2;
                file.write(reinterpret_cast<const char *>(&legacy_version), sizeof(legacy_version));
                ASSERT_TRUE(file.good());
            }

            Fixture target;
            clear(target);
            io::PdfCheckpointCodec<Lattice> reader(target.pdfs, target.macro, target.flags,
                                                   target.time_step);
            EXPECT_FALSE(manager.restore(reader));

            std::ifstream in(path, std::ios::binary);
            ASSERT_TRUE(in.is_open());
            try
            {
                reader.read(in);
                FAIL() << "legacy PDF checkpoint version must be rejected";
            }
            catch (const std::runtime_error &error)
            {
                const std::string message = error.what();
                EXPECT_NE(message.find("version 2"), std::string::npos);
                EXPECT_NE(message.find("single-buffer"), std::string::npos);
                EXPECT_NE(message.find("restart from scratch"), std::string::npos);
                EXPECT_NE(message.find("previous version"), std::string::npos);
            }
            in.close();
            std::filesystem::remove_all(dir);
        }

        TEST(CheckpointCodec, RestoreRejectsMismatchedGrid)
        {
            const std::string dir = make_temp_dir("ckpt_pdf_mismatch");
            Fixture source;
            fill(source);

            io::CheckpointManager manager(dir, 0);
            io::PdfCheckpointCodec<Lattice> writer(source.pdfs, source.macro, source.flags,
                                                   source.time_step);
            ASSERT_TRUE(manager.save(source.time_step.step(), writer));

            // A field with a different node count must be refused, not partially filled.
            domain::FieldStorage other_pdf(7, Lattice::Q);
            opencal::representation::pdf::PdfView<Lattice> other_view(other_pdf, 7, 1, 1);
            domain::FieldStorage other_macro(7, 4);
            opencal::representation::pdf::MacroView other_macro_view(other_macro, 7, 1, 1);
            domain::FlagField other_flags(7);
            pipeline::TimeStepManager other_time;

            io::PdfCheckpointCodec<Lattice> reader(other_view, other_macro_view, other_flags,
                                                   other_time);
            EXPECT_FALSE(manager.restore(reader));

            std::filesystem::remove_all(dir);
        }

        // ── 装配级快照：staging → 后台落盘 → 恢复 ─────────────────────────────
        //
        //  校验和、临时文件与 rename 交给后台任务，主线程只把整份快照序列化到内存。
        //  这里固定住两条契约：staging 内容与流式写入同源；落盘文件可以恢复，被篡改
        //  或截断的文件必须被拒绝。

        using opencal::core::Index;

        /// 文件尾校验和的独立参考实现：版本 3 是 CRC-64/XZ，版本 1/2 是逐字节
        /// FNV-1a。两者都从文件头版本判断，用来验证写入端与跨版本恢复。
        constexpr std::uint64_t kHashOffset = 1469598103934665603ULL;
        constexpr std::uint64_t kHashPrime = 1099511628211ULL;
        constexpr std::uint64_t kCrc64Polynomial = 0xC96C5795D7870F42ULL;

        std::uint64_t fnv1a_of(const std::vector<char> &body)
        {
            std::uint64_t hash = kHashOffset;
            for (unsigned char byte : body)
            {
                hash ^= byte;
                hash *= kHashPrime;
            }
            return hash;
        }

        std::uint64_t crc64_of(const std::vector<char> &body)
        {
            std::uint64_t crc = ~std::uint64_t{0};
            for (unsigned char byte : body)
            {
                crc ^= byte;
                for (int bit = 0; bit < 8; ++bit)
                    crc = (crc >> 1) ^ ((crc & 1ULL) ? kCrc64Polynomial : 0ULL);
            }
            return crc ^ ~std::uint64_t{0};
        }

        TEST(AssemblyCheckpoint, Crc64KnownAnswerLocksParameters)
        {
            // CRC-64/XZ 的标准校验值：多项式、初值与异或值任一改动都会失败。
            const std::vector<char> input{'1', '2', '3', '4', '5', '6', '7', '8', '9'};
            EXPECT_EQ(crc64_of(input), 0x995DC9BBDF1939FAULL);
        }

        SimulationAssembly make_assembly()
        {
            SimulationAssembly sim;
            sim.global_domain.Nx = 3;
            sim.global_domain.Ny = 2;
            sim.global_domain.Nz = 1;
            sim.blocks.emplace_back();
            sim.block().nx = 3;
            sim.block().ny = 2;
            sim.block().nz = 1;
            auto &d = sim.block().add_fluid_distribution("f", LatticeTag::D2Q9, /*has_force=*/false,
                                                         /*has_macro=*/true);
            auto &pdfs = *d.pdf_storage();
            for (Index c = 0; c < pdfs.num_components(); ++c)
            {
                auto *values = pdfs.component(c);
                for (Index i = 0; i < pdfs.padded_nodes(); ++i)
                    values[i] = static_cast<core::real_t>(100.0 * c + i + 0.5);
            }
            auto &macro = *d.macro_storage;
            for (Index c = 0; c < macro.num_components(); ++c)
            {
                auto *values = macro.component(c);
                for (Index i = 0; i < macro.padded_nodes(); ++i)
                    values[i] = static_cast<core::real_t>(c + 0.25 * i);
            }
            sim.block().flag_field = std::make_shared<domain::FlagField>(sim.block().num_nodes());
            for (Index i = 0; i < sim.block().num_nodes(); ++i)
                sim.block().flag_field->set_flag(i, (i % 2 == 0) ? NodeFlag::FLUID
                                                                 : NodeFlag::SOLID_BOUNCE_BACK);
            return sim;
        }

        void fill_pdf_sentinel(SimulationAssembly &sim, core::real_t value)
        {
            for (auto &blk : sim.blocks)
            {
                for (auto &dist : blk.distributions)
                {
                    auto &pdfs = *dist.pdf_storage();
                    for (Index c = 0; c < pdfs.num_components(); ++c)
                        for (Index i = 0; i < pdfs.padded_nodes(); ++i)
                            pdfs.component(c)[i] = value;
                    if (dist.macro_storage)
                        for (Index c = 0; c < dist.macro_storage->num_components(); ++c)
                            for (Index i = 0; i < dist.macro_storage->padded_nodes(); ++i)
                                dist.macro_storage->component(c)[i] = value;
                }
                if (blk.flag_field)
                    for (Index i = 0; i < blk.flag_field->num_nodes(); ++i)
                        blk.flag_field->set_flag(i, NodeFlag::FLUID);
            }
        }

        TEST(AssemblyCheckpoint, StagedBodyMatchesStreamedPrefix)
        {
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

            // 尾部必须是独立参考算出的 CRC-64/XZ：整块哈希不能只与自己自洽。
            std::uint64_t stored = 0;
            std::memcpy(&stored, bytes.data() + body.size(), sizeof(stored));
            EXPECT_EQ(stored, crc64_of(body));
        }

        TEST(AssemblyCheckpoint, BackgroundWriteIsRestorable)
        {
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
            io::StagedArtifact artifact;
            artifact.cls = io::ArtifactClass::Checkpoint;
            artifact.step = 10;
            artifact.paths = {path};
            artifact.bytes = payload->size();
            artifact.commit = [payload, path, &published]()
            {
                published = pipeline::publish_staged_snapshot(path, *payload);
                return published;
            };
            queue.submit(artifact);
            ASSERT_TRUE(queue.drain());
            ASSERT_TRUE(published);

            auto target = make_assembly();
            pipeline::AssemblyCheckpointCodec reader(target, 0, 0);
            ASSERT_TRUE(manager.restore(reader));
            EXPECT_EQ(reader.summary().step, static_cast<Index>(10));

            std::filesystem::remove_all(dir);
        }

        TEST(AssemblyCheckpoint, PublishLeavesNoTemporaryFile)
        {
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

        TEST(AssemblyCheckpoint, TamperedAndTruncatedFilesAreRejected)
        {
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
                const std::uint64_t checksum = crc64_of(body);
                out.write(reinterpret_cast<const char *>(&checksum), sizeof(checksum));
                ASSERT_TRUE(out.good());
            }

            auto target = make_assembly();
            fill_pdf_sentinel(target, -7.5);
            pipeline::AssemblyCheckpointCodec reader(target, 0, 0);
            const auto expect_target_untouched = [&]()
            {
                const auto &pdfs = *target.blocks.front().distributions.front().pdf_storage();
                for (Index c = 0; c < pdfs.num_components(); ++c)
                    for (Index i = 0; i < pdfs.padded_nodes(); ++i)
                        EXPECT_EQ(pdfs.component(c)[i], core::real_t(-7.5));
                const auto &macro = *target.blocks.front().distributions.front().macro_storage;
                for (Index c = 0; c < macro.num_components(); ++c)
                    for (Index i = 0; i < macro.padded_nodes(); ++i)
                        EXPECT_EQ(macro.component(c)[i], core::real_t(-7.5));
                EXPECT_EQ(reader.summary().step, static_cast<Index>(0));
                EXPECT_EQ(reader.summary().parity, 0);
            };
            EXPECT_FALSE(manager.restore(reader));
            expect_target_untouched();

            // 截断：读取端必须报错而不是恢复到半份状态。
            {
                std::ofstream out(path, std::ios::binary | std::ios::trunc);
                out.write(body.data(), static_cast<std::streamsize>(body.size() / 2));
            }
            EXPECT_FALSE(manager.restore(reader));
            expect_target_untouched();

            // 正文完整但尾部校验和被改写：同样必须拒绝。
            {
                std::ofstream out(path, std::ios::binary | std::ios::trunc);
                out.write(body.data(), static_cast<std::streamsize>(body.size()));
                const std::uint64_t checksum = crc64_of(body) ^ 1ULL;
                out.write(reinterpret_cast<const char *>(&checksum), sizeof(checksum));
                ASSERT_TRUE(out.good());
            }
            EXPECT_FALSE(manager.restore(reader));
            expect_target_untouched();

            std::filesystem::remove_all(dir);
        }

        TEST(AssemblyCheckpoint, OversizedHeaderCountsAreRejectedBeforeAllocation)
        {
            io::StateHeader header;
            header.grid.nx = 4;
            header.grid.ny = 4;
            header.grid.nz = 1;
            header.step = 7;
            header.parity = 0;

            std::string bytes;
            {
                std::ostringstream out(std::ios::out | std::ios::binary);
                io::OstreamStateSink sink(out);
                io::write_state_header(sink, header);
                bytes = out.str();
            }
            ASSERT_GE(bytes.size(), 8u);

            const auto expect_rejected = [](const std::string &stream_bytes, const char *needle)
            {
                std::istringstream in(stream_bytes, std::ios::in | std::ios::binary);
                io::IstreamStateSource source(in);
                try
                {
                    (void)io::read_state_header(source);
                    ADD_FAILURE() << "expected rejection for " << needle;
                }
                catch (const std::runtime_error &error)
                {
                    EXPECT_NE(std::string(error.what()).find(needle), std::string::npos)
                        << error.what();
                }
            };

            // A corrupted header can declare any count; the reader must reject
            // it before reserving memory for that many entries.
            {
                std::string bad = bytes;
                const std::uint32_t huge = 0xFFFFFFFFu;
                std::memcpy(bad.data() + bad.size() - 8, &huge, sizeof(huge));
                expect_rejected(bad, "block count");
            }
            {
                std::string bad = bytes;
                const std::uint32_t huge = 0xFFFFFFFFu;
                std::memcpy(bad.data() + bad.size() - 4, &huge, sizeof(huge));
                expect_rejected(bad, "level clock count");
            }

            // A payload name length is likewise validated before the string is
            // allocated.
            {
                std::string name_bytes(4, '\0');
                const std::uint32_t huge = 0xFFFFFFFFu;
                std::memcpy(name_bytes.data(), &huge, sizeof(huge));
                std::istringstream in(name_bytes, std::ios::in | std::ios::binary);
                io::IstreamStateSource source(in);
                try
                {
                    (void)io::read_state_name(source);
                    ADD_FAILURE() << "expected an oversized name length to be rejected";
                }
                catch (const std::runtime_error &error)
                {
                    EXPECT_NE(std::string(error.what()).find("name length"), std::string::npos)
                        << error.what();
                }
            }
        }

        TEST(AssemblyCheckpoint, MalformedHeaderFieldsAreRejected)
        {
            const auto expect_rejected = [](const io::StateHeader &header, const char *needle)
            {
                std::ostringstream out(std::ios::out | std::ios::binary);
                io::OstreamStateSink sink(out);
                io::write_state_header(sink, header);
                std::istringstream in(out.str(), std::ios::in | std::ios::binary);
                io::IstreamStateSource source(in);
                try
                {
                    (void)io::read_state_header(source);
                    ADD_FAILURE() << "expected rejection for " << needle;
                }
                catch (const std::runtime_error &error)
                {
                    EXPECT_NE(std::string(error.what()).find(needle), std::string::npos)
                        << error.what();
                }
            };

            io::StateHeader base;
            base.grid.nx = 4;
            base.grid.ny = 4;
            base.grid.nz = 1;
            base.rank = 0;
            base.rank_count = 1;

            {
                io::StateHeader bad = base;
                bad.dimension = 4;
                expect_rejected(bad, "dimension");
            }
            {
                io::StateHeader bad = base;
                bad.grid.spacing[1] = std::numeric_limits<core::real_t>::quiet_NaN();
                expect_rejected(bad, "non-finite grid spacing");
            }
            {
                io::StateHeader bad = base;
                bad.grid.domain_min[0] = std::numeric_limits<core::real_t>::infinity();
                expect_rejected(bad, "non-finite domain origin");
            }
            {
                io::StateHeader bad = base;
                bad.rank_count = 0;
                expect_rejected(bad, "rank count");
            }
            {
                io::StateHeader bad = base;
                bad.rank = 2;
                bad.rank_count = 2;
                expect_rejected(bad, "outside rank count");
            }
            {
                io::StateHeader bad = base;
                io::StateBlockLayout block;
                block.nx = (1ull << 25);
                bad.blocks.push_back(block);
                expect_rejected(bad, "block extent x");
            }
            {
                io::StateHeader bad = base;
                io::StateBlockLayout block;
                block.level = 1000;
                bad.blocks.push_back(block);
                expect_rejected(bad, "block level");
            }
        }

        TEST(AssemblyCheckpoint, VersionTwoFileWithFnvChecksumIsRejected)
        {
            const std::string dir = make_temp_dir("ckpt_assembly_v2_legacy");
            auto source = make_assembly();

            constexpr std::uint64_t kLegacyMagic = 0x00504B434C41434FULL;
            constexpr std::uint64_t kLegacyStep = 7;
            std::vector<char> body;
            append_value<std::uint64_t>(body, kLegacyMagic);
            append_value<std::uint32_t>(body, 2);
            append_value<std::uint32_t>(body, sizeof(core::real_t));
            append_value<std::uint64_t>(body, kLegacyStep);
            append_value<std::int32_t>(body, 1);
            append_value<std::uint32_t>(body, 1);
            append_value<std::uint32_t>(body, 0);
            append_value<std::uint32_t>(body, 0);
            const auto &blk = source.block();
            const auto &d = blk.distributions.front();
            const auto &pdfs = *d.pdf_storage();
            append_value<std::uint32_t>(body, static_cast<std::uint32_t>(blk.block_id()));
            append_value<std::uint64_t>(body, static_cast<std::uint64_t>(blk.nx));
            append_value<std::uint64_t>(body, static_cast<std::uint64_t>(blk.ny));
            append_value<std::uint64_t>(body, static_cast<std::uint64_t>(blk.nz));
            append_value<std::uint32_t>(body, 1);
            append_value<std::uint32_t>(body, static_cast<std::uint32_t>(d.name.size()));
            append_bytes(body, d.name.data(), d.name.size());
            append_value<std::uint32_t>(body, static_cast<std::uint32_t>(d.lattice_tag));
            append_value<std::uint8_t>(body, static_cast<std::uint8_t>(d.representation));
            const bool has_macro = d.macro_storage != nullptr;
            const bool has_force = d.force_storage != nullptr;
            append_value<std::uint8_t>(body, static_cast<std::uint8_t>(has_macro ? 1 : 0));
            append_value<std::uint8_t>(body, static_cast<std::uint8_t>(has_force ? 1 : 0));
            append_value<std::uint8_t>(body, 0);
            append_value<std::uint8_t>(body, 0);
            append_value<std::uint32_t>(body, 0);
            append_value<std::uint64_t>(body, static_cast<std::uint64_t>(pdfs.num_nodes()));
            append_value<std::uint64_t>(body, static_cast<std::uint64_t>(pdfs.padded_nodes()));
            append_value<std::uint32_t>(body, static_cast<std::uint32_t>(pdfs.num_components()));
            for (Index c = 0; c < pdfs.num_components(); ++c)
                append_bytes(body, pdfs.component(c),
                             static_cast<std::size_t>(pdfs.padded_nodes()) * sizeof(core::real_t));
            if (has_macro)
            {
                const auto &macro = *d.macro_storage;
                for (Index c = 0; c < macro.num_components(); ++c)
                    append_bytes(body, macro.component(c),
                                 static_cast<std::size_t>(macro.padded_nodes()) *
                                     sizeof(core::real_t));
            }
            if (has_force)
            {
                const auto &force = *d.force_storage;
                for (Index c = 0; c < force.num_components(); ++c)
                    append_bytes(body, force.component(c),
                                 static_cast<std::size_t>(force.padded_nodes()) *
                                     sizeof(core::real_t));
            }
            const Index flag_count = blk.flag_field ? blk.flag_field->num_nodes() : 0;
            append_value<std::uint64_t>(body, static_cast<std::uint64_t>(flag_count));
            for (Index i = 0; i < flag_count; ++i)
                append_value<std::uint8_t>(body,
                                           static_cast<std::uint8_t>(blk.flag_field->get_flag(i)));
            const std::uint64_t checksum = fnv1a_of(body);
            append_value<std::uint64_t>(body, checksum);

            io::CheckpointManager manager(dir, 0);
            const std::string path = manager.path_for(7);
            {
                std::ofstream out(path, std::ios::binary | std::ios::trunc);
                ASSERT_TRUE(out.is_open());
                out.write(body.data(), static_cast<std::streamsize>(body.size()));
                ASSERT_TRUE(out.good());
            }

            auto target = make_assembly();
            pipeline::AssemblyCheckpointCodec reader(target, 0, 0);
            EXPECT_FALSE(manager.restore(reader));
            std::ifstream in(path, std::ios::binary);
            ASSERT_TRUE(in.is_open());
            try
            {
                reader.read(in);
                FAIL() << "legacy assembly checkpoint version must be rejected";
            }
            catch (const std::runtime_error &error)
            {
                const std::string message = error.what();
                EXPECT_NE(message.find("version 2"), std::string::npos);
                EXPECT_NE(message.find("single-buffer"), std::string::npos);
                EXPECT_NE(message.find("restart from scratch"), std::string::npos);
                EXPECT_NE(message.find("previous version"), std::string::npos);
            }
            in.close();

            std::filesystem::remove_all(dir);
        }

        TEST(AssemblyCheckpoint, RetentionIsDeterministicWithTwoIoThreads)
        {
            const std::string dir = make_temp_dir("ckpt_assembly_retention_io2");
            std::filesystem::create_directories(dir);

            auto sim = make_assembly();
            // 阈值设为 0，保证每一份快照都真正进入后台队列，由两个线程并发写盘。
            sim.io_queue = std::make_shared<io::AsyncExportQueue>(
                /*num_threads=*/2, /*threshold_bytes=*/0);

            CheckpointSpec spec;
            spec.directory = dir;
            spec.keep = 3;
            pipeline::CheckpointObserver observer(sim, spec, dir);

            constexpr int kSnapshots = 9;
            for (int n = 1; n <= kSnapshots; ++n)
                observer.process(static_cast<Index>(n * 10), n % 2);

            ASSERT_TRUE(sim.io_queue->drain());
            // 与运行收尾顺序一致：排空全部写任务后再按 keep 裁剪。
            pipeline::cleanup_checkpoints(spec, dir);

            io::CheckpointManager manager(dir, spec.keep);
            const auto steps = manager.list();
            ASSERT_TRUE(steps.size() == 3u);
            EXPECT_EQ(steps[0], static_cast<Index>(70));
            EXPECT_EQ(steps[1], static_cast<Index>(80));
            EXPECT_EQ(steps[2], static_cast<Index>(90));

            std::filesystem::remove_all(dir);
        }

        TEST(AssemblyCheckpoint, ZeroKeepRetainsEverySnapshot)
        {
            const std::string dir = make_temp_dir("ckpt_assembly_keep_all");
            std::filesystem::create_directories(dir);

            auto sim = make_assembly();
            sim.io_queue = std::make_shared<io::AsyncExportQueue>(
                /*num_threads=*/2, /*threshold_bytes=*/0);

            CheckpointSpec spec;
            spec.directory = dir;
            spec.keep = 0;
            pipeline::CheckpointObserver observer(sim, spec, dir);

            for (int n = 1; n <= 4; ++n)
                observer.process(static_cast<Index>(n * 10), 0);
            ASSERT_TRUE(sim.io_queue->drain());

            io::CheckpointManager manager(dir, spec.keep);
            const auto steps = manager.list();
            ASSERT_TRUE(steps.size() == 4u);
            EXPECT_EQ(steps[0], static_cast<Index>(10));
            EXPECT_EQ(steps[1], static_cast<Index>(20));
            EXPECT_EQ(steps[2], static_cast<Index>(30));
            EXPECT_EQ(steps[3], static_cast<Index>(40));

            std::filesystem::remove_all(dir);
        }

        TEST(AssemblyCheckpoint, RetentionIsDeterministicAcrossIoThreads)
        {
            // 保留集合只由「步首 + 运行尾」两个主线程边界决定，与后台线程数无关。
            for (int threads : {1, 2, 4})
            {
                SCOPED_TRACE(threads);
                const std::string dir =
                    make_temp_dir("ckpt_retention_threads_" + std::to_string(threads));
                std::filesystem::create_directories(dir);

                auto sim = make_assembly();
                sim.io_queue = std::make_shared<io::AsyncExportQueue>(
                    /*num_threads=*/threads, /*threshold_bytes=*/0);

                CheckpointSpec spec;
                spec.directory = dir;
                spec.keep = 3;
                pipeline::CheckpointObserver observer(sim, spec, dir);

                for (int n = 1; n <= 9; ++n)
                    observer.process(static_cast<Index>(n * 10), n % 2);

                ASSERT_TRUE(sim.io_queue->drain());
                pipeline::cleanup_checkpoints(spec, dir);

                io::CheckpointManager manager(dir, spec.keep);
                const auto steps = manager.list();
                ASSERT_TRUE(steps.size() == 3u);
                EXPECT_EQ(steps[0], static_cast<Index>(70));
                EXPECT_EQ(steps[1], static_cast<Index>(80));
                EXPECT_EQ(steps[2], static_cast<Index>(90));

                std::filesystem::remove_all(dir);
            }
        }

        TEST(AssemblyCheckpoint, TailCheckpointPrunedAfterDrain)
        {
            const std::string dir = make_temp_dir("ckpt_tail_prune");
            std::filesystem::create_directories(dir);

            auto sim = make_assembly();
            sim.io_queue = std::make_shared<io::AsyncExportQueue>(
                /*num_threads=*/2, /*threshold_bytes=*/0);

            CheckpointSpec spec;
            spec.directory = dir;
            spec.keep = 2;
            pipeline::CheckpointObserver observer(sim, spec, dir);

            for (int n = 1; n <= 5; ++n)
                observer.process(static_cast<Index>(n * 10), 0);

            // 运行尾的裁剪在 drain 之后：在途检查点对裁剪不可见，收敛由这一步保证。
            ASSERT_TRUE(sim.io_queue->drain());
            pipeline::cleanup_checkpoints(spec, dir);

            io::CheckpointManager manager(dir, spec.keep);
            const auto steps = manager.list();
            ASSERT_TRUE(steps.size() == 2u);
            EXPECT_EQ(steps[0], static_cast<Index>(40));
            EXPECT_EQ(steps[1], static_cast<Index>(50));

            std::filesystem::remove_all(dir);
        }

        TEST(AssemblyCheckpoint, InFlightCheckpointIsNotPruned)
        {
            const std::string dir = make_temp_dir("ckpt_in_flight");
            std::filesystem::create_directories(dir);

            io::CheckpointManager manager(dir, /*keep=*/1);
            const std::vector<char> body{'a', 'b', 'c'};
            for (int n = 1; n <= 3; ++n)
                ASSERT_TRUE(pipeline::publish_staged_snapshot(
                    manager.path_for(static_cast<Index>(n * 10)), body));

            // 第 4 份卡在 rename 之前：它的最终路径此刻还不存在。
            std::mutex gate_mutex;
            std::condition_variable gate;
            bool go = false;
            std::atomic<bool> started{false};
            const std::string in_flight = manager.path_for(40);
            std::thread writer(
                [&]
                {
                    {
                        std::unique_lock<std::mutex> lock(gate_mutex);
                        started = true;
                        gate.notify_all();
                        gate.wait(lock, [&] { return go; });
                    }
                    pipeline::publish_staged_snapshot(in_flight, body);
                });
            {
                std::unique_lock<std::mutex> lock(gate_mutex);
                ASSERT_TRUE(
                    gate.wait_for(lock, std::chrono::seconds(10), [&] { return started.load(); }));
            }

            // 主线程照常按 keep 裁剪：只处理磁盘上以最终名可见的文件，在途的那一份
            // 不在列举结果里，因此永远不会被删掉。
            manager.cleanup();
            EXPECT_FALSE(std::filesystem::exists(in_flight));
            EXPECT_TRUE(std::filesystem::exists(manager.path_for(30)));

            {
                std::lock_guard<std::mutex> lock(gate_mutex);
                go = true;
            }
            gate.notify_all();
            writer.join();

            EXPECT_TRUE(std::filesystem::exists(in_flight));
            manager.cleanup();
            const auto steps = manager.list();
            ASSERT_TRUE(steps.size() == 1u);
            EXPECT_EQ(steps[0], static_cast<Index>(40));

            std::filesystem::remove_all(dir);
        }

        // ── 多块快照：按块号匹配、层号一致、拒绝时不污染状态 ─────────────────

        struct BlockSpec
        {
            Index id;
            Index nx;
            Index ny;
        };

        using MomentView2 = representation::moment::MomentView<2, core::real_t, core::real_t>;

        void fill_moment_block(SimulationAssembly::BlockState &blk, Index id, core::real_t base)
        {
            auto &d = blk.distributions.front();
            auto &state = d.moment_state<2>().storage();
            for (int layer = 0; layer < 2; ++layer)
            {
                MomentView2 view(state.state(layer));
                for (Index n = 0; n < view.num_nodes(); ++n)
                {
                    view.set_rho(n, base + static_cast<core::real_t>(0.001 * n));
                    for (int dim = 0; dim < 2; ++dim)
                        view.set_u(n, dim,
                                   base * (dim == 0 ? 0.01 : -0.02) +
                                       static_cast<core::real_t>(0.0001 * static_cast<double>(n)));
                    for (int c = 0; c < 3; ++c)
                        view.set_pi(n, c,
                                    base * 0.001 + static_cast<core::real_t>(0.00001 * (n + c)));
                }
            }
            (void)id;
        }

        SimulationAssembly make_moment_assembly(const std::vector<BlockSpec> &specs,
                                                int current_layer)
        {
            SimulationAssembly sim;
            sim.global_domain.Nx = 1;
            sim.global_domain.Ny = 1;
            sim.global_domain.Nz = 1;
            for (const auto &spec : specs)
            {
                sim.global_domain.Nx = std::max(sim.global_domain.Nx, spec.nx);
                sim.global_domain.Ny = std::max(sim.global_domain.Ny, spec.ny);
                sim.blocks.emplace_back();
                auto &blk = sim.blocks.back();
                blk.nx = spec.nx;
                blk.ny = spec.ny;
                blk.nz = 1;
                blk.distributed = true;
                blk.info.block =
                    domain::BlockDomain(spec.id, spec.nx, spec.ny, 1, 0, 0, 0, 0, 0, 0);
                blk.add_moment_distribution("f", LatticeTag::D2Q9);
                fill_moment_block(blk, spec.id, 1.0 + 0.5 * static_cast<double>(spec.id));
                blk.distributions.front().moment_state<2>().storage().set_current_index(
                    current_layer);
                blk.flag_field = std::make_shared<domain::FlagField>(blk.num_nodes());
                for (Index i = 0; i < blk.num_nodes(); ++i)
                    blk.flag_field->set_flag(i, ((i + spec.id) % 2 == 0)
                                                    ? NodeFlag::FLUID
                                                    : NodeFlag::SOLID_BOUNCE_BACK);
            }
            return sim;
        }

        void fill_sentinel(SimulationAssembly &sim, core::real_t value, int layer)
        {
            for (auto &blk : sim.blocks)
            {
                auto &d = blk.distributions.front();
                auto &state = d.moment_state<2>().storage();
                for (int l = 0; l < 2; ++l)
                {
                    MomentView2 view(state.state(l));
                    for (Index n = 0; n < view.num_nodes(); ++n)
                    {
                        view.set_rho(n, value);
                        for (int dim = 0; dim < 2; ++dim)
                            view.set_u(n, dim, value);
                        for (int c = 0; c < 3; ++c)
                            view.set_pi(n, c, value);
                    }
                }
                state.set_current_index(layer);
                if (blk.flag_field)
                    for (Index i = 0; i < blk.flag_field->num_nodes(); ++i)
                        blk.flag_field->set_flag(i, NodeFlag::FLUID);
            }
        }

        void expect_moment_block_equal(SimulationAssembly::BlockState &actual,
                                       SimulationAssembly::BlockState &expected)
        {
            ASSERT_TRUE(actual.nx == expected.nx);
            ASSERT_TRUE(actual.ny == expected.ny);
            ASSERT_TRUE(actual.nz == expected.nz);
            auto &state = actual.distributions.front().moment_state<2>().storage();
            auto &want = expected.distributions.front().moment_state<2>().storage();
            EXPECT_EQ(state.current_index(), want.current_index());
            for (int layer = 0; layer < 2; ++layer)
            {
                MomentView2 got(state.state(layer));
                MomentView2 ref(want.state(layer));
                ASSERT_TRUE(got.num_nodes() == ref.num_nodes());
                for (Index n = 0; n < got.num_nodes(); ++n)
                {
                    EXPECT_EQ(got.rho(n), ref.rho(n));
                    for (int dim = 0; dim < 2; ++dim)
                        EXPECT_EQ(got.u(n, dim), ref.u(n, dim));
                    for (int c = 0; c < 3; ++c)
                        EXPECT_EQ(got.pi(n, c), ref.pi(n, c));
                }
            }
            if (actual.flag_field && expected.flag_field)
            {
                ASSERT_TRUE(actual.flag_field->num_nodes() == expected.flag_field->num_nodes());
                for (Index i = 0; i < actual.flag_field->num_nodes(); ++i)
                    EXPECT_EQ(actual.flag_field->get_flag(i), expected.flag_field->get_flag(i));
            }
        }

        TEST(AssemblyCheckpoint, MultiBlockMomentRoundTripMatchesById)
        {
            const std::string dir = make_temp_dir("ckpt_multi_moment");
            auto source = make_moment_assembly({{3, 3, 2}, {8, 4, 2}}, /*layer=*/1);

            io::CheckpointManager manager(dir, 0);
            pipeline::AssemblyCheckpointCodec writer(source, 55, 1);
            ASSERT_TRUE(manager.save(55, writer));

            // 目标块顺序与源相反：恢复必须按块号匹配，而不是按本地序号错位套用。
            auto target = make_moment_assembly({{8, 4, 2}, {3, 3, 2}}, /*layer=*/0);
            fill_sentinel(target, 77.0, 0);
            pipeline::AssemblyCheckpointCodec reader(target, 0, 0);
            ASSERT_TRUE(manager.restore(reader));

            EXPECT_EQ(reader.summary().step, static_cast<Index>(55));
            EXPECT_EQ(reader.summary().parity, 1);
            ASSERT_TRUE(target.blocks.size() == 2u);
            // target[0] 是块 8，对应 source[1]；target[1] 是块 3，对应 source[0]。
            expect_moment_block_equal(target.blocks[0], source.blocks[1]);
            expect_moment_block_equal(target.blocks[1], source.blocks[0]);

            std::filesystem::remove_all(dir);
        }

        TEST(AssemblyCheckpoint, RejectedMultiBlockRestoreLeavesStateUntouched)
        {
            const std::string dir = make_temp_dir("ckpt_multi_reject");
            auto source = make_moment_assembly({{0, 2, 2}, {1, 2, 3}}, 0);

            io::CheckpointManager manager(dir, 0);
            pipeline::AssemblyCheckpointCodec writer(source, 12, 0);
            ASSERT_TRUE(manager.save(12, writer));

            // 第 0 块尺寸匹配、第 1 块不匹配：校验阶段必须拒绝整份文件，已经读过
            // 元数据的第 0 块也不能被部分写入。
            auto target = make_moment_assembly({{0, 2, 2}, {1, 3, 3}}, 0);
            fill_sentinel(target, 77.0, 0);
            pipeline::AssemblyCheckpointCodec reader(target, 0, 0);
            EXPECT_FALSE(manager.restore(reader));

            for (auto &blk : target.blocks)
            {
                auto &state = blk.distributions.front().moment_state<2>().storage();
                EXPECT_EQ(state.current_index(), 0);
                for (int layer = 0; layer < 2; ++layer)
                {
                    MomentView2 view(state.state(layer));
                    for (Index n = 0; n < view.num_nodes(); ++n)
                    {
                        EXPECT_EQ(view.rho(n), 77.0);
                        EXPECT_EQ(view.u(n, 0), 77.0);
                        EXPECT_EQ(view.pi(n, 0), 77.0);
                    }
                }
                if (blk.flag_field)
                    for (Index i = 0; i < blk.flag_field->num_nodes(); ++i)
                        EXPECT_EQ(blk.flag_field->get_flag(i), NodeFlag::FLUID);
            }

            std::filesystem::remove_all(dir);
        }

        TEST(AssemblyCheckpoint, InconsistentMomentLayersAreRejected)
        {
            const std::string dir = make_temp_dir("ckpt_bad_layers");
            auto source = make_moment_assembly({{0, 2, 2}, {1, 2, 2}}, 1);
            // 块间层号不一致：即使字节和布局都没问题也必须拒绝。
            source.blocks[1].distributions.front().moment_state<2>().storage().set_current_index(0);

            io::CheckpointManager manager(dir, 0);
            pipeline::AssemblyCheckpointCodec writer(source, 21, 1);
            ASSERT_TRUE(manager.save(21, writer));

            auto target = make_moment_assembly({{0, 2, 2}, {1, 2, 2}}, 0);
            fill_sentinel(target, 88.0, 0);
            pipeline::AssemblyCheckpointCodec reader(target, 0, 0);
            EXPECT_FALSE(manager.restore(reader));
            for (auto &blk : target.blocks)
            {
                MomentView2 view(blk.distributions.front().moment_state<2>().storage().state(0));
                EXPECT_EQ(view.rho(0), 88.0);
                EXPECT_EQ(blk.distributions.front().moment_state<2>().storage().current_index(), 0);
            }
            std::filesystem::remove_all(dir);

            const std::string dir2 = make_temp_dir("ckpt_bad_parity");
            auto source2 = make_moment_assembly({{0, 2, 2}, {1, 2, 2}}, 1);
            io::CheckpointManager manager2(dir2, 0);
            // 文件头时钟层号与数据所在层号不同：恢复后会从错误的层继续推进。
            pipeline::AssemblyCheckpointCodec writer2(source2, 22, 0);
            ASSERT_TRUE(manager2.save(22, writer2));
            auto target2 = make_moment_assembly({{0, 2, 2}, {1, 2, 2}}, 0);
            fill_sentinel(target2, 99.0, 0);
            pipeline::AssemblyCheckpointCodec reader2(target2, 0, 0);
            EXPECT_FALSE(manager2.restore(reader2));
            for (auto &blk : target2.blocks)
            {
                MomentView2 view(blk.distributions.front().moment_state<2>().storage().state(0));
                EXPECT_EQ(view.rho(0), 99.0);
            }
            std::filesystem::remove_all(dir2);
        }

        namespace
        {

            SimulationAssembly make_simple_pdf_assembly(core::real_t base)
            {
                SimulationAssembly sim;
                sim.global_domain.Nx = 2;
                sim.global_domain.Ny = 1;
                sim.global_domain.Nz = 1;
                sim.blocks.emplace_back();
                auto &blk = sim.block();
                blk.nx = 2;
                blk.ny = 1;
                blk.nz = 1;
                auto &d = blk.add_fluid_distribution("f", LatticeTag::D2Q9, /*has_force=*/false,
                                                     /*has_macro=*/false);
                auto &pdfs = *d.pdf_storage();
                for (Index c = 0; c < pdfs.num_components(); ++c)
                    for (Index i = 0; i < pdfs.padded_nodes(); ++i)
                        pdfs.component(c)[i] = base + static_cast<core::real_t>(100.0 * c + i);
                blk.flag_field = std::make_shared<domain::FlagField>(blk.num_nodes());
                blk.flag_field->set_flag(0, NodeFlag::FLUID);
                blk.flag_field->set_flag(1, NodeFlag::SOLID_BOUNCE_BACK);
                return sim;
            }

            void write_version_one_file(const std::string &path, const SimulationAssembly &sim,
                                        Index step, int parity)
            {
                const auto &blk = sim.blocks.front();
                const auto &d = blk.distributions.front();
                const auto &pdfs = *d.pdf_storage();

                std::vector<char> body;
                append_value<std::uint64_t>(body, 0x00504B434C41434FULL);
                append_value<std::uint32_t>(body, 1);
                append_value<std::uint32_t>(body, sizeof(core::real_t));
                append_value<std::uint64_t>(body, step);
                append_value<std::int32_t>(body, parity);
                append_value<std::uint32_t>(body,
                                            static_cast<std::uint32_t>(blk.distributions.size()));
                append_value<std::uint64_t>(body, blk.nx);
                append_value<std::uint64_t>(body, blk.ny);
                append_value<std::uint64_t>(body, blk.nz);
                append_value<std::uint32_t>(body, 0);
                append_value<std::uint32_t>(body, 1);

                const std::string name = d.name;
                append_value<std::uint32_t>(body, static_cast<std::uint32_t>(name.size()));
                append_bytes(body, name.data(), name.size());
                append_value<std::uint32_t>(body, static_cast<std::uint32_t>(d.lattice_tag));
                append_value<std::uint8_t>(body, static_cast<std::uint8_t>(d.representation));
                append_value<std::uint8_t>(body, 0);
                append_value<std::uint8_t>(body, 0);
                append_value<std::uint8_t>(body, 0);
                append_value<std::uint8_t>(body, 0);
                append_value<std::uint32_t>(body, 0);
                append_value<std::uint64_t>(body, pdfs.num_nodes());
                append_value<std::uint64_t>(body, pdfs.padded_nodes());
                append_value<std::uint32_t>(body,
                                            static_cast<std::uint32_t>(pdfs.num_components()));
                for (Index c = 0; c < pdfs.num_components(); ++c)
                    append_bytes(body, pdfs.component(c),
                                 static_cast<std::size_t>(pdfs.padded_nodes()) *
                                     sizeof(core::real_t));

                const std::uint64_t n_flags = blk.flag_field->num_nodes();
                append_value<std::uint64_t>(body, n_flags);
                for (Index i = 0; i < n_flags; ++i)
                    append_value<std::uint8_t>(
                        body, static_cast<std::uint8_t>(blk.flag_field->get_flag(i)));
                append_value<std::uint64_t>(body, fnv1a_of(body));

                std::ofstream out(path, std::ios::binary | std::ios::trunc);
                ASSERT_TRUE(out.is_open());
                out.write(body.data(), static_cast<std::streamsize>(body.size()));
                ASSERT_TRUE(out.good());
            }

        } // namespace

        TEST(AssemblyCheckpoint, VersionOneSnapshotIsRejectedWithMigrationHint)
        {
            const std::string dir = make_temp_dir("ckpt_assembly_v1");
            std::filesystem::create_directories(dir);
            auto source = make_simple_pdf_assembly(1.0);
            io::CheckpointManager manager(dir, 0);
            const std::string path = manager.path_for(9);
            write_version_one_file(path, source, 9, 1);

            auto target = make_simple_pdf_assembly(50.0);
            pipeline::AssemblyCheckpointCodec reader(target, 0, 0);
            EXPECT_FALSE(manager.restore(reader));
            std::ifstream in(path, std::ios::binary);
            ASSERT_TRUE(in.is_open());
            try
            {
                reader.read(in);
                FAIL() << "legacy assembly checkpoint version must be rejected";
            }
            catch (const std::runtime_error &error)
            {
                const std::string message = error.what();
                EXPECT_NE(message.find("version 1"), std::string::npos);
                EXPECT_NE(message.find("single-buffer"), std::string::npos);
            }
            in.close();

            std::filesystem::remove_all(dir);
        }

        TEST(AssemblyCheckpoint, LegacyVersionRestoreFailsInsteadOfFallingBack)
        {
            const std::string dir = make_temp_dir("ckpt_legacy_restore");
            std::filesystem::create_directories(dir);
            auto source = make_assembly();
            io::CheckpointManager manager(dir, 0);
            pipeline::AssemblyCheckpointCodec writer(source, 5, 0);
            ASSERT_TRUE(manager.save(5, writer));
            const std::string path = manager.path_for(5);
            {
                std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
                ASSERT_TRUE(file.is_open());
                file.seekp(8, std::ios::beg);
                const std::uint32_t legacy_version = 4;
                file.write(reinterpret_cast<const char *>(&legacy_version), sizeof(legacy_version));
                ASSERT_TRUE(file.good());
            }

            auto target = make_assembly();
            CheckpointSpec spec;
            spec.directory = dir;
            pipeline::CheckpointSummary summary;
            EXPECT_THROW(pipeline::restore_checkpoint(target, spec, dir, summary),
                         std::runtime_error);

            std::filesystem::remove_all(dir);
        }

        TEST(AssemblyCheckpoint, RejectsGeometryMetadataMismatch)
        {
            const auto expect_rejected =
                [](const std::string &name, SimulationAssembly &source, SimulationAssembly &target)
            {
                const std::string dir = make_temp_dir(name);
                std::filesystem::create_directories(dir);
                io::CheckpointManager manager(dir, 0);
                pipeline::AssemblyCheckpointCodec writer(source, 3, 0);
                EXPECT_TRUE(manager.save(3, writer));
                pipeline::AssemblyCheckpointCodec reader(target, 0, 0);
                EXPECT_FALSE(manager.restore(reader));
                std::filesystem::remove_all(dir);
            };

            {
                auto source = make_assembly();
                source.global_domain.per_x = true;
                source.block().distributed = true;
                source.block().info.block =
                    domain::BlockDomain(0, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, true, false, false);
                auto target = make_assembly();
                expect_rejected("ckpt_geom_period", source, target);
            }
            {
                auto source = make_assembly();
                source.block().distributed = true;
                source.block().info.block =
                    domain::BlockDomain(0, 3, 2, 1, 1, 0, 0, 0, 0, 0, 0, false, false, false);
                auto target = make_assembly();
                expect_rejected("ckpt_geom_halo", source, target);
            }
            {
                auto source = make_assembly();
                source.block().distributed = true;
                source.block().info.block =
                    domain::BlockDomain(0, 3, 2, 1, 0, 0, 0, 1, 0, 0, 0, false, false, false);
                auto target = make_assembly();
                expect_rejected("ckpt_geom_offset", source, target);
            }
            {
                auto source = make_assembly();
                auto target = make_assembly();
                target.global_domain.Nx = 4;
                expect_rejected("ckpt_geom_global", source, target);
            }
        }

        namespace
        {

            struct MpiGuardScope
            {
                MpiGuardScope(int rank, int size)
                {
                    opencal::communication::MpiGuardTestAccess::set(rank, size, size > 1);
                }
                ~MpiGuardScope()
                {
                    opencal::communication::MpiGuardTestAccess::set(0, 1, false);
                }
                MpiGuardScope(const MpiGuardScope &) = delete;
                MpiGuardScope &operator=(const MpiGuardScope &) = delete;
            };

            void append_legacy_pdf_version_three(const std::string &path)
            {
                Fixture source;
                fill(source);
                const int live_parity = source.time_step.parity();
                std::vector<char> body;
                append_value<std::uint64_t>(body, 0x004C41434E45504FULL);
                append_value<std::uint32_t>(body, 3);
                append_value<std::uint64_t>(body, static_cast<std::uint64_t>(Fixture::N));
                append_value<std::uint32_t>(body, static_cast<std::uint32_t>(Lattice::Q));
                append_value<std::uint64_t>(body,
                                            static_cast<std::uint64_t>(source.time_step.step()));
                append_value<std::int32_t>(body, live_parity);
                append_value<std::uint8_t>(body, 0);
                append_value<std::uint8_t>(body, 0);
                const char padding[6] = {};
                append_bytes(body, padding, sizeof(padding));
                for (int field = 0; field < 6; ++field)
                    append_value<std::uint64_t>(body, 0);
                append_value<std::uint32_t>(body, 0);
                append_value<std::uint32_t>(body, 1);
                for (int q = 0; q < Lattice::Q; ++q)
                    for (core::Index i = 0; i < Fixture::N; ++i)
                        append_value<core::real_t>(body, source.pdfs.read(i, q, live_parity));
                for (core::Index i = 0; i < Fixture::N; ++i)
                    append_value<core::real_t>(body, source.macro.rho(i));
                for (core::Index i = 0; i < Fixture::N; ++i)
                    append_value<core::real_t>(body, source.macro.ux(i));
                for (core::Index i = 0; i < Fixture::N; ++i)
                    append_value<core::real_t>(body, source.macro.uy(i));
                for (core::Index i = 0; i < Fixture::N; ++i)
                    append_value<core::real_t>(body, source.macro.uz(i));
                for (core::Index i = 0; i < Fixture::N; ++i)
                    append_value<std::uint8_t>(body,
                                               static_cast<std::uint8_t>(source.flags.get_flag(i)));
                append_value<std::uint64_t>(body, 0xDEADBEEFCAFEBABEULL);

                std::ofstream out(path, std::ios::binary | std::ios::trunc);
                ASSERT_TRUE(out.is_open());
                out.write(body.data(), static_cast<std::streamsize>(body.size()));
                ASSERT_TRUE(out.good());
            }

            void write_legacy_pdf_version_five(const std::string &path,
                                               const SimulationAssembly &sim, core::Index step,
                                               int parity)
            {
                const auto &blk = sim.blocks.front();
                const auto &dist = blk.distributions.front();
                const auto &pdfs = *dist.pdf_storage();
                const auto &macro = *dist.macro_storage;
                const auto &global = sim.global_domain;
                const std::uint32_t periodic_mask =
                    (global.per_x ? 1u : 0u) | (global.per_y ? 2u : 0u) | (global.per_z ? 4u : 0u);

                std::vector<char> body;
                append_value<std::uint64_t>(body, 0x00504B434C41434FULL);
                append_value<std::uint32_t>(body, 5);
                append_value<std::uint32_t>(body, sizeof(core::real_t));
                append_value<std::uint64_t>(body, step);
                append_value<std::int32_t>(body, parity);
                append_value<std::uint32_t>(body, 1);
                append_value<std::uint32_t>(body, 0);
                append_value<std::uint32_t>(body, 1);
                append_value<std::uint64_t>(body, static_cast<std::uint64_t>(global.Nx));
                append_value<std::uint64_t>(body, static_cast<std::uint64_t>(global.Ny));
                append_value<std::uint64_t>(body, static_cast<std::uint64_t>(global.Nz));
                append_value<std::uint32_t>(body, periodic_mask);
                for (int axis = 0; axis < 3; ++axis)
                    append_value<core::real_t>(body, global.domain_min[axis]);
                for (int axis = 0; axis < 3; ++axis)
                    append_value<core::real_t>(body, global.dx[axis]);

                append_value<std::uint32_t>(body, static_cast<std::uint32_t>(blk.block_id()));
                const domain::BlockDomain block_domain = blk.domain();
                append_value<std::uint64_t>(body, static_cast<std::uint64_t>(block_domain.off_x()));
                append_value<std::uint64_t>(body, static_cast<std::uint64_t>(block_domain.off_y()));
                append_value<std::uint64_t>(body, static_cast<std::uint64_t>(block_domain.off_z()));
                append_value<std::uint32_t>(body,
                                            static_cast<std::uint32_t>(block_domain.halo_x()));
                append_value<std::uint32_t>(body,
                                            static_cast<std::uint32_t>(block_domain.halo_y()));
                append_value<std::uint32_t>(body,
                                            static_cast<std::uint32_t>(block_domain.halo_z()));
                append_value<std::uint32_t>(body, static_cast<std::uint32_t>(block_domain.level()));
                append_value<std::uint32_t>(body, (block_domain.per_x() ? 1u : 0u) |
                                                      (block_domain.per_y() ? 2u : 0u) |
                                                      (block_domain.per_z() ? 4u : 0u));
                append_value<std::uint64_t>(body, static_cast<std::uint64_t>(blk.nx));
                append_value<std::uint64_t>(body, static_cast<std::uint64_t>(blk.ny));
                append_value<std::uint64_t>(body, static_cast<std::uint64_t>(blk.nz));
                append_value<std::uint32_t>(body, 1);

                append_value<std::uint32_t>(body, static_cast<std::uint32_t>(dist.name.size()));
                append_bytes(body, dist.name.data(), dist.name.size());
                append_value<std::uint32_t>(body, static_cast<std::uint32_t>(dist.lattice_tag));
                append_value<std::uint8_t>(body, static_cast<std::uint8_t>(dist.representation));
                append_value<std::uint8_t>(body, 1);
                append_value<std::uint8_t>(body, 0);
                append_value<std::uint8_t>(body, 0);
                append_value<std::uint8_t>(body, 0);
                append_value<std::uint32_t>(body, 0);
                append_value<std::uint64_t>(body, static_cast<std::uint64_t>(pdfs.num_nodes()));
                append_value<std::uint64_t>(body, static_cast<std::uint64_t>(pdfs.padded_nodes()));
                append_value<std::uint32_t>(body,
                                            static_cast<std::uint32_t>(pdfs.num_components()));
                for (Index c = 0; c < pdfs.num_components(); ++c)
                    append_bytes(body, pdfs.component(c),
                                 static_cast<std::size_t>(pdfs.padded_nodes()) *
                                     sizeof(core::real_t));
                for (Index c = 0; c < macro.num_components(); ++c)
                    append_bytes(body, macro.component(c),
                                 static_cast<std::size_t>(macro.padded_nodes()) *
                                     sizeof(core::real_t));
                const Index flag_count = blk.flag_field ? blk.flag_field->num_nodes() : 0;
                append_value<std::uint64_t>(body, static_cast<std::uint64_t>(flag_count));
                if (flag_count > 0)
                    append_bytes(body, blk.flag_field->data(),
                                 static_cast<std::size_t>(flag_count));
                append_value<std::uint64_t>(body, crc64_of(body));

                std::ofstream out(path, std::ios::binary | std::ios::trunc);
                ASSERT_TRUE(out.is_open());
                out.write(body.data(), static_cast<std::streamsize>(body.size()));
                ASSERT_TRUE(out.good());
            }

            void fill_fixture_sentinel(Fixture &fixture, core::real_t value)
            {
                for (core::Index i = 0; i < Fixture::N; ++i)
                {
                    for (int q = 0; q < Lattice::Q; ++q)
                        for (int parity = 0; parity < 2; ++parity)
                            fixture.pdfs.f(i, q, parity) = value;
                    fixture.macro.rho(i) = value;
                    fixture.macro.ux(i) = value;
                    fixture.macro.uy(i) = value;
                    fixture.macro.uz(i) = value;
                    fixture.flags.set_flag(i, NodeFlag::FLUID);
                }
                fixture.time_step = pipeline::TimeStepManager{};
                fixture.time_step.advance();
                fixture.time_step.advance();
                fixture.time_step.advance();
            }

            void expect_fixture_sentinel(const Fixture &fixture, core::real_t value,
                                         core::Index step, int parity)
            {
                for (core::Index i = 0; i < Fixture::N; ++i)
                {
                    for (int q = 0; q < Lattice::Q; ++q)
                        for (int layer = 0; layer < 2; ++layer)
                            EXPECT_EQ(fixture.pdfs.f(i, q, layer), value);
                    EXPECT_EQ(fixture.macro.rho(i), value);
                    EXPECT_EQ(fixture.macro.ux(i), value);
                    EXPECT_EQ(fixture.macro.uy(i), value);
                    EXPECT_EQ(fixture.macro.uz(i), value);
                    EXPECT_EQ(fixture.flags.get_flag(i), NodeFlag::FLUID);
                }
                EXPECT_EQ(fixture.time_step.step(), step);
                EXPECT_EQ(fixture.time_step.parity(), parity);
            }

            std::vector<char> read_file_bytes(const std::string &path)
            {
                std::ifstream in(path, std::ios::binary);
                return std::vector<char>(std::istreambuf_iterator<char>(in),
                                         std::istreambuf_iterator<char>());
            }

            void write_file_bytes(const std::string &path, const std::vector<char> &bytes)
            {
                std::ofstream out(path, std::ios::binary | std::ios::trunc);
                ASSERT_TRUE(out.is_open());
                out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
                ASSERT_TRUE(out.good());
            }

        } // namespace

        TEST(CheckpointCodec, PdfVersionThreeFileIsReadable)
        {
            const std::string dir = make_temp_dir("ckpt_pdf_v3");
            std::filesystem::create_directories(dir);
            io::CheckpointManager manager(dir, 0);
            const std::string path = manager.path_for(5);
            append_legacy_pdf_version_three(path);

            Fixture target;
            clear(target);
            io::PdfCheckpointCodec<Lattice> reader(target.pdfs, target.macro, target.flags,
                                                   target.time_step);
            ASSERT_TRUE(manager.restore(reader));
            EXPECT_EQ(target.time_step.step(), 5u);
            EXPECT_EQ(target.time_step.parity(), 1);
            for (core::Index i = 0; i < Fixture::N; ++i)
            {
                for (int q = 0; q < Lattice::Q; ++q)
                    expect_close(target.pdfs.read(i, q, 1), 1000.0 + 100.0 * q + i + 0.5);
                expect_close(target.macro.rho(i), 1.0 + 0.1 * i);
                EXPECT_EQ(target.flags.get_flag(i),
                          (i % 2 == 0) ? NodeFlag::FLUID : NodeFlag::SOLID_BOUNCE_BACK);
            }
            std::filesystem::remove_all(dir);
        }

        TEST(CheckpointCodec, CorruptCurrentAndLegacyFilesLeaveStateUntouched)
        {
            const std::string dir = make_temp_dir("ckpt_pdf_atomic");
            std::filesystem::create_directories(dir);
            io::CheckpointManager manager(dir, 0);
            const std::string path = manager.path_for(5);
            constexpr core::real_t kSentinel = core::real_t(-9.5);
            constexpr core::Index kStep = 3;
            constexpr int kParity = 1;

            // Current format: corrupt payload and trailer, then truncate.
            {
                Fixture source;
                fill(source);
                io::PdfCheckpointCodec<Lattice> writer(source.pdfs, source.macro, source.flags,
                                                       source.time_step);
                ASSERT_TRUE(manager.save(source.time_step.step(), writer));
                const std::vector<char> body = read_file_bytes(path);

                auto tampered = body;
                tampered[tampered.size() / 2] ^= 0x01;
                write_file_bytes(path, tampered);

                Fixture target;
                fill_fixture_sentinel(target, kSentinel);
                io::PdfCheckpointCodec<Lattice> reader(target.pdfs, target.macro, target.flags,
                                                       target.time_step);
                EXPECT_FALSE(manager.restore(reader));
                expect_fixture_sentinel(target, kSentinel, kStep, kParity);

                write_file_bytes(path,
                                 std::vector<char>(body.begin(), body.begin() + body.size() / 2));
                EXPECT_FALSE(manager.restore(reader));
                expect_fixture_sentinel(target, kSentinel, kStep, kParity);
            }

            // Legacy version three: corrupt the trailing sentinel after the payload.
            {
                append_legacy_pdf_version_three(path);
                std::vector<char> body = read_file_bytes(path);
                body.back() ^= 0x01;
                write_file_bytes(path, body);

                Fixture target;
                fill_fixture_sentinel(target, kSentinel);
                io::PdfCheckpointCodec<Lattice> reader(target.pdfs, target.macro, target.flags,
                                                       target.time_step);
                EXPECT_FALSE(manager.restore(reader));
                expect_fixture_sentinel(target, kSentinel, kStep, kParity);

                write_file_bytes(path,
                                 std::vector<char>(body.begin(), body.begin() + body.size() / 2));
                EXPECT_FALSE(manager.restore(reader));
                expect_fixture_sentinel(target, kSentinel, kStep, kParity);
            }

            std::filesystem::remove_all(dir);
        }

        TEST(AssemblyCheckpoint, PdfRoundTripBitwise)
        {
            const std::string dir = make_temp_dir("ckpt_pdf_assembly_roundtrip");
            auto source = make_assembly();
            auto target = make_assembly();
            fill_pdf_sentinel(target, -7.5);

            io::CheckpointManager manager(dir, 0);
            pipeline::AssemblyCheckpointCodec writer(source, 17, 1);
            ASSERT_TRUE(manager.save(17, writer));
            pipeline::AssemblyCheckpointCodec reader(target, 0, 0);
            ASSERT_TRUE(manager.restore(reader));
            EXPECT_EQ(reader.summary().step, static_cast<Index>(17));
            EXPECT_EQ(reader.summary().parity, 1);

            const auto &source_dist = source.blocks.front().distributions.front();
            const auto &target_dist = target.blocks.front().distributions.front();
            const auto &source_pdfs = *source_dist.pdf_storage();
            const auto &target_pdfs = *target_dist.pdf_storage();
            for (Index c = 0; c < source_pdfs.num_components(); ++c)
                for (Index i = 0; i < source_pdfs.padded_nodes(); ++i)
                    EXPECT_EQ(target_pdfs.component(c)[i], source_pdfs.component(c)[i]);
            const auto &source_macro = *source_dist.macro_storage;
            const auto &target_macro = *target_dist.macro_storage;
            for (Index c = 0; c < source_macro.num_components(); ++c)
                for (Index i = 0; i < source_macro.padded_nodes(); ++i)
                    EXPECT_EQ(target_macro.component(c)[i], source_macro.component(c)[i]);
            for (Index i = 0; i < source.blocks.front().flag_field->num_nodes(); ++i)
                EXPECT_EQ(target.blocks.front().flag_field->get_flag(i),
                          source.blocks.front().flag_field->get_flag(i));
            std::filesystem::remove_all(dir);
        }

        TEST(AssemblyCheckpoint, LegacyVersionFivePdfFileIsReadable)
        {
            const std::string dir = make_temp_dir("ckpt_assembly_v5_read");
            std::filesystem::create_directories(dir);
            auto source = make_assembly();
            io::CheckpointManager manager(dir, 0);
            const std::string path = manager.path_for(23);
            write_legacy_pdf_version_five(path, source, 23, 1);

            auto target = make_assembly();
            fill_pdf_sentinel(target, -3.25);
            pipeline::AssemblyCheckpointCodec reader(target, 0, 0);
            ASSERT_TRUE(manager.restore(reader));
            EXPECT_EQ(reader.summary().step, static_cast<Index>(23));
            EXPECT_EQ(reader.summary().parity, 1);
            const auto &source_pdfs = *source.blocks.front().distributions.front().pdf_storage();
            const auto &target_pdfs = *target.blocks.front().distributions.front().pdf_storage();
            for (Index c = 0; c < source_pdfs.num_components(); ++c)
                for (Index i = 0; i < source_pdfs.padded_nodes(); ++i)
                    EXPECT_EQ(target_pdfs.component(c)[i], source_pdfs.component(c)[i]);
            const auto &source_macro = *source.blocks.front().distributions.front().macro_storage;
            const auto &target_macro = *target.blocks.front().distributions.front().macro_storage;
            for (Index c = 0; c < source_macro.num_components(); ++c)
                for (Index i = 0; i < source_macro.padded_nodes(); ++i)
                    EXPECT_EQ(target_macro.component(c)[i], source_macro.component(c)[i]);
            for (Index i = 0; i < source.blocks.front().flag_field->num_nodes(); ++i)
                EXPECT_EQ(target.blocks.front().flag_field->get_flag(i),
                          source.blocks.front().flag_field->get_flag(i));
            std::filesystem::remove_all(dir);
        }

        TEST(AssemblyCheckpoint, RankCountChangeRestoresBitwise)
        {
            const std::string dir = make_temp_dir("ckpt_rank_count_change");
            std::filesystem::create_directories(dir);
            auto source = make_assembly();
            {
                MpiGuardScope scope(0, 2);
                io::CheckpointManager manager(dir, 0);
                pipeline::AssemblyCheckpointCodec writer(source, 31, 0);
                ASSERT_TRUE(manager.save(31, writer));
            }
            auto target = make_assembly();
            fill_pdf_sentinel(target, -11.0);
            {
                MpiGuardScope scope(0, 4);
                io::CheckpointManager manager(dir, 0);
                pipeline::AssemblyCheckpointCodec reader(target, 0, 0);
                ASSERT_TRUE(manager.restore(reader));
                EXPECT_EQ(reader.summary().step, static_cast<Index>(31));
            }
            const auto &source_pdfs = *source.blocks.front().distributions.front().pdf_storage();
            const auto &target_pdfs = *target.blocks.front().distributions.front().pdf_storage();
            for (Index c = 0; c < source_pdfs.num_components(); ++c)
                for (Index i = 0; i < source_pdfs.padded_nodes(); ++i)
                    EXPECT_EQ(target_pdfs.component(c)[i], source_pdfs.component(c)[i]);
            std::filesystem::remove_all(dir);
        }

    } // namespace
} // namespace opencal
