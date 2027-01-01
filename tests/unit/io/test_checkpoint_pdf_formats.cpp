#include "checkpoint_test_helpers.hpp"

namespace opencal
{
    namespace
    {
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

    } // namespace

    namespace
    {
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
                for (Index i = 0; i < source_pdfs.num_nodes(); ++i)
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

    } // namespace
} // namespace opencal
