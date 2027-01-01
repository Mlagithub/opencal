#include "checkpoint_test_helpers.hpp"

namespace opencal
{
    namespace
    {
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

    } // namespace
} // namespace opencal
