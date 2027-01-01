#include "checkpoint_test_helpers.hpp"

namespace opencal
{
    namespace
    {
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

    } // namespace

    namespace
    {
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
                for (Index i = 0; i < source_pdfs.num_nodes(); ++i)
                    EXPECT_EQ(target_pdfs.component(c)[i], source_pdfs.component(c)[i]);
            const auto &source_macro = *source_dist.macro_storage;
            const auto &target_macro = *target_dist.macro_storage;
            for (Index c = 0; c < source_macro.num_components(); ++c)
                for (Index i = 0; i < source_macro.num_nodes(); ++i)
                    EXPECT_EQ(target_macro.component(c)[i], source_macro.component(c)[i]);
            for (Index i = 0; i < source.blocks.front().flag_field->num_nodes(); ++i)
                EXPECT_EQ(target.blocks.front().flag_field->get_flag(i),
                          source.blocks.front().flag_field->get_flag(i));
            std::filesystem::remove_all(dir);
        }

        namespace state_test
        {
            struct MemoryByteSource final : io::StateSource
            {
                explicit MemoryByteSource(const std::vector<char> &input) : bytes(input)
                {
                }

                const std::vector<char> &bytes;
                std::size_t pos = 0;

                void read(void *data, std::size_t size) override
                {
                    if (pos + size > bytes.size())
                        throw std::runtime_error("truncated test buffer");
                    std::memcpy(data, bytes.data() + pos, size);
                    pos += size;
                }
                void skip(std::size_t size) override
                {
                    if (pos + size > bytes.size())
                        throw std::runtime_error("truncated test buffer");
                    pos += size;
                }
            };

            struct VectorByteSink final : io::StateSink
            {
                explicit VectorByteSink(std::vector<char> &output) : bytes(output)
                {
                }

                std::vector<char> &bytes;

                void write(const void *data, std::size_t size) override
                {
                    const auto *first = static_cast<const char *>(data);
                    bytes.insert(bytes.end(), first, first + size);
                }
            };

            /// 只改写快照头部声明的 rank/rank_count 并重算尾校验和；用于验证
            ///「换 rank 数恢复」不依赖伪造全局 MPI 状态。
            void rewrite_rank_count(const std::string &path, std::uint32_t rank,
                                    std::uint32_t rank_count)
            {
                std::ifstream in(path, std::ios::binary);
                ASSERT_TRUE(in.is_open());
                std::vector<char> bytes{std::istreambuf_iterator<char>(in),
                                        std::istreambuf_iterator<char>()};
                MemoryByteSource source{bytes};
                io::StateHeader header = io::read_state_header(source);
                const std::size_t header_len = source.pos;
                ASSERT_GE(bytes.size(), header_len + sizeof(std::uint64_t));

                header.rank = rank;
                header.rank_count = rank_count;
                std::vector<char> out;
                VectorByteSink sink{out};
                io::write_state_header(sink, header);
                out.insert(out.end(), bytes.begin() + static_cast<std::ptrdiff_t>(header_len),
                           bytes.end() - static_cast<std::ptrdiff_t>(sizeof(std::uint64_t)));
                io::Checksum checksum;
                checksum.update(out.data(), out.size());
                const std::uint64_t value = checksum.value();
                const auto *raw = reinterpret_cast<const char *>(&value);
                out.insert(out.end(), raw, raw + sizeof(value));

                std::ofstream file(path, std::ios::binary | std::ios::trunc);
                ASSERT_TRUE(file.is_open());
                file.write(out.data(), static_cast<std::streamsize>(out.size()));
                ASSERT_TRUE(file.good());
            }
        } // namespace state_test

        TEST(AssemblyCheckpoint, RankCountChangeRestoresBitwise)
        {
            const std::string dir = make_temp_dir("ckpt_rank_count_change");
            std::filesystem::create_directories(dir);
            auto source = make_assembly();
            io::CheckpointManager manager(dir, 0);
            pipeline::AssemblyCheckpointCodec writer(source, 31, 0);
            ASSERT_TRUE(manager.save(31, writer));
            const std::string path = manager.path_for(31);

            for (std::uint32_t rank_count : {2u, 4u})
            {
                state_test::rewrite_rank_count(path, 0, rank_count);
                auto target = make_assembly();
                fill_pdf_sentinel(target, -11.0);
                pipeline::AssemblyCheckpointCodec reader(target, 0, 0);
                ASSERT_TRUE(manager.restore_from(path, reader));
                EXPECT_EQ(reader.summary().step, static_cast<Index>(31));
                const auto &source_pdfs =
                    *source.blocks.front().distributions.front().pdf_storage();
                const auto &target_pdfs =
                    *target.blocks.front().distributions.front().pdf_storage();
                for (Index c = 0; c < source_pdfs.num_components(); ++c)
                    for (Index i = 0; i < source_pdfs.num_nodes(); ++i)
                        EXPECT_EQ(target_pdfs.component(c)[i], source_pdfs.component(c)[i]);
            }
            std::filesystem::remove_all(dir);
        }

    } // namespace
} // namespace opencal
