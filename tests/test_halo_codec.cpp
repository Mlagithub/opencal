#include <OpenCAL/communication/level_meta_codec.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/pipeline/pdf/halo_pack_cpu.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace opencal
{
    namespace
    {

        using Lattice = core::lattice::D2Q9;
        using Distribution = SimulationAssembly::Distribution;

        /// Two independent distributions are needed because a codec binds to the
        /// state it was built for; sharing one would make pack and unpack alias.
        SimulationAssembly make_assembly()
        {
            SimulationAssembly sim;
            sim.blocks.emplace_back();
            sim.block().nx = 4;
            sim.block().ny = 1;
            sim.block().nz = 1;
            return sim;
        }

        Distribution &add_pdf(SimulationAssembly &sim)
        {
            return sim.block().add_fluid_distribution("f", LatticeTag::D2Q9,
                                                      /*has_force=*/false, /*has_macro=*/true);
        }

        TEST(HaloCodec, FullPdfRoundTrip)
        {
            auto sim = make_assembly();
            auto &dist = add_pdf(sim);
            auto &view = dist.pdf_view<Lattice>();

            for (core::Index n = 0; n < 4; ++n)
                for (int q = 0; q < Lattice::Q; ++q)
                    view.write(n, q, 0) = 100.0 * n + q;

            pipeline::pdf::FullPdfPack strategy;
            auto codec = strategy.make_codec(dist);
            ASSERT_TRUE(codec != nullptr);
            EXPECT_EQ(codec->payload_size(), static_cast<core::Index>(Lattice::Q));

            const std::vector<core::Index> send{1, 3};
            std::vector<core::real_t> buffer(send.size() * Lattice::Q);
            codec->pack(core::span<const core::Index>(send.data(), send.size()), buffer.data(), 0);

            for (std::size_t i = 0; i < send.size(); ++i)
                for (int q = 0; q < Lattice::Q; ++q)
                    EXPECT_DOUBLE_EQ(buffer[q * send.size() + i], 100.0 * send[i] + q);

            // Perturb so unpack cannot pass by leaving stale data in place.
            for (auto &v : buffer)
                v += 1.0;

            const std::vector<core::Index> recv{0, 2};
            codec->unpack(core::span<const core::Index>(recv.data(), recv.size()), buffer.data(),
                          1);

            for (std::size_t i = 0; i < recv.size(); ++i)
            {
                core::real_t rho = 0;
                for (int q = 0; q < Lattice::Q; ++q)
                {
                    const core::real_t expected = 100.0 * send[i] + q + 1.0;
                    EXPECT_DOUBLE_EQ(view.f(recv[i], q, 1), expected);
                    rho += expected;
                }
                ASSERT_TRUE(dist.macro_view.has_value());
                EXPECT_DOUBLE_EQ(dist.macro_view->rho(recv[i]), rho);
            }
        }

        TEST(HaloCodec, MacroscopicRoundTripReconstructsEquilibrium)
        {
            auto sim = make_assembly();
            auto &dist = add_pdf(sim);
            auto &view = dist.pdf_view<Lattice>();
            ASSERT_TRUE(dist.macro_view.has_value());

            const std::vector<core::Index> send{0, 2};
            const core::real_t rho = 1.2;
            const core::real_t ux = 0.1;
            const core::real_t uy = -0.05;
            for (auto n : send)
            {
                dist.macro_view->rho(n) = rho;
                dist.macro_view->ux(n) = ux;
                dist.macro_view->uy(n) = uy;
            }

            pipeline::pdf::MacroscopicPack strategy;
            auto codec = strategy.make_codec(dist);
            ASSERT_TRUE(codec != nullptr);
            EXPECT_EQ(codec->payload_size(), 3u);

            std::vector<core::real_t> buffer(send.size() * 3);
            codec->pack(core::span<const core::Index>(send.data(), send.size()), buffer.data(), 0);

            for (std::size_t i = 0; i < send.size(); ++i)
            {
                EXPECT_DOUBLE_EQ(buffer[0 * send.size() + i], rho);
                EXPECT_DOUBLE_EQ(buffer[1 * send.size() + i], ux);
                EXPECT_DOUBLE_EQ(buffer[2 * send.size() + i], uy);
            }

            const std::vector<core::Index> recv{1, 3};
            codec->unpack(core::span<const core::Index>(recv.data(), recv.size()), buffer.data(),
                          0);

            const core::Vector<core::real_t, Lattice::D> u{ux, uy};
            for (auto n : recv)
                for (int q = 0; q < Lattice::Q; ++q)
                    EXPECT_DOUBLE_EQ(view.f(n, q, 0), dynamics::compute_feq<Lattice>(q, rho, u));
        }

        TEST(HaloCodec, MacroscopicRejectsDistributionWithoutMacro)
        {
            auto sim = make_assembly();
            auto &dist = sim.block().add_fluid_distribution("f", LatticeTag::D2Q9,
                                                            /*has_force=*/false,
                                                            /*has_macro=*/false);
            pipeline::pdf::MacroscopicPack strategy;
            EXPECT_THROW(strategy.make_codec(dist), std::invalid_argument);
        }

        namespace
        {
            std::vector<char> wrap_frame(const std::vector<char> &frame)
            {
                std::vector<char> out;
                const std::uint64_t size = static_cast<std::uint64_t>(frame.size());
                const char *size_bytes = reinterpret_cast<const char *>(&size);
                out.insert(out.end(), size_bytes, size_bytes + sizeof(size));
                out.insert(out.end(), frame.begin(), frame.end());
                return out;
            }
        } // namespace

        TEST(LevelMetaCodec, RoundTripsAndSortsCanonically)
        {
            communication::LevelBlockMeta fine;
            fine.level = 1;
            fine.block_id = 10;
            fine.local_index = 2;
            fine.domain = domain::BlockDomain(10, 8, 8, 1, 1, 1, 0, 4, 4, 0, 1, true, false, false);
            fine.solid = {0, 1, 0};

            communication::LevelBlockMeta coarse_b;
            coarse_b.level = 0;
            coarse_b.block_id = 5;
            coarse_b.local_index = 1;
            coarse_b.domain =
                domain::BlockDomain(5, 4, 4, 1, 1, 1, 0, 0, 0, 0, 0, false, true, false);

            communication::LevelBlockMeta coarse_a;
            coarse_a.level = 0;
            coarse_a.block_id = 2;
            coarse_a.local_index = 0;
            coarse_a.domain =
                domain::BlockDomain(2, 4, 4, 1, 1, 1, 0, 0, 0, 0, 0, false, false, false);

            const std::vector<char> frame =
                communication::serialize_level_meta_frame({fine, coarse_b, coarse_a});
            const std::vector<communication::LevelBlockMeta> parsed =
                communication::parse_level_meta_frames(wrap_frame(frame), "Test");

            ASSERT_EQ(parsed.size(), 3u);
            EXPECT_EQ(parsed[0].level, 0);
            EXPECT_EQ(parsed[0].block_id, 2u);
            EXPECT_EQ(parsed[1].level, 0);
            EXPECT_EQ(parsed[1].block_id, 5u);
            EXPECT_EQ(parsed[2].level, 1);
            EXPECT_EQ(parsed[2].block_id, 10u);
            EXPECT_EQ(parsed[2].solid, fine.solid);
            EXPECT_TRUE(parsed[2].domain.per_x());
            EXPECT_FALSE(parsed[2].domain.per_y());
        }

        TEST(LevelMetaCodec, RejectsCorruptFrames)
        {
            const std::vector<char> valid = communication::serialize_level_meta_frame({});

            // Bad magic
            std::vector<char> bad_magic = valid;
            const std::uint32_t wrong_magic = 0xDEADBEEFu;
            std::memcpy(bad_magic.data(), &wrong_magic, sizeof(wrong_magic));
            EXPECT_THROW(communication::parse_level_meta_frames(wrap_frame(bad_magic), "Test"),
                         std::runtime_error);

            // Unsupported version
            std::vector<char> bad_version = valid;
            const std::uint32_t wrong_version = 99u;
            std::memcpy(bad_version.data() + sizeof(std::uint32_t), &wrong_version,
                        sizeof(wrong_version));
            EXPECT_THROW(communication::parse_level_meta_frames(wrap_frame(bad_version), "Test"),
                         std::runtime_error);

            // Oversized block count
            std::vector<char> bad_count = valid;
            const std::uint32_t huge_count = communication::kMaxLevelMetaBlocks + 1u;
            std::memcpy(bad_count.data() + 2 * sizeof(std::uint32_t), &huge_count,
                        sizeof(huge_count));
            EXPECT_THROW(communication::parse_level_meta_frames(wrap_frame(bad_count), "Test"),
                         std::runtime_error);

            // Trailing bytes
            std::vector<char> trailing = valid;
            trailing.push_back(0x42);
            EXPECT_THROW(communication::parse_level_meta_frames(wrap_frame(trailing), "Test"),
                         std::runtime_error);

            // Truncated frame payload
            std::vector<char> truncated = wrap_frame(valid);
            truncated.pop_back();
            EXPECT_THROW(communication::parse_level_meta_frames(truncated, "Test"),
                         std::runtime_error);
        }

    } // namespace
} // namespace opencal
