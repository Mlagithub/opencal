#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/pipeline/pdf/halo_pack_cpu.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <gtest/gtest.h>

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

    } // namespace
} // namespace opencal
