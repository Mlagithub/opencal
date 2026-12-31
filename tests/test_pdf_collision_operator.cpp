#include <OpenCAL/backend/pdf_streaming.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/lattice/D2Q5.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/grid_classifier.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/dynamics/collision/pdf/bgk_collision.hpp>
#include <OpenCAL/dynamics/composed_collision.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_bgk.hpp>
#include <OpenCAL/dynamics/pdf_collision_operator.hpp>
#include <OpenCAL/interfaces/ICollisionOperator.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/representation/pdf/state.hpp>
#include <OpenCAL/representation/pdf/streaming.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace opencal
{
    namespace
    {

        using Lattice = core::lattice::D2Q9;
        using PdfView = opencal::representation::pdf::PdfView<Lattice>;
        using Context = dynamics::PdfCollisionContext<Lattice>;
        using Collision = dynamics::ComposedCollision<Lattice, dynamics::BgkCollision<Lattice>>;

        // The batch operator is the only implementation of the collision interface on
        // the PDF path; a compile-time check pins that contract.
        static_assert(std::is_base_of_v<core::ICollisionOperator<PdfView, Context>,
                                        dynamics::PdfCollisionOperator<Lattice, Collision>>);

        struct CountingOperator final : core::ICollisionOperator<PdfView, Context>
        {
            int calls = 0;
            core::Index nodes = 0;
            int parity = -1;
            std::uint64_t mask = 0x5u;

            void relax(PdfView, core::span<const core::Index> batch,
                       const Context &context) override
            {
                ++calls;
                nodes = batch.size();
                parity = context.parity;
            }

            std::uint64_t last_error_mask() const override
            {
                return mask;
            }
        };

        TEST(PdfCollisionOperator, SchemeUsesInjectedOperator)
        {
            const core::Index n = 8;
            domain::FieldStorage pdf_storage(n, Lattice::Q);
            domain::FieldStorage macro_storage(n, 4);
            PdfView pdfs(pdf_storage, 4, 2, 1);
            opencal::representation::pdf::MacroView macro(macro_storage, 4, 2, 1);

            scheme::PullEngine<Lattice> pull(
                pdfs, std::make_unique<dynamics::PdfCollisionOperator<Lattice, Collision>>(
                          macro, Collision(1.9)));

            auto op = std::make_unique<CountingOperator>();
            auto *raw = op.get();
            pull.set_collision_operator(std::move(op));

            const std::vector<core::Index> batch{0, 1, 2};
            pull.collide_and_stream_batch(batch, 1);

            EXPECT_EQ(raw->calls, 1);
            EXPECT_EQ(raw->nodes, 3u);
            EXPECT_EQ(raw->parity, 1);
            EXPECT_EQ(pull.last_error_mask(), 0x5u);
            EXPECT_FALSE(pull.step_completed());

            // 一个 step 会跑 inner、outer 两批：批次之间是累计，后一批不能抹掉
            // 前一批发现的失败。清零只发生在每步开始时。
            raw->mask = 0x2u;
            pull.collide_and_stream_batch(batch, 0);
            EXPECT_EQ(pull.last_error_mask(), 0x7u);
            raw->mask = 0x4u;
            pull.collide_and_stream_batch(batch, 0);
            EXPECT_EQ(pull.last_error_mask(), 0x7u);

            pull.reset_error_mask();
            EXPECT_TRUE(pull.step_completed());

            raw->mask = 0u;
            pull.execute_nodes(batch, core::StepContext{0, 0});
            EXPECT_TRUE(pull.step_completed());
            EXPECT_THROW(pull.execute(StepStage::Reconstruct, core::StepContext{0, 0}),
                         std::invalid_argument);
            const core::StepContext tiled{1, 3, 0, core::TileRange{1, 3}};
            pull.execute_nodes(batch, tiled);
            EXPECT_EQ(raw->nodes, 2u);
            EXPECT_EQ(raw->parity, 1);
        }

        TEST(PdfCollisionOperator, TraversalOrderKeepsCollisionBitwiseIdentical)
        {
            using Lattice3 = core::lattice::D3Q19;
            using PdfView3 = opencal::representation::pdf::PdfView<Lattice3>;
            using MacroView3 = opencal::representation::pdf::MacroView;
            using Collision3 =
                dynamics::ComposedCollision<Lattice3, dynamics::BgkCollision<Lattice3>>;
            using Operator3 = dynamics::PdfCollisionOperator<Lattice3, Collision3>;

            opencal::GridSpec spec;
            spec.Nx = 20;
            spec.Ny = 12;
            spec.Nz = 6;
            const domain::BlockDomain block(0, 20, 12, 6, 0, 0, 0, 0, 0, 0, 0, false, false, false);
            domain::FlagField flags(block.total_nodes());
            const domain::GridGeometry grid(block.nx(), block.ny(), block.nz());
            for (core::Index z = 2; z < 4; ++z)
                for (core::Index y = 4; y < 8; ++y)
                    for (core::Index x = 8; x < 12; ++x)
                        flags.set_flag(grid.flat_index(core::LatticeIndex{static_cast<int>(x),
                                                                          static_cast<int>(y),
                                                                          static_cast<int>(z)}),
                                       opencal::NodeFlag::SOLID_BOUNCE_BACK);

            const domain::GridClassifier::Result classified =
                domain::GridClassifier::classify_points(block, flags, spec);
            domain::GridClassifier::Result row_major = classified;
            domain::GridClassifier::Result morton_tile = classified;
            domain::GridClassifier::build_inner_outer<Lattice3>(
                row_major, block.nx(), block.ny(), block.nz(),
                domain::NodeTraversalOrder::RowMajor);
            domain::GridClassifier::build_inner_outer<Lattice3>(
                morton_tile, block.nx(), block.ny(), block.nz(),
                domain::NodeTraversalOrder::MortonTile);
            domain::GridClassifier::build_links<Lattice3>(row_major, block, spec);
            domain::GridClassifier::build_links<Lattice3>(morton_tile, block, spec);

            auto to_vector = [](core::span<const core::Index> nodes)
            { return std::vector<core::Index>(nodes.begin(), nodes.end()); };
            ASSERT_FALSE(row_major.index_lists.inner_nodes().empty());
            ASSERT_FALSE(row_major.index_lists.outer_nodes().empty());
            EXPECT_NE(to_vector(row_major.index_lists.inner_nodes()),
                      to_vector(morton_tile.index_lists.inner_nodes()));
            EXPECT_NE(to_vector(row_major.index_lists.outer_nodes()),
                      to_vector(morton_tile.index_lists.outer_nodes()));

            const core::Index total = block.total_nodes();
            domain::FieldStorage pdf_storage_row(total, Lattice3::Q);
            domain::FieldStorage macro_storage_row(total, 4);
            domain::FieldStorage pdf_storage_morton(total, Lattice3::Q);
            domain::FieldStorage macro_storage_morton(total, 4);
            PdfView3 pdf_row(pdf_storage_row, block.nx(), block.ny(), block.nz());
            PdfView3 pdf_morton(pdf_storage_morton, block.nx(), block.ny(), block.nz());
            MacroView3 macro_row(macro_storage_row, block.nx(), block.ny(), block.nz());
            MacroView3 macro_morton(macro_storage_morton, block.nx(), block.ny(), block.nz());

            for (core::Index idx = 0; idx < total; ++idx)
            {
                const core::LatticeIndex cell = grid.coords(idx);
                const core::real_t rho =
                    1.0 + 0.02 * std::sin(0.3 * cell.x + 0.2 * cell.y + 0.1 * cell.z);
                core::Vector<core::real_t, Lattice3::D> velocity;
                velocity[0] = 0.02 * std::sin(0.11 * cell.y + 0.07 * cell.z);
                velocity[1] = 0.015 * std::cos(0.13 * cell.x);
                velocity[2] = 0.01 * std::sin(0.09 * cell.x + 0.05 * cell.y);
                for (int q = 0; q < Lattice3::Q; ++q)
                {
                    const core::real_t equilibrium =
                        dynamics::compute_feq<Lattice3>(q, rho, velocity);
                    const core::real_t perturbation =
                        1e-3 * static_cast<core::real_t>(static_cast<int>((idx + q) % 7) - 3);
                    for (PdfView3 *view : {&pdf_row, &pdf_morton})
                    {
                        view->write(idx, q, 0) = equilibrium + perturbation;
                    }
                }
            }

            auto collide =
                [&](PdfView3 &pdf, MacroView3 &macro, const domain::GridClassifier::Result &result)
            {
                opencal::representation::pdf::stream_pdf_in_place<Lattice3>(pdf, 0,
                                                                            result.link_table);
                Operator3 op(macro, Collision3(1.8));
                dynamics::PdfCollisionContext<Lattice3> context;
                context.parity = 0;
                context.backend = BackendKind::CpuSerial;
                context.flag_field = &result.flag_field;
                op.relax(pdf, result.index_lists.inner_nodes(), context);
                op.relax(pdf, result.index_lists.outer_nodes(), context);
            };
            collide(pdf_row, macro_row, row_major);
            collide(pdf_morton, macro_morton, morton_tile);

            const std::size_t pdf_bytes = total * Lattice3::Q * sizeof(core::real_t);
            EXPECT_EQ(std::memcmp(pdf_storage_row.data(), pdf_storage_morton.data(), pdf_bytes), 0);
            const std::size_t macro_bytes = total * 4 * sizeof(core::real_t);
            EXPECT_EQ(
                std::memcmp(macro_storage_row.data(), macro_storage_morton.data(), macro_bytes), 0);
        }

        TEST(ThermalBgkOperator, UniformTemperatureStaysUniform)
        {
            using TL = core::lattice::D2Q5;
            using ThermalView = opencal::representation::pdf::PdfView<TL>;
            using ThermalDynamics = scheme::PullEngine<TL>;

            static_assert(std::is_base_of_v<core::IStepScheme, ThermalDynamics>);

            const core::Index nx = 2, ny = 2, n = nx * ny;
            domain::FieldStorage g_storage(n, TL::Q);
            domain::FieldStorage t_storage(n, 1);
            domain::FieldStorage macro_storage(n, 4);
            ThermalView g(g_storage, nx, ny, 1);
            opencal::representation::pdf::ScalarView temperature(t_storage, nx, ny, 1);
            opencal::representation::pdf::MacroView macro(macro_storage, nx, ny, 1);

            core::Vector<core::real_t, TL::D> u_zero{};
            for (core::Index idx = 0; idx < n; ++idx)
            {
                macro.ux(idx) = 0.0;
                macro.uy(idx) = 0.0;
                for (int q = 0; q < TL::Q; ++q)
                {
                    const core::real_t geq = dynamics::thermal::compute_geq<TL>(q, 1.0, u_zero);
                    g.write(idx, q, 0) = geq;
                }
            }

            ThermalDynamics dyn(g, std::make_unique<dynamics::thermal::ThermalBgkOperator<TL>>(
                                       temperature, macro, 1.0));
            const domain::BlockDomain block(0, nx, ny, 1, 0, 0, 0, 0, 0, 0, 0, false, false, false);
            domain::FlagField flags(block.total_nodes());
            opencal::GridSpec spec;
            spec.Nx = nx;
            spec.Ny = ny;
            spec.Nz = 1;
            auto classified = domain::GridClassifier::classify_points(block, flags, spec);
            domain::GridClassifier::build_inner_outer<TL>(classified, nx, ny, 1);
            domain::GridClassifier::build_links<TL>(classified, block, spec);
            dyn.set_link_table(&classified.link_table);
            EXPECT_EQ(dyn.schedule().size(), 1u);

            dyn.stream(0, PdfStreamPhase::RemainingEdges);
            const std::vector<core::Index> all{0, 1, 2, 3};
            dyn.collide_and_stream_batch(all, 0);

            for (core::Index idx = 0; idx < n; ++idx)
                EXPECT_NEAR(temperature(idx), 1.0, 1e-12);
        }

        TEST(PdfStorage, SingleBufferAllocatesOneSlotPerDirection)
        {
            auto check = [](LatticeTag tag, int q)
            {
                constexpr core::Index nx = 4, ny = 3, nz = 2;
                const core::Index n = nx * ny * nz;
                SimulationAssembly sim;
                sim.blocks.emplace_back();
                auto &blk = sim.block();
                blk.nx = nx;
                blk.ny = ny;
                blk.nz = nz;
                auto &dist =
                    blk.add_fluid_distribution("f", tag, /*has_force=*/false, /*has_macro=*/true);
                auto &storage = *dist.pdf_storage();
                EXPECT_EQ(storage.num_nodes(), n);
                EXPECT_EQ(storage.num_components(), q);
                EXPECT_EQ(storage.padded_nodes(), ((n + 31u) / 32u) * 32u);
                EXPECT_EQ(storage.padded_nodes() * storage.num_components(),
                          (((n + 31u) / 32u) * 32u) * q);
                EXPECT_EQ(dist.state->num_components(), q);
                EXPECT_EQ(dist.pdf_storage()->num_components(), q);
            };
            check(LatticeTag::D2Q9, core::lattice::D2Q9::Q);
            check(LatticeTag::D3Q19, core::lattice::D3Q19::Q);
            check(LatticeTag::D3Q27, core::lattice::D3Q27::Q);
        }

        template <typename L>
        void check_stream_moves_values(core::Index nx, core::Index ny, core::Index nz, bool per_z)
        {
            const core::Index n = nx * ny * nz;
            domain::FieldStorage storage(n, L::Q);
            opencal::representation::pdf::PdfView<L> pdfs(storage, nx, ny, nz, /*per_x=*/true,
                                                          /*per_y=*/true, per_z);
            std::vector<core::real_t> old(static_cast<std::size_t>(n) * L::Q);
            for (core::Index x = 0; x < n; ++x)
                for (int q = 0; q < L::Q; ++q)
                {
                    const core::real_t value = 1000.0 * q + x + 0.25;
                    pdfs.write(x, q, 0) = value;
                    old[static_cast<std::size_t>(x) * L::Q + q] = value;
                }

            const domain::BlockDomain block(0, nx, ny, nz, 0, 0, 0, 0, 0, 0, 0, true, true, per_z);
            domain::FlagField flags(block.total_nodes());
            opencal::GridSpec spec;
            spec.Nx = nx;
            spec.Ny = ny;
            spec.Nz = nz;
            spec.per_x = true;
            spec.per_y = true;
            spec.per_z = per_z;
            auto classified = domain::GridClassifier::classify_points(block, flags, spec);
            domain::GridClassifier::build_inner_outer<L>(classified, nx, ny, nz);
            domain::GridClassifier::build_links<L>(classified, block, spec);
            opencal::representation::pdf::stream_pdf_in_place<L>(pdfs, 0, classified.link_table);

            const domain::GridGeometry geometry(nx, ny, nz, true, true, per_z);
            for (core::Index x = 0; x < n; ++x)
                for (int q = 0; q < L::Q; ++q)
                {
                    const auto neighbor = geometry.neighbor_index<L>(x, L::opp[q]);
                    ASSERT_TRUE(neighbor.has_value());
                    EXPECT_DOUBLE_EQ(pdfs.read(x, q, 1),
                                     old[static_cast<std::size_t>(*neighbor) * L::Q + q]);
                }
        }

        TEST(PdfStreaming, MovesValuesIntoNextParitySlots)
        {
            check_stream_moves_values<core::lattice::D2Q9>(4, 3, 1, false);
            check_stream_moves_values<core::lattice::D3Q19>(3, 3, 3, true);
            check_stream_moves_values<core::lattice::D3Q27>(3, 3, 3, true);
        }

        TEST(PdfStreaming, TwoPhasePartitionMatchesFullPassAndPreservesOuterState)
        {
            using L = core::lattice::D3Q19;
            constexpr core::Index nx = 10, ny = 8, nz = 6;
            const domain::BlockDomain block(0, nx, ny, nz, 0, 0, 0, 0, 0, 0, 0, false, false,
                                            false);
            domain::FlagField flags(block.total_nodes());
            opencal::GridSpec spec;
            spec.Nx = nx;
            spec.Ny = ny;
            spec.Nz = nz;
            domain::GridClassifier::Result classified =
                domain::GridClassifier::classify_points(block, flags, spec);
            domain::GridClassifier::build_inner_outer<L>(classified, nx, ny, nz);
            domain::GridClassifier::build_links<L>(classified, block, spec);

            const auto partition = opencal::representation::pdf::make_stream_partition<L>(
                classified.index_lists, nx, ny, nz);
            ASSERT_FALSE(partition.deep_inner_nodes.empty());
            ASSERT_FALSE(partition.late_nodes.empty());
            EXPECT_EQ(partition.deep_inner_nodes.size() + partition.late_nodes.size(),
                      classified.index_lists.fluid().size());

            const core::Index total = block.total_nodes();
            domain::FieldStorage full_storage(total, L::Q);
            domain::FieldStorage split_storage(total, L::Q);
            opencal::representation::pdf::PdfView<L> full_view(full_storage, nx, ny, nz);
            opencal::representation::pdf::PdfView<L> split_view(split_storage, nx, ny, nz);
            for (core::Index node = 0; node < total; ++node)
                for (int q = 0; q < L::Q; ++q)
                {
                    const core::real_t value = 1000.0 * q + node + 0.25;
                    full_view.write(node, q, 0) = value;
                    split_view.write(node, q, 0) = value;
                }
            std::vector<core::real_t> before(
                split_storage.data(), split_storage.data() + split_storage.num_components() *
                                                                 split_storage.padded_nodes());

            opencal::representation::pdf::stream_pdf_in_place<L>(full_view, 0,
                                                                 classified.link_table);

            opencal::representation::pdf::stream_pdf_in_place<L>(
                split_view, 0, classified.link_table, &partition, PdfStreamPhase::InnerEdges);
            for (core::Index node = 0; node < total; ++node)
            {
                if (partition.is_inner_node(node))
                    continue;
                for (int slot = 0; slot < L::Q; ++slot)
                    EXPECT_DOUBLE_EQ(split_storage.data()[slot * total + node],
                                     before[static_cast<std::size_t>(slot) * total + node]);
            }
            opencal::representation::pdf::stream_pdf_in_place<L>(
                split_view, 0, classified.link_table, &partition, PdfStreamPhase::RemainingEdges);

            const std::size_t bytes = static_cast<std::size_t>(total) * L::Q * sizeof(core::real_t);
            EXPECT_EQ(std::memcmp(full_storage.data(), split_storage.data(), bytes), 0);
        }

        template <typename L>
        void check_parallel_stream_matches_serial(core::Index nx, core::Index ny, core::Index nz,
                                                  bool per_x, bool per_y, bool per_z)
        {
            const domain::BlockDomain block(0, nx, ny, nz, 0, 0, 0, 0, 0, 0, 0, per_x, per_y,
                                            per_z);
            const core::Index total = block.total_nodes();
            const domain::GridGeometry grid(nx, ny, nz);
            domain::FlagField flags(total);
            for (core::Index node = 0; node < total; ++node)
            {
                const core::LatticeIndex cell = grid.coords(node);
                const bool solid = cell.x == nx / 2 && cell.y == ny / 2;
                flags.set_flag(node, solid ? NodeFlag::SOLID_BOUNCE_BACK : NodeFlag::FLUID);
            }

            opencal::GridSpec spec;
            spec.Nx = nx;
            spec.Ny = ny;
            spec.Nz = nz;
            spec.per_x = per_x;
            spec.per_y = per_y;
            spec.per_z = per_z;
            domain::GridClassifier::Result classified =
                domain::GridClassifier::classify_points(block, flags, spec);
            domain::GridClassifier::build_inner_outer<L>(classified, nx, ny, nz);
            domain::GridClassifier::build_links<L>(classified, block, spec);
            const auto partition = opencal::representation::pdf::make_stream_partition<L>(
                classified.index_lists, nx, ny, nz);

            const std::size_t bytes = static_cast<std::size_t>(total) * L::Q * sizeof(core::real_t);
            for (int parity = 0; parity < 2; ++parity)
            {
                domain::FieldStorage reference(total, L::Q);
                domain::FieldStorage parallel(total, L::Q);
                opencal::representation::pdf::PdfView<L> reference_view(reference, nx, ny, nz,
                                                                        per_x, per_y, per_z);
                opencal::representation::pdf::PdfView<L> parallel_view(parallel, nx, ny, nz, per_x,
                                                                       per_y, per_z);
                for (core::Index node = 0; node < total; ++node)
                    for (int q = 0; q < L::Q; ++q)
                    {
                        const core::real_t value = 1000.0 * q + node + 0.25;
                        reference_view.write(node, q, parity) = value;
                        parallel_view.write(node, q, parity) = value;
                    }

                opencal::representation::pdf::stream_pdf_in_place<L>(reference_view, parity,
                                                                     classified.link_table);
                backend::stream_pdf_in_place<L>(parallel_view, parity, classified.link_table,
                                                &partition, PdfStreamPhase::InnerEdges,
                                                BackendKind::CpuOmp);
                backend::stream_pdf_in_place<L>(parallel_view, parity, classified.link_table,
                                                &partition, PdfStreamPhase::RemainingEdges,
                                                BackendKind::CpuOmp);

                ASSERT_EQ(std::memcmp(reference.data(), parallel.data(), bytes), 0)
                    << "parallel streaming differs from the serial full pass (nx=" << nx
                    << " ny=" << ny << " nz=" << nz << " parity=" << parity << ")";
            }
        }

        TEST(PdfStreaming, ParallelPhasesMatchSerialFullPass)
        {
            check_parallel_stream_matches_serial<core::lattice::D2Q9>(6, 5, 1, true, true, false);
            check_parallel_stream_matches_serial<core::lattice::D2Q9>(6, 5, 1, true, false, false);
            check_parallel_stream_matches_serial<core::lattice::D3Q19>(5, 5, 5, true, true, true);
            check_parallel_stream_matches_serial<core::lattice::D3Q19>(5, 5, 5, false, true, false);
            check_parallel_stream_matches_serial<core::lattice::D3Q27>(4, 4, 4, true, true, true);
        }

        template <typename L> void check_contiguous_bgk_matches_scalar(core::Index count)
        {
            const core::real_t omega = core::real_t(1.4);
            domain::FieldStorage simd_storage(count, L::Q);
            domain::FieldStorage scalar_storage(count, L::Q);
            domain::FieldStorage simd_macro_storage(count, 4);
            domain::FieldStorage scalar_macro_storage(count, 4);

            opencal::representation::pdf::PdfView<L> simd_pdf(simd_storage, count, 1, 1);
            opencal::representation::pdf::PdfView<L> scalar_pdf(scalar_storage, count, 1, 1);
            opencal::representation::pdf::MacroView simd_macro(simd_macro_storage, count, 1, 1);
            opencal::representation::pdf::MacroView scalar_macro(scalar_macro_storage, count, 1, 1);

            for (core::Index idx = 0; idx < count; ++idx)
            {
                for (int q = 0; q < L::Q; ++q)
                {
                    const core::real_t base =
                        L::w_at(q) * (core::real_t(1.0) + core::real_t(0.01) * (idx % 7) +
                                      core::real_t(0.002) * (q % 5));
                    simd_pdf.write(idx, q, 1) = base;
                    scalar_pdf.write(idx, q, 1) = base;
                }
            }

            std::uint64_t simd_mask = 0;
            std::uint64_t scalar_mask = 0;
            dynamics::relaxation::bgk_collapse_contiguous_run<L>(simd_pdf, simd_macro, 0, count, 1,
                                                                 omega, simd_mask);
            dynamics::relaxation::bgk_collapse_contiguous_scalar<L>(scalar_pdf, scalar_macro, 0,
                                                                    count, 1, omega, scalar_mask);

            EXPECT_EQ(simd_mask, scalar_mask);
            EXPECT_EQ(std::memcmp(simd_storage.data(), scalar_storage.data(),
                                  count * L::Q * sizeof(core::real_t)),
                      0);
            EXPECT_EQ(std::memcmp(simd_macro_storage.data(), scalar_macro_storage.data(),
                                  count * 4 * sizeof(core::real_t)),
                      0);
        }

        TEST(PdfCollisionOperator, ContiguousBgkSimdMatchesScalarBitwise)
        {
            check_contiguous_bgk_matches_scalar<core::lattice::D2Q9>(19);
            check_contiguous_bgk_matches_scalar<core::lattice::D3Q19>(21);
            check_contiguous_bgk_matches_scalar<core::lattice::D3Q27>(17);

            using L = core::lattice::D2Q9;
            constexpr core::Index count = 9;
            domain::FieldStorage storage(count, L::Q);
            domain::FieldStorage macro_storage(count, 4);
            opencal::representation::pdf::PdfView<L> pdf(storage, count, 1, 1);
            opencal::representation::pdf::MacroView macro(macro_storage, count, 1, 1);
            for (core::Index idx = 0; idx < count; ++idx)
                for (int q = 0; q < L::Q; ++q)
                    pdf.write(idx, q, 1) = L::w_at(q);
            pdf.write(2, 0, 1) = core::real_t(-5.0);
            std::uint64_t mask = 0;
            dynamics::relaxation::bgk_collapse_contiguous_run<L>(pdf, macro, 0, count, 1,
                                                                 core::real_t(1.5), mask);
            EXPECT_NE(mask & core::kStabilityBitNegativeDensity, 0u);
        }

        TEST(PdfStreaming, BrickFusedInnerMatchesReferenceBitwise)
        {
            using L = core::lattice::D3Q19;
            constexpr core::Index nx = 12;
            constexpr core::Index ny = 10;
            constexpr core::Index nz = 8;
            const core::Index total = nx * ny * nz;
            opencal::GridSpec spec;
            spec.Nx = nx;
            spec.Ny = ny;
            spec.Nz = nz;
            spec.per_x = true;
            spec.per_y = true;
            spec.per_z = true;

            const domain::BlockDomain block(0, nx, ny, nz, 0, 0, 0, 0, 0, 0, 0, true, true, true);
            domain::FlagField flags(total);
            for (core::Index node = 0; node < total; ++node)
                flags.set_flag(node, NodeFlag::FLUID);
            auto classified = domain::GridClassifier::classify_points(block, flags, spec);
            domain::GridClassifier::build_inner_outer<L>(classified, nx, ny, nz);
            domain::GridClassifier::build_links<L>(classified, block, spec);
            const auto partition = opencal::representation::pdf::make_stream_partition<L>(
                classified.index_lists, nx, ny, nz);
            ASSERT_FALSE(partition.full_deep_bricks.empty());

            domain::FieldStorage reference(total, L::Q);
            domain::FieldStorage bricked(total, L::Q);
            opencal::representation::pdf::PdfView<L> ref_view(reference, nx, ny, nz, true, true,
                                                              true);
            opencal::representation::pdf::PdfView<L> brk_view(bricked, nx, ny, nz, true, true,
                                                              true);
            for (core::Index node = 0; node < total; ++node)
                for (int q = 0; q < L::Q; ++q)
                {
                    const core::real_t value = 1000.0 * q + node + 0.125;
                    ref_view.write(node, q, 0) = value;
                    brk_view.write(node, q, 0) = value;
                }

            opencal::representation::pdf::stream_pdf_in_place<L>(ref_view, 0,
                                                                 classified.link_table);
            backend::stream_pdf_inner_cross_brick<L>(brk_view, 0, classified.link_table, partition,
                                                     BackendKind::CpuOmp);
            for (const auto &brick : partition.full_deep_bricks)
                opencal::representation::pdf::stream_pdf_brick_internal<L>(brk_view, 0, brick);
            backend::stream_pdf_in_place<L>(brk_view, 0, classified.link_table, &partition,
                                            PdfStreamPhase::RemainingEdges, BackendKind::CpuOmp);

            EXPECT_EQ(
                std::memcmp(reference.data(), bricked.data(), total * L::Q * sizeof(core::real_t)),
                0);
        }

    } // namespace
} // namespace opencal
