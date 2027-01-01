#pragma once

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
#include <OpenCAL/assembly/simulation_assembly.hpp>
#include "temp_dir.hpp"

#include <OpenCAL/core/time_step_manager.hpp>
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
            // 唯一路径（不建目录）：发布函数自身负责目录语义，且并行构建不冲突。
            return opencal::test_support::make_unique_path("ckpt_" + name).string();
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




        namespace
        {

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






    } // namespace
} // namespace opencal
