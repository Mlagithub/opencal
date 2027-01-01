#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/representation/pdf/streaming.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

#include <configweave/configweave.h>
#include <paramweave/parameter.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef OPENCAL_ENABLE_MPI
#include <OpenCAL/communication/mpi_environment.hpp>
#endif

#ifdef OPENCAL_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

#ifdef _WIN32
#include <process.h>
#define OPENCAL_SINGLE_BUFFER_TEST_GETPID _getpid
#else
#include <unistd.h>
#define OPENCAL_SINGLE_BUFFER_TEST_GETPID getpid
#endif

namespace opencal::communication
{
    /// 单测改写本进程的 rank 观测量，使单进程也能走多块分解路径。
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

        namespace fs = std::filesystem;

        class ParsedYaml
        {
          public:
            ParsedYaml(std::string tag, const std::string &yaml)
                : path_(
                      fs::temp_directory_path() /
                      ("opencal_single_buffer_" + std::move(tag) + "_" +
                       std::to_string(OPENCAL_SINGLE_BUFFER_TEST_GETPID()) + "_" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                       ".yaml"))
            {
                std::ofstream out(path_, std::ios::binary | std::ios::trunc);
                out << yaml;
                out.close();
                params_.load(path_.string());
            }

            ~ParsedYaml()
            {
                std::error_code error;
                fs::remove(path_, error);
            }

            ParsedYaml(const ParsedYaml &) = delete;
            ParsedYaml &operator=(const ParsedYaml &) = delete;

            cfg::View view() const
            {
                return params_.view();
            }

          private:
            fs::path path_;
            paramweave::Parameter params_;
        };

        std::string make_config(const std::string &traversal_order)
        {
            std::string yaml = R"YAML(
Domain:
  Resolution: 10
  Size: [1.0, 1.0, 1.0]
  Periodic: ["x", "y", "z"]

Physics:
  Model: "IsothermalFlow"
  Re: 100.0
  L0: 1.0
  LatticeVelocity: 0.05
  BodyForce: [1.0e-5, 0.0, 0.0]

InitialCondition:
  type: "TaylorGreenVortex"
  u0: 0.05

Execution:
  MaxSteps: 1
  Backend: "CpuSerial"
  InnerOuterTraversalOrder: "@@ORDER@@"
  Convergence:
    Enabled: false
  Observers: []

Zones: []
)YAML";
            const std::string placeholder = "@@ORDER@@";
            yaml.replace(yaml.find(placeholder), placeholder.size(), traversal_order);
            return yaml;
        }

        fs::path make_output_dir(const std::string &tag)
        {
            const fs::path dir =
                fs::temp_directory_path() /
                ("opencal_single_buffer_out_" + tag + "_" +
                 std::to_string(OPENCAL_SINGLE_BUFFER_TEST_GETPID()) + "_" +
                 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            fs::remove_all(dir);
            return dir;
        }

#ifdef OPENCAL_ENABLE_MPI
        namespace communication = opencal::communication;

        const communication::MpiGuard &ensure_mpi()
        {
            static communication::MpiEnvironment environment;
            return communication::MpiGuard::instance();
        }

        struct ForcedMpiEnabled
        {
            ForcedMpiEnabled(int rank, int size)
            {
                communication::MpiGuardTestAccess::set(rank, size, true);
            }
            ~ForcedMpiEnabled()
            {
                communication::MpiGuardTestAccess::set(0, 1, false);
            }
            ForcedMpiEnabled(const ForcedMpiEnabled &) = delete;
            ForcedMpiEnabled &operator=(const ForcedMpiEnabled &) = delete;
        };

        std::string make_mixed_size_config(const std::string &backend, int blocks_x)
        {
            std::string yaml = R"YAML(
Domain:
  Resolution: 7
  Size: [1.0, 1.0, 1.0]
  Periodic: ["x", "y", "z"]
  Decomposition:
    Blocks: [@@BLOCKS@@, 1, 1]

Physics:
  Model: "IsothermalFlow"
  Re: 100.0
  L0: 1.0
  LatticeVelocity: 0.05

InitialCondition:
  type: "TaylorGreenVortex"
  u0: 0.05

Execution:
  MaxSteps: 3
  Backend: "@@BACKEND@@"
  Convergence:
    Enabled: false
  Observers: []

Zones: []
)YAML";
            const std::string blocks_placeholder = "@@BLOCKS@@";
            yaml.replace(yaml.find(blocks_placeholder), blocks_placeholder.size(),
                         std::to_string(blocks_x));
            const std::string backend_placeholder = "@@BACKEND@@";
            yaml.replace(yaml.find(backend_placeholder), backend_placeholder.size(), backend);
            return yaml;
        }

        struct PdfInnerDiff
        {
            std::size_t mismatches = 0;
            double max_abs = 0.0;
        };

        PdfInnerDiff compare_pdf_inner(SimulationAssembly &mixed, SimulationAssembly &single,
                                       core::Index nx, core::Index ny, core::Index nz)
        {
            using Lattice = core::lattice::D3Q19;
            const domain::GridGeometry global_geometry(nx, ny, nz, true, true, true);
            auto &reference = single.blocks.front().distributions.front().pdf_view<Lattice>();
            const int parity = single.scheme->current_parity();
            PdfInnerDiff diff;
            for (auto &block : mixed.blocks)
            {
                const domain::BlockDomain block_domain = block.domain();
                const domain::GridGeometry local_geometry(block_domain.nx(), block_domain.ny(),
                                                          block_domain.nz());
                const domain::BlockGeometry geometry(block_domain, global_geometry);
                auto &pdf = block.distributions.front().pdf_view<Lattice>();
                for (core::Index iz = block_domain.inner_z_begin(); iz < block_domain.inner_z_end();
                     ++iz)
                    for (core::Index iy = block_domain.inner_y_begin();
                         iy < block_domain.inner_y_end(); ++iy)
                        for (core::Index ix = block_domain.inner_x_begin();
                             ix < block_domain.inner_x_end(); ++ix)
                        {
                            const core::Index node = local_geometry.flat_index(core::LatticeIndex{
                                static_cast<int>(ix), static_cast<int>(iy), static_cast<int>(iz)});
                            const core::LatticeIndex global_cell =
                                geometry.to_global(local_geometry.coords(node));
                            if (global_cell.x < 0 || global_cell.x >= static_cast<int>(nx) ||
                                global_cell.y < 0 || global_cell.y >= static_cast<int>(ny) ||
                                global_cell.z < 0 || global_cell.z >= static_cast<int>(nz))
                                continue;
                            const core::Index ref_index =
                                static_cast<core::Index>(global_cell.x) +
                                nx * (static_cast<core::Index>(global_cell.y) +
                                      ny * static_cast<core::Index>(global_cell.z));
                            for (int q = 0; q < Lattice::Q; ++q)
                            {
                                const core::real_t lhs = pdf.read(node, q, parity);
                                const core::real_t rhs = reference.read(ref_index, q, parity);
                                if (lhs != rhs)
                                    ++diff.mismatches;
                                const double delta =
                                    std::fabs(static_cast<double>(lhs) - static_cast<double>(rhs));
                                if (delta > diff.max_abs)
                                    diff.max_abs = delta;
                            }
                        }
            }
            return diff;
        }
#endif

        TEST(PdfSingleBufferPipeline, InnerCollisionSweepsRunBeforeEndHalo)
        {
            const ParsedYaml yaml("stage", make_config("RowMajor"));
            const fs::path output_dir = make_output_dir("stage");

            auto sim = Simulation::init(yaml.view(), "single_buffer_stage", output_dir.string());
            auto &assembly = sim.assembly();
            auto *pdf_scheme = dynamic_cast<scheme::PdfScheme *>(assembly.scheme.get());
            ASSERT_NE(pdf_scheme, nullptr);

            const auto &inner_sweeps = pdf_scheme->sweeps_for(SweepPhase::InnerCollision);
            const auto &outer_sweeps = pdf_scheme->sweeps_for(SweepPhase::OuterCollision);
            ASSERT_FALSE(inner_sweeps.empty());
            ASSERT_FALSE(outer_sweeps.empty());

            bool has_stream_inner = false;
            bool has_inner_collision = false;
            for (const auto &sweep : inner_sweeps)
            {
                if (sweep.label.find("stream_inner") != std::string::npos)
                    has_stream_inner = true;
                if (sweep.label.find(":inner") != std::string::npos)
                    has_inner_collision = true;
            }
            EXPECT_TRUE(has_stream_inner);
            EXPECT_TRUE(has_inner_collision);

            bool has_stream_outer = false;
            bool has_outer_collision = false;
            for (const auto &sweep : outer_sweeps)
            {
                if (sweep.label.find("stream_outer") != std::string::npos)
                    has_stream_outer = true;
                if (sweep.label.find(":outer") != std::string::npos)
                    has_outer_collision = true;
            }
            EXPECT_TRUE(has_stream_outer);
            EXPECT_TRUE(has_outer_collision);

            ASSERT_FALSE(assembly.blocks.empty());
            auto &block = assembly.blocks.front();
            ASSERT_TRUE(block.index_lists != nullptr);
            const auto partition = representation::pdf::make_stream_partition<core::lattice::D3Q19>(
                *block.index_lists, block.nx, block.ny, block.nz);
            ASSERT_FALSE(partition.deep_inner_nodes.empty());
            ASSERT_FALSE(partition.late_nodes.empty());

            const core::Index deep_inner = partition.deep_inner_nodes.front();
            auto &macro = *block.distributions.front().macro_view;
            const core::real_t before_ux = macro.ux(deep_inner);
            const core::real_t before_rho = macro.rho(deep_inner);

            bool begin_seen = false;
            bool end_seen = false;
            bool inner_collided_before_end = false;
            pdf_scheme->set_halo_exchange([&](int /*parity*/) { begin_seen = true; },
                                          [&]()
                                          {
                                              end_seen = true;
                                              inner_collided_before_end =
                                                  macro.ux(deep_inner) != before_ux ||
                                                  macro.rho(deep_inner) != before_rho;
                                          });

            ASSERT_EQ(sim.run_to(1), RunStatus::Completed);
            EXPECT_TRUE(begin_seen);
            EXPECT_TRUE(end_seen);
            EXPECT_TRUE(inner_collided_before_end);

            std::error_code error;
            fs::remove_all(output_dir, error);
        }

        TEST(PdfSingleBufferPipeline, MortonTileConfigEntryChangesTraversalOrder)
        {
            const ParsedYaml row_yaml("row", make_config("RowMajor"));
            const ParsedYaml morton_yaml("morton", make_config("MortonTile"));
            const fs::path row_dir = make_output_dir("row");
            const fs::path morton_dir = make_output_dir("morton");

            auto row_sim = Simulation::init(row_yaml.view(), "single_buffer_row", row_dir.string());
            auto morton_sim =
                Simulation::init(morton_yaml.view(), "single_buffer_morton", morton_dir.string());

            auto inner_vector = [](const SimulationAssembly &assembly)
            {
                const auto nodes = assembly.blocks.front().index_lists->inner_nodes();
                return std::vector<core::Index>(nodes.begin(), nodes.end());
            };
            const std::vector<core::Index> row_inner = inner_vector(row_sim.assembly());
            const std::vector<core::Index> morton_inner = inner_vector(morton_sim.assembly());
            ASSERT_FALSE(row_inner.empty());
            EXPECT_NE(row_inner, morton_inner);

            std::vector<core::Index> row_sorted = row_inner;
            std::vector<core::Index> morton_sorted = morton_inner;
            std::sort(row_sorted.begin(), row_sorted.end());
            std::sort(morton_sorted.begin(), morton_sorted.end());
            EXPECT_EQ(row_sorted, morton_sorted);

            std::error_code error;
            fs::remove_all(row_dir, error);
            fs::remove_all(morton_dir, error);
        }

        TEST(PdfSingleBufferPipeline, InvalidTraversalOrderIsRejected)
        {
            EXPECT_THROW((ParsedYaml("bad_order", make_config("BogusOrder"))), std::exception);
        }

#ifdef OPENCAL_ENABLE_CUDA
        TEST(PdfSingleBufferPipeline, GpuInnerCollisionSweepsRunBeforeEndHalo)
        {
            int device_count = 0;
            if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
                GTEST_SKIP() << "no CUDA device is available";

            std::string yaml_text = make_config("RowMajor");
            const std::string backend_old = "Backend: \"CpuSerial\"";
            const std::string backend_new = "Backend: \"Cuda\"";
            const auto backend_pos = yaml_text.find(backend_old);
            ASSERT_NE(backend_pos, std::string::npos);
            yaml_text.replace(backend_pos, backend_old.size(), backend_new);
            const ParsedYaml yaml("gpu_stage", yaml_text);
            const fs::path output_dir = make_output_dir("gpu_stage");

            // This case covers the legacy two-phase pipeline ordering; the
            // default 1-pass fused AA kernel has no inner/outer split.
#ifdef _WIN32
            _putenv_s("OPENCAL_GPU_FUSED_AA", "0");
#else
            setenv("OPENCAL_GPU_FUSED_AA", "0", 1);
#endif
            auto sim =
                Simulation::init(yaml.view(), "single_buffer_gpu_stage", output_dir.string());
#ifdef _WIN32
            _putenv_s("OPENCAL_GPU_FUSED_AA", "");
#else
            unsetenv("OPENCAL_GPU_FUSED_AA");
#endif
            auto &assembly = sim.assembly();
            auto *pdf_scheme = dynamic_cast<scheme::PdfScheme *>(assembly.scheme.get());
            ASSERT_NE(pdf_scheme, nullptr);

            // 单缓冲 AA：内点边先原位流式、再内点碰撞，两者都排在 EndHalo 之前。
            // 流式扫部必须排在碰撞扫部之前，否则碰撞读到的是未流式的槽位。
            int stream_inner_pos = -1;
            int inner_collision_pos = -1;
            const auto &inner_sweeps = pdf_scheme->sweeps_for(SweepPhase::InnerCollision);
            for (std::size_t i = 0; i < inner_sweeps.size(); ++i)
            {
                if (inner_sweeps[i].label.find("gpu_stream_inner") != std::string::npos &&
                    stream_inner_pos < 0)
                    stream_inner_pos = static_cast<int>(i);
                if (inner_sweeps[i].label.find("gpu_collision") != std::string::npos &&
                    inner_collision_pos < 0)
                    inner_collision_pos = static_cast<int>(i);
            }
            EXPECT_GE(stream_inner_pos, 0);
            EXPECT_GT(inner_collision_pos, stream_inner_pos);

            ASSERT_FALSE(assembly.blocks.empty());
            auto &block = assembly.blocks.front();
            const auto partition = representation::pdf::make_stream_partition<core::lattice::D3Q19>(
                *block.index_lists, block.nx, block.ny, block.nz);
            ASSERT_FALSE(partition.deep_inner_nodes.empty());
            const core::Index deep_inner = partition.deep_inner_nodes.front();
            auto &macro = *block.distributions.front().macro_view;
            const core::real_t before_ux = macro.ux(deep_inner);

            bool inner_collided_before_end = false;
            pdf_scheme->set_halo_exchange([&](int /*parity*/) {},
                                          [&]()
                                          {
                                              pdf_scheme->sync_host_state();
                                              inner_collided_before_end =
                                                  macro.ux(deep_inner) != before_ux;
                                          });
            ASSERT_EQ(sim.run_to(1), RunStatus::Completed);
            EXPECT_TRUE(inner_collided_before_end);

            std::error_code error;
            fs::remove_all(output_dir, error);
        }
#endif

#ifdef OPENCAL_ENABLE_MPI
        TEST(PdfSingleBufferPipeline, MixedSizeBlocksOnSameRankMatchSingleBlockOnCpu)
        {
            const auto &mpi = ensure_mpi();
            if (mpi.size() != 1)
                GTEST_SKIP() << "run this case without mpiexec or with -n 1";
            ForcedMpiEnabled forced(mpi.rank(), mpi.size());

            const ParsedYaml reference_yaml("mixed_cpu_ref",
                                            make_mixed_size_config("CpuSerial", 1));
            const ParsedYaml mixed_yaml("mixed_cpu", make_mixed_size_config("CpuSerial", 2));
            const fs::path reference_dir = make_output_dir("mixed_cpu_ref");
            const fs::path mixed_dir = make_output_dir("mixed_cpu");

            auto reference =
                Simulation::init(reference_yaml.view(), "mixed_cpu_ref", reference_dir.string());
            auto mixed = Simulation::init(mixed_yaml.view(), "mixed_cpu", mixed_dir.string());
            ASSERT_EQ(mixed.assembly().blocks.size(), 2u);
            ASSERT_NE(mixed.assembly().blocks[0].nx, mixed.assembly().blocks[1].nx);
            ASSERT_EQ(reference.run_to(3), RunStatus::Completed);
            ASSERT_EQ(mixed.run_to(3), RunStatus::Completed);
            reference.assembly().scheme->sync_host_state();
            mixed.assembly().scheme->sync_host_state();

            const PdfInnerDiff diff =
                compare_pdf_inner(mixed.assembly(), reference.assembly(), 7, 7, 7);
            EXPECT_EQ(diff.mismatches, 0u) << "混合尺寸块与单块串行参考出现逐位差异";
            EXPECT_EQ(diff.max_abs, 0.0);

            std::error_code error;
            fs::remove_all(reference_dir, error);
            fs::remove_all(mixed_dir, error);
        }
#endif

#ifdef OPENCAL_ENABLE_CUDA
        TEST(PdfSingleBufferPipeline, MixedSizeBlocksOnSameRankMatchSingleBlockOnGpu)
        {
            int device_count = 0;
            if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0)
                GTEST_SKIP() << "no CUDA device is available";
#ifdef OPENCAL_ENABLE_MPI
            const auto &mpi = ensure_mpi();
            if (mpi.size() != 1)
                GTEST_SKIP() << "run this case without mpiexec or with -n 1";
            ForcedMpiEnabled forced(mpi.rank(), mpi.size());

            const ParsedYaml reference_yaml("mixed_gpu_ref", make_mixed_size_config("Cuda", 1));
            const ParsedYaml mixed_yaml("mixed_gpu", make_mixed_size_config("Cuda", 2));
            const fs::path reference_dir = make_output_dir("mixed_gpu_ref");
            const fs::path mixed_dir = make_output_dir("mixed_gpu");

            auto reference =
                Simulation::init(reference_yaml.view(), "mixed_gpu_ref", reference_dir.string());
            auto mixed = Simulation::init(mixed_yaml.view(), "mixed_gpu", mixed_dir.string());
            ASSERT_EQ(mixed.assembly().blocks.size(), 2u);
            ASSERT_NE(mixed.assembly().blocks[0].nx, mixed.assembly().blocks[1].nx);
            ASSERT_EQ(reference.run_to(3), RunStatus::Completed);
            ASSERT_EQ(mixed.run_to(3), RunStatus::Completed);
            reference.assembly().scheme->sync_host_state();
            mixed.assembly().scheme->sync_host_state();

            const PdfInnerDiff diff =
                compare_pdf_inner(mixed.assembly(), reference.assembly(), 7, 7, 7);
            EXPECT_EQ(diff.mismatches, 0u) << "GPU 混合尺寸块与单块参考出现逐位差异";
            EXPECT_EQ(diff.max_abs, 0.0);

            std::error_code error;
            fs::remove_all(reference_dir, error);
            fs::remove_all(mixed_dir, error);
#else
            GTEST_SKIP() << "MPI is required to build the mixed-size block layout";
#endif
        }
#endif

    } // namespace
} // namespace opencal
