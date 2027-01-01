#pragma once

// ============================================================================
//  test_rank_output_contracts.cpp — 多 rank 输出归属契约
// ============================================================================
//
//  这些断言必须由真实 MPI 进程验证：只有 rank 0 打开/发布全局归约产物，
//  其余 rank 仍参与集合归约但不触碰文件；性能日志与运行清单各自唯一写者。
//  由 MpiLaunch.mpi_root_output 以 mpiexec -n 2 启动，普通单进程发现已过滤。

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/convergence_monitor.hpp>
#include <OpenCAL/observers/kinetic_energy_spectrum.hpp>
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/observers/performance_observer.hpp>
#include <OpenCAL/observers/statistics_convergence_monitor.hpp>
#include <OpenCAL/assembly/observer_factory_args.hpp>
#include <OpenCAL/assembly/simulation_assembly.hpp>

#include "spectrum_test_stub.hpp"

#include <gtest/gtest.h>

#include <cctype>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace rank_output_test_helpers
{
    namespace fs = std::filesystem;
    using opencal::core::Index;
    using opencal::core::real_t;

    const opencal::communication::MpiGuard &ensure_mpi()
    {
        static opencal::communication::MpiEnvironment environment;
        return opencal::communication::MpiGuard::instance();
    }

    bool require_two_ranks()
    {
        const auto &mpi = ensure_mpi();
        if (mpi.size() != 2)
        {
            ADD_FAILURE() << "this suite must run through mpiexec -n 2";
            return false;
        }
        return true;
    }

    /// 两个 rank 共享的临时目录：按构建目录名区分 CPU/CUDA 与并行配置。
    fs::path shared_dir(const char *tag)
    {
        std::string build = fs::current_path().filename().string();
        for (char &ch : build)
            if (!std::isalnum(static_cast<unsigned char>(ch)))
                ch = '_';
        return fs::temp_directory_path() / ("opencal_mpi_" + build + "_" + tag);
    }

    struct SharedDirGuard
    {
        explicit SharedDirGuard(const fs::path &path) : path_(path)
        {
            const auto &mpi = ensure_mpi();
            if (mpi.rank() == 0)
            {
                std::error_code ec;
                fs::remove_all(path_, ec);
                fs::create_directories(path_, ec);
            }
            opencal::communication::global_barrier();
        }
        ~SharedDirGuard()
        {
            opencal::communication::global_barrier();
            const auto &mpi = ensure_mpi();
            if (mpi.rank() == 0)
            {
                std::error_code ec;
                fs::remove_all(path_, ec);
            }
        }
        const fs::path &path() const
        {
            return path_;
        }

      private:
        fs::path path_;
    };

    struct RingField
    {
        std::vector<real_t> rho{1.0, 1.0, 1.0};
        std::vector<real_t> ux{0.0, 0.0, 0.0};
        std::vector<real_t> uy{0.0, 0.0, 0.0};
        std::vector<real_t> uz{0.0, 0.0, 0.0};

        Index num_nodes() const
        {
            return static_cast<Index>(rho.size());
        }
        static int num_components()
        {
            return 4;
        }
        const real_t *component_data(int c) const
        {
            switch (c)
            {
            case 0:
                return rho.data();
            case 1:
                return ux.data();
            case 2:
                return uy.data();
            default:
                return uz.data();
            }
        }
        static const char *component_name(int c)
        {
            static const char *names[] = {"rho", "ux", "uy", "uz"};
            return names[c];
        }
        static int num_vec_groups()
        {
            return 1;
        }
        opencal::domain::VecGroupInfo vec_group(int) const
        {
            return opencal::domain::VecGroupInfo{"Velocity", 1, 2, 3};
        }
    };

    opencal::observers::SampleTarget sample_of(const RingField &field)
    {
        opencal::observers::SampleTarget sample;
        sample.grid_geometry = std::make_shared<opencal::domain::GridGeometry>(
            field.num_nodes(), 1, 1);
        sample.macro = [&field]() -> std::optional<opencal::domain::MacroFieldView>
        {
            return opencal::domain::MacroFieldView(
                opencal::domain::AnyFieldView(field), field.num_nodes(), 1, 1);
        };
        return sample;
    }

    std::vector<std::string> read_lines(const fs::path &path)
    {
        std::ifstream in(path);
        std::vector<std::string> lines;
        std::string line;
        while (std::getline(in, line))
            lines.push_back(line);
        return lines;
    }

    opencal::pipeline::ObserverFactoryArgs make_args(
        opencal::SimulationAssembly &sim, opencal::Config &run_config,
        opencal::preprocessing::PreprocessingResult &prep, opencal::pipeline::Driver &driver,
        const std::string &output_path, const std::string &output_dir,
        opencal::observers::IObservationServices &services)
    {
        return opencal::pipeline::ObserverFactoryArgs{::cfg::View{nullptr},
                                                      1,
                                                      output_path,
                                                      output_dir,
                                                      sim,
                                                      run_config,
                                                      prep,
                                                      driver,
                                                      services};
    }

}
