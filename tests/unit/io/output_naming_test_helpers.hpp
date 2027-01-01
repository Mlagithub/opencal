#pragma once

// 输出文件命名的回归测试。
//
// 命名由一份实现统一给出：快照 piece、时间平均字段与性能日志共用同一套
// rank / 块号后缀。这里锁定三条约束：同一 rank 的多块不重名、块是否为空
// 不改变名字、性能日志每 rank 只有一个写者。

#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/io/vtk_xml.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/field_snapshot_observer.hpp>
#include <OpenCAL/observers/kinetic_energy_spectrum.hpp>
#include <OpenCAL/observers/observer_output.hpp>
#include <OpenCAL/observers/output_naming.hpp>
#include <OpenCAL/observers/performance_observer.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/assembly/simulation_assembly.hpp>

#include "temp_dir.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>


namespace
{

    using opencal::communication::MpiBlockInfo;
    using opencal::core::Index;
    using opencal::core::real_t;
    using opencal::domain::AnyFieldView;
    using opencal::domain::BlockDomain;
    using opencal::domain::MacroFieldView;
    using opencal::observers::ObserverOutput;
    using opencal::observers::naming::PieceKey;

    /// 仅提供快照需要的 rho/u 分量，数值不参与命名断言。
    struct TestField
    {
        std::vector<real_t> rho, ux, uy, uz;

        explicit TestField(Index nx, Index ny, Index nz)
            : rho(nx * ny * nz, 1.0), ux(nx * ny * nz, 0.0), uy(nx * ny * nz, 0.0),
              uz(nx * ny * nz, 0.0)
        {
        }

        Index num_nodes() const
        {
            return rho.size();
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

    MacroFieldView view_of(TestField &field, Index nx, Index ny, Index nz)
    {
        return MacroFieldView(AnyFieldView(field), nx, ny, nz);
    }

    /// 只提供一个标量分量：用来验证快照的 extras 会作为附加 DataArray 落盘。
    struct ScalarField
    {
        std::vector<real_t> values;

        explicit ScalarField(Index n) : values(n, 0.0)
        {
        }
        Index num_nodes() const
        {
            return values.size();
        }
        static int num_components()
        {
            return 1;
        }
        const real_t *component_data(int) const
        {
            return values.data();
        }
        static const char *component_name(int)
        {
            return "pressure";
        }
        static int num_vec_groups()
        {
            return 0;
        }
        opencal::domain::VecGroupInfo vec_group(int) const
        {
            return {};
        }
    };

    std::string read_text(const std::filesystem::path &path)
    {
        std::ifstream in(path);
        return std::string{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    }

    /// XML 里所有 Name="..." 的出现顺序，用来比较 DataArray 集合。
    std::vector<std::string> array_names(const std::string &text)
    {
        std::vector<std::string> names;
        const std::string key = "Name=\"";
        for (auto p = text.find(key); p != std::string::npos; p = text.find(key, p + key.size()))
        {
            p += key.size();
            const auto end = text.find('"', p);
            if (end == std::string::npos)
                break;
            names.push_back(text.substr(p, end - p));
        }
        std::sort(names.begin(), names.end());
        return names;
    }

    std::filesystem::path fresh_dir(const char *name)
    {
        return opencal::test_support::make_unique_dir(name);
    }

    std::size_t written_bytes(const std::filesystem::path &path)
    {
        std::error_code ec;
        const auto size = std::filesystem::file_size(path, ec);
        return ec ? 0u : static_cast<std::size_t>(size);
    }





















} // namespace
