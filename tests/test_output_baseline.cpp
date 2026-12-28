// 输出格式基线：VTI 字节流与时间平均三个 CSV 的逐字节内容。
//
// 这些常量锁定的是落盘格式本身，不是物理结果；格式有意变更时必须同步更新
// 常量并在同一处说明变更原因，否则下游按字节比较的回归基线会失去意义。

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/io/vtk_xml.hpp>
#include <OpenCAL/observers/time_averaged_field.hpp>

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#define OPENCAL_TEST_GETPID _getpid
#else
#include <unistd.h>
#define OPENCAL_TEST_GETPID getpid
#endif

namespace
{

    using opencal::core::Index;
    using opencal::core::real_t;
    using opencal::domain::AnyFieldView;
    using opencal::domain::MacroFieldView;

    /// 记录的是 double 精度构建下的编码结果：Float64 数组按 8 字节大端写出。
    constexpr const char *kExpectedVtiSha256 =
        "ad0a928170e7a51a87af439f3fbc5d6358efc1e6ea20f697071a759ba58f66cb";

    constexpr const char *kExpectedMeanVelocitySha256 =
        "c99a87d7ebd25ac8cb95cde66a266138541e8461eeac76b4150c3552a0c396d9";
    constexpr const char *kExpectedReynoldsStressSha256 =
        "c038b4818d6c524f61e4b5c7680ea45b4a5b9067a55f0619f7288aff5e41eeb4";
    constexpr const char *kExpectedMeanDensitySha256 =
        "278e878c71dae73dbe8c7086a6b9cb892e6fcf36990624e790f4fe3cf14f2c65";

    std::filesystem::path fresh_temp_dir(const char *tag)
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        auto dir = std::filesystem::temp_directory_path() /
                   ("opencal_" + std::string(tag) + "_" + std::to_string(OPENCAL_TEST_GETPID()) +
                    "_" + std::to_string(stamp));
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        return dir;
    }

    std::string read_binary(const std::filesystem::path &path)
    {
        std::ifstream in(path, std::ios::binary);
        return std::string{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    }

    /// 标准 SHA-256：基线只依赖测试内的纯计算，不引入额外库依赖。
    std::string sha256_hex(const std::string &data)
    {
        static constexpr std::uint32_t kRound[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
            0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
            0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
            0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
            0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
            0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

        std::uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                  0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};

        std::vector<std::uint8_t> message(data.begin(), data.end());
        const std::uint64_t bit_length = static_cast<std::uint64_t>(data.size()) * 8u;
        message.push_back(0x80u);
        while (message.size() % 64u != 56u)
            message.push_back(0u);
        for (int shift = 56; shift >= 0; shift -= 8)
            message.push_back(static_cast<std::uint8_t>(bit_length >> shift));

        const auto rotr = [](std::uint32_t value, int bits)
        { return (value >> bits) | (value << (32 - bits)); };

        for (std::size_t chunk = 0; chunk < message.size(); chunk += 64u)
        {
            std::uint32_t words[64];
            for (int i = 0; i < 16; ++i)
            {
                const std::size_t at = chunk + static_cast<std::size_t>(i) * 4u;
                words[i] = (static_cast<std::uint32_t>(message[at]) << 24) |
                           (static_cast<std::uint32_t>(message[at + 1]) << 16) |
                           (static_cast<std::uint32_t>(message[at + 2]) << 8) |
                           static_cast<std::uint32_t>(message[at + 3]);
            }
            for (int i = 16; i < 64; ++i)
            {
                const std::uint32_t s0 =
                    rotr(words[i - 15], 7) ^ rotr(words[i - 15], 18) ^ (words[i - 15] >> 3);
                const std::uint32_t s1 =
                    rotr(words[i - 2], 17) ^ rotr(words[i - 2], 19) ^ (words[i - 2] >> 10);
                words[i] = words[i - 16] + s0 + words[i - 7] + s1;
            }

            std::uint32_t a = state[0], b = state[1], c = state[2], d = state[3], e = state[4],
                          f = state[5], g = state[6], h = state[7];
            for (int i = 0; i < 64; ++i)
            {
                const std::uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
                const std::uint32_t ch = (e & f) ^ (~e & g);
                const std::uint32_t temp1 = h + s1 + ch + kRound[i] + words[i];
                const std::uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
                const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
                const std::uint32_t temp2 = s0 + maj;
                h = g;
                g = f;
                f = e;
                e = d + temp1;
                d = c;
                c = b;
                b = a;
                a = temp1 + temp2;
            }
            state[0] += a;
            state[1] += b;
            state[2] += c;
            state[3] += d;
            state[4] += e;
            state[5] += f;
            state[6] += g;
            state[7] += h;
        }

        static constexpr char kHex[] = "0123456789abcdef";
        std::string out;
        out.reserve(64u);
        for (std::uint32_t word : state)
        {
            for (int shift = 28; shift >= 0; shift -= 4)
                out.push_back(kHex[(word >> shift) & 0xFu]);
        }
        return out;
    }

    struct VtiField
    {
        std::vector<real_t> rho, ux, uy, uz;
    };

    opencal::io::VtkImageSnapshot make_vti_snapshot(const std::string &path, const VtiField &field,
                                                    bool staged)
    {
        constexpr Index NX = 2, NY = 2, NZ = 2;
        const std::size_t nodes = field.rho.size();

        opencal::io::VtkImageSnapshot snapshot;
        snapshot.filepath = path;
        snapshot.nx = NX;
        snapshot.ny = NY;
        snapshot.nz = NZ;
        snapshot.spacing_x = snapshot.spacing_y = snapshot.spacing_z = 1.0;
        snapshot.gnx_max = static_cast<int>(NX) - 1;
        snapshot.gny_max = static_cast<int>(NY) - 1;
        snapshot.gnz_max = static_cast<int>(NZ) - 1;

        opencal::io::VtkArrayData density;
        density.name = "rho";
        density.components = 1;
        density.vector = false;

        opencal::io::VtkArrayData velocity;
        velocity.name = "Velocity";
        velocity.components = 3;
        velocity.vector = true;

        if (staged)
        {
            density.values = field.rho;
            velocity.values.resize(nodes * 3u);
            for (std::size_t i = 0; i < nodes; ++i)
            {
                velocity.values[i * 3u + 0u] = field.ux[i];
                velocity.values[i * 3u + 1u] = field.uy[i];
                velocity.values[i * 3u + 2u] = field.uz[i];
            }
        }
        else
        {
            density.borrowed[0] = field.rho.data();
            density.borrowed_nodes = nodes;
            velocity.borrowed[0] = field.ux.data();
            velocity.borrowed[1] = field.uy.data();
            velocity.borrowed[2] = field.uz.data();
            velocity.borrowed_nodes = nodes;
        }

        snapshot.arrays.push_back(std::move(density));
        snapshot.arrays.push_back(std::move(velocity));
        opencal::io::set_step_field_data(snapshot, 7);
        return snapshot;
    }

    TEST(OutputBaseline, VtiSha256MatchesRecordedBaselineAndStaging)
    {
        if constexpr (sizeof(real_t) != 8)
        {
            GTEST_SKIP() << "VTI baseline is recorded for double-precision builds";
        }
        else
        {
            constexpr Index NX = 2, NY = 2, NZ = 2;
            constexpr Index NODES = NX * NY * NZ;
            VtiField field;
            field.rho.resize(NODES);
            field.ux.resize(NODES);
            field.uy.resize(NODES);
            field.uz.resize(NODES);
            for (Index i = 0; i < NODES; ++i)
            {
                const real_t x = static_cast<real_t>(i);
                field.rho[i] = real_t(1.0) + real_t(0.25) * x;
                field.ux[i] = real_t(0.125) * x;
                field.uy[i] = real_t(-0.0625) * x;
                field.uz[i] = real_t(0.03125) * x;
            }

            const auto dir = fresh_temp_dir("vti_baseline");
            const auto direct_path = dir / "direct.vti";
            const auto staged_path = dir / "staged.vti";

            // 借用路径直接编码现场字段，拷贝路径编码自有数组；两者必须逐字节
            // 相同，且与记录的格式基线一致。
            auto direct = make_vti_snapshot(direct_path.string(), field, false);
            auto staged = make_vti_snapshot(staged_path.string(), field, true);
            ASSERT_TRUE(direct.write());
            ASSERT_TRUE(staged.write());

            const std::string direct_bytes = read_binary(direct_path);
            const std::string staged_bytes = read_binary(staged_path);
            EXPECT_EQ(direct_bytes, staged_bytes);
            EXPECT_EQ(direct_bytes.size(), 1008u);
            EXPECT_EQ(sha256_hex(direct_bytes), kExpectedVtiSha256);
            EXPECT_EQ(sha256_hex(staged_bytes), kExpectedVtiSha256);

            std::filesystem::remove_all(dir);
        }
    }

    // ── 时间平均字段 ─────────────────────────────────────────────────────

    struct TestField
    {
        std::vector<real_t> rho, ux, uy, uz;

        TestField(Index nx, Index ny, Index nz)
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

} // namespace

namespace opencal::observers
{

    /// 绕过 configure（它需要整套装配），直接摆好状态驱动统计核心；与既有
    /// 观测器单测保持同一份访问定义，使友元只服务这一个测试入口。
    class TimeAveragedFieldTestAccess
    {
      public:
        static void prime(TimeAveragedField &observer, MacroFieldView macro)
        {
            SampleTarget target;
            target.grid_geometry =
                std::make_shared<opencal::domain::GridGeometry>(macro.nx(), macro.ny(), macro.nz());
            target.macro = [macro]() -> std::optional<MacroFieldView> { return macro; };
            target.nodes = SamplingView().collect_inner_nodes(target);
            observer.accumulators_.clear();
            observer.accumulators_.push_back(TimeAveragedField::BlockAccumulator{});
            observer.accumulators_.back().target = std::move(target);
            observer.start_step_ = 0;
            observer.allocate_accumulators();
        }
        static std::vector<real_t> sample(const TimeAveragedField &observer, Index step)
        {
            return observer.compute(step, 0);
        }
        static void set_prefix(TimeAveragedField &observer, const std::string &prefix)
        {
            observer.prefix_ = prefix;
        }
        static void set_nodes(TimeAveragedField &observer, std::vector<Index> nodes)
        {
            observer.accumulators_.front().target.nodes = std::move(nodes);
        }
        static void configure_layout(TimeAveragedField &observer,
                                     const opencal::SimulationAssembly &sim)
        {
            static const opencal::observers::EmptyObservationServices services;
            observer.configure_output_layout(sim, services);
        }
        static std::size_t block_count(const TimeAveragedField &observer)
        {
            return observer.accumulators_.size();
        }
        static std::string output_name(const TimeAveragedField &observer, std::size_t index,
                                       const char *name)
        {
            return observer.block_file(index, name);
        }
    };

} // namespace opencal::observers

namespace
{

    TEST(OutputBaseline, TimeAveragedFieldCsvsMatchRecordedBytes)
    {
        constexpr Index NX = 2, NY = 2, NZ = 1;
        constexpr Index NODES = NX * NY * NZ;

        // 每个节点的三个样本关于均值对称（m-d, m, m+d）：均值与样本方差因此是
        // 精确值，CSV 的十进制表示不引入舍入歧义，适合作为逐字节基线。
        const real_t mean_rho[NODES] = {1.0, 2.0, 1.0, 1.5};
        const real_t delta_rho[NODES] = {0.5, 0.5, 0.0, 0.5};
        const real_t mean_ux[NODES] = {1.0, 0.0, 2.0, 1.0};
        const real_t delta_ux[NODES] = {1.0, 0.5, 0.5, 0.5};
        const real_t mean_uy[NODES] = {0.5, 1.0, 0.0, 2.0};
        const real_t delta_uy[NODES] = {0.5, 0.0, 0.5, 0.0};
        const real_t mean_uz[NODES] = {0.0, 0.25, 0.0, 0.0};
        const real_t delta_uz[NODES] = {0.0, 0.25, 0.0, 0.5};

        TestField field(NX, NY, NZ);
        auto macro = view_of(field, NX, NY, NZ);

        opencal::observers::TimeAveragedField observer;
        opencal::observers::TimeAveragedFieldTestAccess::prime(observer, macro);

        const auto dir = fresh_temp_dir("tavg_baseline");
        opencal::observers::TimeAveragedFieldTestAccess::set_prefix(observer,
                                                                    (dir / "t_").string());

        for (int sample = 0; sample < 3; ++sample)
        {
            const real_t offset = static_cast<real_t>(sample - 1);
            for (Index i = 0; i < NODES; ++i)
            {
                field.rho[i] = mean_rho[i] + offset * delta_rho[i];
                field.ux[i] = mean_ux[i] + offset * delta_ux[i];
                field.uy[i] = mean_uy[i] + offset * delta_uy[i];
                field.uz[i] = mean_uz[i] + offset * delta_uz[i];
            }
            opencal::observers::TimeAveragedFieldTestAccess::sample(observer,
                                                                    static_cast<Index>(sample));
        }
        ASSERT_TRUE(observer.sample_count() == 3u);
        observer.finalize();

        const std::string expected_velocity = "x,y,z,ux,uy,uz\n"
                                              "0,0,0,1,0.5,0\n"
                                              "1,0,0,0,1,0.25\n"
                                              "0,1,0,2,0,0\n"
                                              "1,1,0,1,2,0\n";
        const std::string expected_stress = "x,y,z,Rxx,Ryy,Rzz,Rxy,Rxz,Ryz,k\n"
                                            "0,0,0,1,0.25,0,0.5,0,0,0.625\n"
                                            "1,0,0,0.25,0,0.0625,0,0.125,0,0.15625\n"
                                            "0,1,0,0.25,0.25,0,0.25,0,0,0.25\n"
                                            "1,1,0,0.25,0,0.25,0,0.25,0,0.25\n";
        const std::string expected_density = "x,y,z,rho,p\n"
                                             "0,0,0,1,0.333333\n"
                                             "1,0,0,2,0.666667\n"
                                             "0,1,0,1,0.333333\n"
                                             "1,1,0,1.5,0.5\n";

        struct FileExpectation
        {
            const char *name;
            const std::string *body;
            const char *sha256;
        };
        const FileExpectation expectations[] = {
            {"t_mean_velocity.csv", &expected_velocity, kExpectedMeanVelocitySha256},
            {"t_reynolds_stress.csv", &expected_stress, kExpectedReynoldsStressSha256},
            {"t_mean_density.csv", &expected_density, kExpectedMeanDensitySha256},
        };
        for (const auto &expectation : expectations)
        {
            SCOPED_TRACE(expectation.name);
            const std::string bytes = read_binary(dir / expectation.name);
            EXPECT_EQ(bytes, *expectation.body);
            EXPECT_EQ(sha256_hex(bytes), expectation.sha256);
        }

        std::filesystem::remove_all(dir);
    }

} // namespace
