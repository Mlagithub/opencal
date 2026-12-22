#include <gtest/gtest.h>

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/observers/enstrophy.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/kinetic_energy.hpp>
#include <OpenCAL/observers/moment_observation_services.hpp>
#include <OpenCAL/observers/pdf_observation_services.hpp>
#include <OpenCAL/observers/probe_geometry.hpp>
#include <OpenCAL/observers/strouhal_number.hpp>
#include <OpenCAL/observers/time_averaged_field.hpp>
#include <OpenCAL/observers/cutting_plane.hpp>
#include <OpenCAL/observers/flow_rate.hpp>
#include <OpenCAL/core/geometry_data/surface_data.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/pipeline/checkpoint.hpp>
#include <OpenCAL/pipeline/driver.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using opencal::core::Index;
using opencal::core::real_t;
using opencal::domain::AnyFieldView;
using opencal::domain::MacroFieldView;
using opencal::observers::build_line_nodes;
using opencal::observers::build_plane_nodes;
using opencal::observers::LineSpec;
using opencal::observers::PlaneSpec;

/// Analytic macroscopic field over a nx*ny*nz grid, filled by a callback.
struct TestField {
    std::vector<real_t> rho, ux, uy, uz;

    TestField(Index nx, Index ny, Index nz) : rho(nx * ny * nz, 1.0),
                                              ux(nx * ny * nz, 0.0),
                                              uy(nx * ny * nz, 0.0),
                                              uz(nx * ny * nz, 0.0) {}

    Index num_nodes() const { return rho.size(); }
    static int num_components() { return 4; }

    const real_t* component_data(int c) const {
        switch (c) {
        case 0: return rho.data();
        case 1: return ux.data();
        case 2: return uy.data();
        default: return uz.data();
        }
    }

    static const char* component_name(int c) {
        static const char* names[] = {"rho", "ux", "uy", "uz"};
        return names[c];
    }

    static int num_vec_groups() { return 1; }

    opencal::domain::VecGroupInfo vec_group(int) const {
        return opencal::domain::VecGroupInfo{"Velocity", 1, 2, 3};
    }
};

MacroFieldView view_of(TestField& field, Index nx, Index ny, Index nz) {
    return MacroFieldView(AnyFieldView(field), nx, ny, nz);
}

// ── Line geometry ────────────────────────────────────────────────────

TEST(ProbeGeometry, LineAlongYKeepsTransverseAxisIndex) {
    TestField field(4, 3, 1);
    auto macro = view_of(field, 4, 3, 1);

    LineSpec spec;
    spec.axis = 1;
    spec.x = 2;
    const auto nodes = build_line_nodes(macro, spec);

    EXPECT_EQ(nodes, (std::vector<Index>{2, 6, 10}));
}

TEST(ProbeGeometry, LineRangeClipsToRequestedSegment) {
    TestField field(4, 3, 1);
    auto macro = view_of(field, 4, 3, 1);

    LineSpec spec;
    spec.axis = 0;
    spec.y = 1;
    spec.start = 1;
    spec.end = 2;
    const auto nodes = build_line_nodes(macro, spec);

    EXPECT_EQ(nodes, (std::vector<Index>{5, 6}));
}

TEST(ProbeGeometry, LineRejectsOutOfRangeTransverseIndex) {
    TestField field(4, 3, 1);
    auto macro = view_of(field, 4, 3, 1);

    LineSpec spec;
    spec.axis = 1;
    spec.x = 4;
    EXPECT_THROW(build_line_nodes(macro, spec), std::exception);
}

TEST(ProbeGeometry, LineRejectsRangeBeyondAxisExtent) {
    TestField field(4, 3, 1);
    auto macro = view_of(field, 4, 3, 1);

    LineSpec spec;
    spec.axis = 1;
    spec.start = 0;
    spec.end = 3;
    EXPECT_THROW(build_line_nodes(macro, spec), std::exception);
}

// ── Plane geometry ───────────────────────────────────────────────────

TEST(ProbeGeometry, PlanePerpendicularToZIsContiguousSlab) {
    TestField field(4, 3, 2);
    auto macro = view_of(field, 4, 3, 2);

    PlaneSpec spec;
    spec.axis = 2;
    spec.pos = 1;
    const auto nodes = build_plane_nodes(macro, spec);

    EXPECT_EQ(nodes.size(), 12u);
    EXPECT_EQ(nodes.front(), 12u);
    EXPECT_EQ(nodes.back(), 23u);
}

TEST(ProbeGeometry, PlanePerpendicularToXSelectsOneColumnPerLayer) {
    TestField field(4, 3, 2);
    auto macro = view_of(field, 4, 3, 2);

    PlaneSpec spec;
    spec.axis = 0;
    spec.pos = 2;
    const auto nodes = build_plane_nodes(macro, spec);

    EXPECT_EQ(nodes, (std::vector<Index>{2, 6, 10, 14, 18, 22}));
}

TEST(ProbeGeometry, PlaneRejectsPositionBeyondAxisExtent) {
    TestField field(4, 3, 2);
    auto macro = view_of(field, 4, 3, 2);

    PlaneSpec spec;
    spec.axis = 2;
    spec.pos = 2;
    EXPECT_THROW(build_plane_nodes(macro, spec), std::exception);
}

// ── Enstrophy ────────────────────────────────────────────────────────

/// Solid-body rotation u = (-omega*y, omega*x) has vorticity 2*omega on every
/// interior node, so the enstrophy is 0.5 * (2*omega)^2 * interior_count.
TEST(Enstrophy, SolidBodyRotationMatchesVorticity) {
    constexpr Index N = 6;
    constexpr real_t omega = 0.5;
    TestField field(N, N, 1);
    for (Index y = 0; y < N; ++y) {
        for (Index x = 0; x < N; ++x) {
            field.ux[y * N + x] = -omega * static_cast<real_t>(y);
            field.uy[y * N + x] = omega * static_cast<real_t>(x);
        }
    }
    auto macro = view_of(field, N, N, 1);

    const real_t interior = static_cast<real_t>((N - 2) * (N - 2));
    EXPECT_NEAR(opencal::observers::enstrophy_of(macro),
                0.5 * 4.0 * omega * omega * interior, 1e-9);
}

TEST(Enstrophy, EveryInteriorLayerContributesInThreeDimensions) {
    constexpr Index N = 6;
    constexpr Index NZ = 4;
    constexpr real_t omega = 0.5;
    TestField field(N, N, NZ);
    for (Index z = 0; z < NZ; ++z) {
        for (Index y = 0; y < N; ++y) {
            for (Index x = 0; x < N; ++x) {
                const Index idx = x + N * (y + N * z);
                field.ux[idx] = -omega * static_cast<real_t>(y);
                field.uy[idx] = omega * static_cast<real_t>(x);
            }
        }
    }
    auto macro = view_of(field, N, N, NZ);

    const real_t interior_xy = static_cast<real_t>((N - 2) * (N - 2));
    const real_t interior_z = static_cast<real_t>(NZ - 2);
    EXPECT_NEAR(opencal::observers::enstrophy_of(macro),
                0.5 * 4.0 * omega * omega * interior_xy * interior_z, 1e-9);
}

// ── Strouhal 估计 ────────────────────────────────────────────────────

TEST(ObserverStrouhal, EstimateRecoversKnownSheddingPeriod) {
    // 周期 400 步的正弦升力，参考长度 20、参考速度 0.05
    // → St = L/(U·T) = 20/(0.05·400) = 1.0
    std::vector<std::pair<Index, real_t>> samples;
    constexpr real_t TWO_PI = 6.28318530717958647692;
    for (Index step = 0; step <= 2400; step += 20)
        samples.emplace_back(step, std::sin(TWO_PI * static_cast<real_t>(step) / 400.0));

    const real_t st = opencal::observers::StrouhalNumber<
        opencal::core::lattice::D2Q9>::estimate(samples, 20.0, 0.05);
    EXPECT_NEAR(st, 1.0, 1e-3);
}

TEST(ObserverStrouhal, EstimateNeedsEnoughCrossings) {
    // 只有两个样本时不构成一个周期，估计量必须给 0 而不是乱猜
    std::vector<std::pair<Index, real_t>> samples{{0, 1.0}, {10, -1.0}};
    EXPECT_EQ(opencal::observers::StrouhalNumber<
                  opencal::core::lattice::D2Q9>::estimate(samples, 20.0, 0.05), 0.0);
}

} // namespace

namespace opencal::observers {

/// 绕过 configure（它需要整套装配），直接摆好状态驱动被测试的统计核心。
class TimeAveragedFieldTestAccess {
public:
    static void prime(TimeAveragedField& observer, MacroFieldView macro) {
        SampleTarget target;
        target.shape = {macro.nx(), macro.ny(), macro.nz()};
        target.macro = [macro]() -> std::optional<MacroFieldView> {
            return macro;
        };
        target.nodes = collect_inner_nodes(target);
        observer.accumulators_.clear();
        observer.accumulators_.push_back(TimeAveragedField::BlockAccumulator{});
        observer.accumulators_.back().target = std::move(target);
        observer.start_step_ = 0;
        observer.allocate_accumulators();
    }
    static std::vector<real_t> sample(const TimeAveragedField& observer, Index step) {
        return observer.compute(step, 0);
    }
    /// 替换唯一采样目标的宏观场入口，用来模拟「本步拿不到视图」。
    static void set_macro(TimeAveragedField& observer,
                          std::function<std::optional<MacroFieldView>()> entry) {
        observer.accumulators_.front().target.macro = std::move(entry);
    }
    static void clear_accumulators(TimeAveragedField& observer) {
        observer.accumulators_.clear();
    }
    static void set_prefix(TimeAveragedField& observer, const std::string& prefix) {
        observer.prefix_ = prefix;
    }
    /// 模拟「自有区节点是块内节点的子集」（含 halo/包络的块）：累加器仍按
    /// 内存下标分配，输出必须按 nodes 重排。
    static void set_nodes(TimeAveragedField& observer,
                          std::vector<Index> nodes) {
        observer.accumulators_.front().target.nodes = std::move(nodes);
    }
    /// 走生产推导：采样过滤与输出布局由同一个入口定稿。
    static void configure_layout(TimeAveragedField& observer,
                                 const opencal::SimulationAssembly& sim) {
        static const opencal::observers::EmptyObservationServices services;
        observer.configure_output_layout(sim, services);
    }
    static std::size_t block_count(const TimeAveragedField& observer) {
        return observer.accumulators_.size();
    }
    static std::string output_name(const TimeAveragedField& observer,
                                   std::size_t index, const char* name) {
        return observer.block_file(index, name);
    }
};

class CuttingPlaneTestAccess {
public:
    static void prime(CuttingPlane& observer, MacroFieldView macro) {
        SampleTarget target;
        target.shape = {macro.nx(), macro.ny(), macro.nz()};
        target.macro = [macro]() -> std::optional<MacroFieldView> {
            return macro;
        };
        observer.targets_.clear();
        observer.targets_.push_back(std::move(target));
        const Index extent =
            observer.plane_axis_ == 0 ? macro.nx()
            : observer.plane_axis_ == 1 ? macro.ny()
                                        : macro.nz();
        observer.build_indices(extent);
    }
    static void set_axis(CuttingPlane& observer, int axis, Index pos) {
        observer.plane_axis_ = axis;
        observer.plane_pos_ = pos;
    }
    static void set_targets(CuttingPlane& observer,
                            std::vector<SampleTarget> targets) {
        observer.targets_ = std::move(targets);
    }
    static void build(CuttingPlane& observer, Index extent) {
        observer.build_indices(extent);
    }
    static std::vector<real_t> sample(const CuttingPlane& observer) {
        return observer.compute(0, 0);
    }
};

class FlowRateTestAccess {
public:
    /// 固定 x=0 平面（normal 默认沿 x）与 2x2x1 视图，宏观场入口由测试给出。
    static void prime(FlowRateObserver& observer,
                      std::function<std::optional<MacroFieldView>()> entry) {
        SampleTarget target;
        target.shape = {2, 2, 1};
        target.macro = std::move(entry);
        target.nodes = collect_nodes(
            target, [](int gx, int, int) { return gx == 0; });
        observer.targets_.clear();
        observer.targets_.push_back(std::move(target));
    }
    static std::vector<real_t> sample(const FlowRateObserver& observer) {
        return observer.compute(0, 0);
    }
};

/// 直接设置目标，绕过需要整套装配的 configure。
class KineticEnergyTestAccess {
public:
    static void prime(KineticEnergy& observer,
                      std::vector<SampleTarget> targets) {
        observer.targets_ = std::move(targets);
    }
    static std::vector<real_t> compute(const KineticEnergy& observer) {
        return observer.compute(0, 0);
    }
};

} // namespace opencal::observers

namespace {

/// 力矩表示没有常驻宏观场，观测器每一步都要重新取；这里直接给视图。
TEST(ObserverTimeAverage, MeanAndReynoldsStressFromThreeSamples) {
    constexpr Index NX = 2, NY = 2, NZ = 1;
    TestField field(NX, NY, NZ);
    auto macro = view_of(field, NX, NY, NZ);

    opencal::observers::TimeAveragedField observer;
    opencal::observers::TimeAveragedFieldTestAccess::prime(observer, macro);

    // ux = 1, 3, 3：均值 7/3，离差平方和 8/3 → 方差 4/3、k = 2/3
    std::vector<std::vector<real_t>> rows;
    for (real_t value : {1.0, 3.0, 3.0}) {
        for (Index i = 0; i < field.num_nodes(); ++i)
            field.ux[i] = value;
        rows.push_back(
            opencal::observers::TimeAveragedFieldTestAccess::sample(observer, 0));
    }

    const auto nodes = static_cast<real_t>(field.num_nodes());
    EXPECT_EQ(observer.sample_count(), 3u);

    // 第二个样本之后：方差 2、k = 1/节点，最大应力 2/(n-1) = 2
    EXPECT_NEAR(rows[1][0], 1.0 * nodes, 1e-9);
    EXPECT_NEAR(rows[1][1], 2.0, 1e-9);
    EXPECT_NEAR(rows[1][2], 2.0, 1e-12);

    // 第三个样本之后：方差 4/3、k = 2/3/节点，最大应力 (8/3)/2 = 4/3
    EXPECT_NEAR(rows[2][0], (2.0 / 3.0) * nodes, 1e-9);
    EXPECT_NEAR(rows[2][1], 4.0 / 3.0, 1e-9);
    EXPECT_NEAR(rows[2][2], 3.0, 1e-12);
}

/// 累加器按块内内存下标分配（含 halo 与包络），而输出只覆盖 target.nodes。
/// finalize 必须按 nodes 重排成紧凑数组：行数等于自有区节点数，坐标与数值
/// 来自同一个节点。
TEST(ObserverTimeAverage, FinalizeCompactsInnerNodes) {
    constexpr Index NX = 2, NY = 2, NZ = 1;
    TestField field(NX, NY, NZ);
    for (Index i = 0; i < field.num_nodes(); ++i)
        field.ux[i] = 10.0 + static_cast<real_t>(i);
    auto macro = view_of(field, NX, NY, NZ);

    opencal::observers::TimeAveragedField observer;
    opencal::observers::TimeAveragedFieldTestAccess::prime(observer, macro);

    auto dir = std::filesystem::temp_directory_path() / "opencal_tavg_finalize";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    opencal::observers::TimeAveragedFieldTestAccess::set_prefix(
        observer, (dir / "t_").string());
    // 只保留两个自有区节点：累加器仍是 4 个槽位。
    opencal::observers::TimeAveragedFieldTestAccess::set_nodes(observer, {1, 3});

    opencal::observers::TimeAveragedFieldTestAccess::sample(observer, 0);
    observer.finalize();

    {
        std::ifstream in(dir / "t_mean_velocity.csv");
        ASSERT_TRUE(in.is_open());
        std::string header, first, second, extra;
        ASSERT_TRUE(static_cast<bool>(std::getline(in, header)));
        ASSERT_TRUE(static_cast<bool>(std::getline(in, first)));
        ASSERT_TRUE(static_cast<bool>(std::getline(in, second)));
        EXPECT_FALSE(static_cast<bool>(std::getline(in, extra)));

        // 节点 1 -> (1,0,0)、ux=11；节点 3 -> (1,1,0)、ux=13。
        EXPECT_EQ(first, "1,0,0,11,0,0");
        EXPECT_EQ(second, "1,1,0,13,0,0");
    }

    // 三个 CSV 都走原子替换：输出目录里不能留下任何临时文件。
    for (const auto& entry : std::filesystem::directory_iterator(dir))
        EXPECT_EQ(entry.path().extension().string(), ".csv") << entry.path();

    std::filesystem::remove_all(dir);
}

/// 时间平均的输出布局由生产推导给出：本 rank 两块、其中一块整块只有 halo
/// （没有自有区节点）时，存活的那块仍带真实块号，多块标记也不因空块消失。
TEST(ObserverTimeAverage, EmptyBlockKeepsBlockSuffixFromTopology) {
    using Access = opencal::observers::TimeAveragedFieldTestAccess;

    opencal::SimulationAssembly sim;
    sim.blocks.resize(2);
    // 块 5：x 向 4 个自有区节点，y 向 4 个；块 7：nx=2 且 halo=1，自有区为空。
    sim.blocks[0].distributed = true;
    sim.blocks[0].info.block = opencal::domain::BlockDomain(5, 6, 4, 1, 1, 0, 0);
    sim.blocks[1].distributed = true;
    sim.blocks[1].info.block = opencal::domain::BlockDomain(7, 2, 4, 1, 1, 0, 0);
    EXPECT_EQ(sim.blocks[1].domain().num_inner_nodes(), 0u);

    opencal::observers::TimeAveragedField observer;
    Access::set_prefix(observer, "out/t_");
    Access::configure_layout(observer, sim);

    // 空块被跳过采样，但它仍占一个块号：命名不能退化成无块号。
    EXPECT_EQ(Access::block_count(observer), 1u);
    EXPECT_EQ(Access::output_name(observer, 0, "mean_velocity.csv"),
              "out/t_mean_velocity_b5.csv");

    // 同一拓扑下把块 7 变成有节点的块：块 5 的名字不能跟着「存活块数」变。
    sim.blocks[1].info.block = opencal::domain::BlockDomain(7, 6, 4, 1, 1, 0, 0);
    EXPECT_EQ(sim.blocks[1].domain().num_inner_nodes(), 16u);
    Access::configure_layout(observer, sim);
    EXPECT_EQ(Access::block_count(observer), 2u);
    EXPECT_EQ(Access::output_name(observer, 0, "mean_velocity.csv"),
              "out/t_mean_velocity_b5.csv");
    EXPECT_EQ(Access::output_name(observer, 1, "mean_velocity.csv"),
              "out/t_mean_velocity_b7.csv");
}

/// 单块运行的输出名保持既有布局：既没有 rank 也没有块号。
TEST(ObserverTimeAverage, SingleBlockOutputNameIsUnchanged) {
    using Access = opencal::observers::TimeAveragedFieldTestAccess;

    opencal::SimulationAssembly sim;
    sim.blocks.resize(1);
    sim.blocks[0].nx = 4;
    sim.blocks[0].ny = 4;
    sim.blocks[0].nz = 1;

    opencal::observers::TimeAveragedField observer;
    Access::set_prefix(observer, "out/t_");
    Access::configure_layout(observer, sim);

    EXPECT_EQ(Access::block_count(observer), 1u);
    EXPECT_EQ(Access::output_name(observer, 0, "mean_velocity.csv"),
              "out/t_mean_velocity.csv");
}

/// 缺视图时整次采样作废且不污染状态：sample_count 与累加器都不变，
/// 视图恢复后照常累计。
TEST(ObserverTimeAverage, MissingViewSkipsSampleWithoutPollutingState) {
    using Access = opencal::observers::TimeAveragedFieldTestAccess;

    constexpr Index NX = 2, NY = 2, NZ = 1;
    TestField field(NX, NY, NZ);
    for (Index i = 0; i < field.num_nodes(); ++i)
        field.ux[i] = 1.0;
    auto macro = view_of(field, NX, NY, NZ);

    opencal::observers::TimeAveragedField observer;
    Access::prime(observer, macro);

    const auto first = Access::sample(observer, 0);
    ASSERT_TRUE(first.size() == 3u);
    EXPECT_EQ(observer.sample_count(), 1u);

    Access::set_macro(observer, []() -> std::optional<MacroFieldView> {
        return std::nullopt;
    });
    const auto skipped = Access::sample(observer, 1);
    EXPECT_TRUE(skipped.empty());
    EXPECT_EQ(observer.sample_count(), 1u);

    Access::set_macro(observer, [&field, NX, NY, NZ]() {
        return std::optional<MacroFieldView>(view_of(field, NX, NY, NZ));
    });
    for (Index i = 0; i < field.num_nodes(); ++i)
        field.ux[i] = 3.0;
    const auto second = Access::sample(observer, 2);
    ASSERT_TRUE(second.size() == 3u);
    EXPECT_EQ(observer.sample_count(), 2u);
    // 两个有效样本 ux = {1, 3}：均值 2，样本方差 (1+1)/(2-1) = 2，
    // 每节点 k = 0.5*2 = 1，四节点共 4；被作废的样本不进入统计。
    EXPECT_NEAR(second[0], 4.0, 1e-9);
    EXPECT_NEAR(second[2], 2.0, 1e-12);
}

/// 本 rank 没有累加器（全是空块）不算缺视图：仍参与归约并返回零行，
/// 不递增样本数。
TEST(ObserverTimeAverage, EmptyAccumulatorsParticipateAndReturnZero) {
    using Access = opencal::observers::TimeAveragedFieldTestAccess;

    TestField field(2, 2, 1);
    auto macro = view_of(field, 2, 2, 1);
    opencal::observers::TimeAveragedField observer;
    Access::prime(observer, macro);
    Access::clear_accumulators(observer);

    const auto row = Access::sample(observer, 0);
    ASSERT_TRUE(row.size() == 3u);
    EXPECT_NEAR(row[0], 0.0, 1e-12);
    EXPECT_NEAR(row[1], 0.0, 1e-12);
    EXPECT_NEAR(row[2], 0.0, 1e-12);
    EXPECT_EQ(observer.sample_count(), 0u);
}

TEST(ObserverCuttingPlane, SelectsOneLayerAndClampsPosition) {
    constexpr Index NX = 3, NY = 4, NZ = 2;
    TestField field(NX, NY, NZ);
    for (Index i = 0; i < field.num_nodes(); ++i) {
        field.rho[i] = 1.0;
        field.ux[i] = static_cast<real_t>(i % NX);
        field.uy[i] = 0.0;
        field.uz[i] = 0.0;
    }
    auto macro = view_of(field, NX, NY, NZ);

    opencal::observers::CuttingPlane observer;
    opencal::observers::CuttingPlaneTestAccess::prime(observer, macro);
    EXPECT_EQ(observer.num_plane_nodes(), NX * NY); // 默认 axis=2

    // 位置越界时钳到最后一层，而不是越界访问
    opencal::observers::CuttingPlaneTestAccess::set_axis(observer, 0, 99);
    opencal::observers::CuttingPlaneTestAccess::prime(observer, macro);
    EXPECT_EQ(observer.num_plane_nodes(), NY * NZ);

    const auto row = opencal::observers::CuttingPlaneTestAccess::sample(observer);
    EXPECT_NEAR(row[0], 1.0, 1e-12);       // 平均密度
    EXPECT_NEAR(row[1], 2.0, 1e-12);       // 最大速度模 = 最后一列 ix=2
}

/// 分解后的两块只能按全局轴长截断切面位置。按各自块范围截断时，低 x 块
/// 会把同一位置钳到自己的最后一层，平面被拼成两个不同的层。
TEST(ObserverCuttingPlane, GlobalExtentKeepsOnePlaneAcrossBlocks) {
    std::vector<opencal::SimulationAssembly::BlockState> blocks;
    for (Index id = 0; id < 2; ++id) {
        auto& blk = blocks.emplace_back();
        blk.nx = 16;
        blk.ny = 2;
        blk.nz = 1;
        blk.distributed = true;
        blk.info.block = opencal::domain::BlockDomain(
            id, blk.nx, blk.ny, blk.nz, 0, 0, 0, id * blk.nx, 0, 0);
    }

    std::vector<opencal::observers::SampleTarget> targets;
    for (Index i = 0; i < blocks.size(); ++i) {
        opencal::observers::SampleTarget target;
        target.block = &blocks[i];
        target.block_index = i;
        targets.push_back(std::move(target));
    }

    opencal::observers::CuttingPlane observer;
    opencal::observers::CuttingPlaneTestAccess::set_axis(observer, 0, 20);
    opencal::observers::CuttingPlaneTestAccess::set_targets(observer,
                                                           std::move(targets));
    opencal::observers::CuttingPlaneTestAccess::build(observer, 32);

    // 全平面只有高 x 块在 gx=20 上的 2 个节点；低 x 块若按 16 截断会
    // 额外贡献 gx=15 的 2 个节点。
    EXPECT_EQ(observer.num_plane_nodes(), 2u);
}

/// 缺视图时仍进入归约并按全局标志作废整次采样；视图恢复后照常采样。
TEST(ObserverCuttingPlane, MissingViewSkipsSampleAndRecovers) {
    constexpr Index NX = 3, NY = 2, NZ = 1;
    TestField field(NX, NY, NZ);
    for (Index i = 0; i < field.num_nodes(); ++i) {
        field.rho[i] = 1.0;
        field.ux[i] = 0.5;
    }

    bool available = true;
    opencal::observers::SampleTarget target;
    target.shape = {NX, NY, NZ};
    target.macro = [&]() -> std::optional<MacroFieldView> {
        if (!available)
            return std::nullopt;
        return view_of(field, NX, NY, NZ);
    };

    opencal::observers::CuttingPlane observer;
    opencal::observers::CuttingPlaneTestAccess::set_axis(observer, 0, 0);
    opencal::observers::CuttingPlaneTestAccess::set_targets(observer,
                                                           {target});
    opencal::observers::CuttingPlaneTestAccess::build(observer, NX);

    const auto ok =
        opencal::observers::CuttingPlaneTestAccess::sample(observer);
    ASSERT_TRUE(ok.size() == 2u);
    EXPECT_NEAR(ok[0], 1.0, 1e-12);
    EXPECT_NEAR(ok[1], 0.5, 1e-12);

    available = false;
    EXPECT_TRUE(
        opencal::observers::CuttingPlaneTestAccess::sample(observer).empty());

    available = true;
    const auto again =
        opencal::observers::CuttingPlaneTestAccess::sample(observer);
    ASSERT_TRUE(again.size() == 2u);
    EXPECT_NEAR(again[1], 0.5, 1e-12);
}

/// 流量观察器缺视图时返回空且不改状态；视图恢复后结果不变。
TEST(ObserverFlowRate, MissingViewSkipsSampleAndRecovers) {
    constexpr Index NX = 2, NY = 2, NZ = 1;
    TestField field(NX, NY, NZ);
    for (Index i = 0; i < field.num_nodes(); ++i) {
        field.rho[i] = 1.0;
        field.ux[i] = 0.5;
    }

    bool available = true;
    opencal::observers::FlowRateObserver observer;
    opencal::observers::FlowRateTestAccess::prime(
        observer, [&]() -> std::optional<MacroFieldView> {
            if (!available)
                return std::nullopt;
            return view_of(field, NX, NY, NZ);
        });

    const auto ok = opencal::observers::FlowRateTestAccess::sample(observer);
    ASSERT_TRUE(ok.size() == 2u);
    // x=0 平面上有 NY 个节点，rho=1、ux=0.5、face_area=1。
    EXPECT_NEAR(ok[0], 0.5 * static_cast<real_t>(NY), 1e-12);
    EXPECT_NEAR(ok[1], 0.5 * static_cast<real_t>(NY), 1e-12);

    available = false;
    EXPECT_TRUE(
        opencal::observers::FlowRateTestAccess::sample(observer).empty());

    available = true;
    const auto again =
        opencal::observers::FlowRateTestAccess::sample(observer);
    ASSERT_TRUE(again.size() == 2u);
    EXPECT_NEAR(again[0], 0.5 * static_cast<real_t>(NY), 1e-12);
}

// ── 力矩宏观快照 ─────────────────────────────────────────────────────

/// 力矩表示没有常驻宏观场，快照必须按 (step, parity) 缓存：同一 interval 上
/// 挂多个采样 observer 时，同一步内的重复调用只重建一次。
TEST(ObserverMacroSnapshot, MomentServicesRebuildOncePerStep) {
    using Lattice = opencal::core::lattice::D2Q9;
    using Engine = opencal::scheme::HOMEEngine<Lattice>;

    constexpr Index NX = 4, NY = 3;
    constexpr real_t UX = 0.1;

    Engine::grid_t grid;
    grid.nx = static_cast<int>(NX);
    grid.ny = static_cast<int>(NY);
    grid.nz = 1;
    grid.periodic = {true, true, true};

    const std::vector<std::uint8_t> solid(NX * NY, 0);
    const std::vector<opencal::core::SurfaceData> links;

    Engine engine(
        grid,
        opencal::core::span<const std::uint8_t>(solid.data(), solid.size()),
        opencal::core::span<const opencal::core::SurfaceData>(links.data(),
                                                             links.size()),
        real_t(1.9));
    engine.initialize([&](int, int, int, auto view, Index idx) {
        view.set_rho(idx, real_t(1));
        view.set_u(idx, 0, UX);
        view.set_u(idx, 1, real_t(0));
        for (int c = 0; c < opencal::representation::moment::MomentLayout<2>::n_pi;
             ++c)
            view.set_pi(idx, c, real_t(0));
    });

    std::size_t downloads = 0;
    engine.set_host_sync([&]() { ++downloads; });

    // 外力非零时物理速度 u + F/(2 rho) 与引擎存储的动量速度不同，用来区分
    // 动能/能谱是否真的从含半力修正的宏观快照取数。
    constexpr real_t FORCE_X = real_t(0.4);
    engine.set_body_force(std::array<real_t, 2>{FORCE_X, real_t(0)});
    const real_t U_PHYS = UX + FORCE_X / (real_t(2) * real_t(1));

    opencal::observers::moment::MomentObservationServices<Lattice> services(
        engine, NX * NY, 2, NX, NY, 1);

    const auto first = services.macro(opencal::observers::MacroRef{0, 0});
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(services.macro_rebuilds(), 1u);
    EXPECT_NEAR(first->rho(0), 1.0, 1e-12);
    EXPECT_NEAR(first->ux(0), U_PHYS, 1e-12);
    EXPECT_NEAR(engine.current_view().u(0, 0), UX, 1e-12);

    // 缓冲区跨步复用，但读取必须点名步号：别的步或别的层取不到这份数据，
    // 不会把当前步的缓冲区当成历史快照返回。
    ASSERT_TRUE(services.macro_at(0, 0).has_value());
    EXPECT_FALSE(services.macro_at(1, 0).has_value());
    EXPECT_FALSE(services.macro_at(0, 1).has_value());

    // 同一个 (step, parity) 再取两次：命中缓存，不再重建。
    ASSERT_TRUE(services.macro(opencal::observers::MacroRef{0, 0}).has_value());
    ASSERT_TRUE(services.macro(opencal::observers::MacroRef{0, 0}).has_value());
    EXPECT_EQ(services.macro_rebuilds(), 1u);

    // 同一步内的引擎原生量复用宏观快照：动能与能谱 staging 不再各自触发
    // D2H，也不会额外重建宏观场，且速度与快照逐值一致（含半力修正）。
    const double ek = services.kinetic_energy();
    opencal::observers::MomentSpectrumStage stage;
    services.stage_spectrum(stage);
    EXPECT_EQ(downloads, 1u);
    EXPECT_EQ(services.host_syncs(), 1u);
    EXPECT_EQ(services.macro_rebuilds(), 1u);
    EXPECT_NEAR(ek,
                0.5 * static_cast<double>(NX * NY) * static_cast<double>(U_PHYS) *
                    static_cast<double>(U_PHYS),
                1e-10);
    ASSERT_TRUE(stage.velocity.size() ==
                static_cast<std::size_t>(NX * NY * 2));
    for (Index i = 0; i < NX * NY; ++i)
        for (int d = 0; d < 2; ++d)
            EXPECT_NEAR(stage.velocity[static_cast<std::size_t>(i) * 2 +
                                       static_cast<std::size_t>(d)],
                        first->u(i, d), 1e-12);
    EXPECT_NEAR(stage.velocity[0], U_PHYS, 1e-12);

    // 引擎推进后步号变化，同步与快照才失效：新步重新物化，旧步的读取随标记
    // 一起被拒绝。
    engine.set_step(engine.step_index() + 1);
    const auto next = services.macro(opencal::observers::MacroRef{0, 0});
    ASSERT_TRUE(next.has_value());
    EXPECT_EQ(services.macro_rebuilds(), 2u);
    EXPECT_EQ(services.host_syncs(), 2u);
    EXPECT_EQ(downloads, 2u);
    EXPECT_NEAR(next->ux(0), U_PHYS, 1e-12);
    EXPECT_TRUE(services.macro_at(1, 0).has_value());
    EXPECT_FALSE(services.macro_at(0, 0).has_value());

    // 同一步内层号（parity）变化同样使旧标记失效：物化新层后旧 (step, parity)
    // 读不到，重建计数再加一。
    engine.storage().set_current_index(1);
    const auto other_layer = services.macro(opencal::observers::MacroRef{0, 0});
    ASSERT_TRUE(other_layer.has_value());
    EXPECT_EQ(services.macro_rebuilds(), 3u);
    EXPECT_EQ(services.host_syncs(), 3u);
    EXPECT_TRUE(services.macro_at(1, 1).has_value());
    EXPECT_FALSE(services.macro_at(1, 0).has_value());
    EXPECT_FALSE(services.macro_at(0, 0).has_value());
}

/// 恢复可能把时钟设回与缓存相同的 (step, parity)：仅凭键相同不能证明快照
/// 还代表当前内容，恢复入口必须撤销旧标记，下一次读取重建出恢复后的状态。
TEST(ObserverMacroSnapshot, RestoreInvalidatesSameKeySnapshotCache) {
    using Lattice = opencal::core::lattice::D2Q9;
    using Engine = opencal::scheme::HOMEEngine<Lattice>;

    constexpr Index NX = 4, NY = 3;

    Engine::grid_t grid;
    grid.nx = static_cast<int>(NX);
    grid.ny = static_cast<int>(NY);
    grid.nz = 1;
    grid.periodic = {true, true, true};

    const std::vector<std::uint8_t> solid(NX * NY, 0);
    const std::vector<opencal::core::SurfaceData> links;

    auto engine = std::make_unique<Engine>(
        grid,
        opencal::core::span<const std::uint8_t>(solid.data(), solid.size()),
        opencal::core::span<const opencal::core::SurfaceData>(links.data(),
                                                             links.size()),
        real_t(1.9));
    Engine* engine_ptr = engine.get();
    engine->initialize([&](int, int, int, auto view, Index idx) {
        view.set_rho(idx, real_t(1));
        view.set_u(idx, 0, real_t(0));
        view.set_u(idx, 1, real_t(0));
        for (int c = 0; c < opencal::representation::moment::MomentLayout<2>::n_pi;
             ++c)
            view.set_pi(idx, c, real_t(0));
    });

    opencal::pipeline::PerformanceRegistry perf;
    auto scheme = std::make_shared<opencal::scheme::MomentScheme<Lattice>>(
        std::move(engine), perf);

    opencal::SimulationAssembly sim;
    sim.scheme = scheme;
    auto services =
        std::make_shared<opencal::observers::moment::MomentObservationServices<
            Lattice>>(*engine_ptr, NX * NY, 2, NX, NY, 1);
    auto* services_ptr = services.get();
    sim.observation_services = std::move(services);
    sim.driver = std::make_unique<opencal::pipeline::Driver>();

    const auto first = services_ptr->macro(
        opencal::observers::MacroRef{0, 0});
    ASSERT_TRUE(first.has_value());
    EXPECT_NEAR(first->rho(0), 1.0, 1e-12);
    EXPECT_EQ(services_ptr->macro_rebuilds(), 1u);
    ASSERT_TRUE(services_ptr->macro_at(0, 0).has_value());

    // 模拟恢复把当前层整体换成另一份数据，但步号与层号保持不变。
    auto view = engine_ptr->current_view();
    for (Index i = 0; i < NX * NY; ++i)
        view.set_rho(i, real_t(2.5));
    opencal::pipeline::publish_restored_state(sim, 0, 0);

    EXPECT_FALSE(services_ptr->macro_at(0, 0).has_value());
    const auto restored = services_ptr->macro(
        opencal::observers::MacroRef{0, 0});
    ASSERT_TRUE(restored.has_value());
    EXPECT_EQ(services_ptr->macro_rebuilds(), 2u);
    EXPECT_NEAR(restored->rho(0), 2.5, 1e-12);
}

/// 动能先于宏观场被查询时也必须自行物化快照（含半力修正），随后能谱与
/// 宏观场查询只命中缓存。
TEST(ObserverMacroSnapshot, KineticEnergyMaterialisesPhysicalSnapshotFirst) {
    using Lattice = opencal::core::lattice::D2Q9;
    using Engine = opencal::scheme::HOMEEngine<Lattice>;

    constexpr Index NX = 3, NY = 2;
    constexpr real_t UX = 0.1;
    constexpr real_t FORCE_X = 0.4;

    Engine::grid_t grid;
    grid.nx = static_cast<int>(NX);
    grid.ny = static_cast<int>(NY);
    grid.nz = 1;
    grid.periodic = {true, true, true};

    const std::vector<std::uint8_t> solid(NX * NY, 0);
    const std::vector<opencal::core::SurfaceData> links;

    Engine engine(
        grid,
        opencal::core::span<const std::uint8_t>(solid.data(), solid.size()),
        opencal::core::span<const opencal::core::SurfaceData>(links.data(),
                                                             links.size()),
        real_t(1.9));
    engine.initialize([&](int, int, int, auto view, Index idx) {
        view.set_rho(idx, real_t(1));
        view.set_u(idx, 0, UX);
        view.set_u(idx, 1, real_t(0));
        for (int c = 0; c < opencal::representation::moment::MomentLayout<2>::n_pi;
             ++c)
            view.set_pi(idx, c, real_t(0));
    });
    engine.set_body_force(std::array<real_t, 2>{FORCE_X, real_t(0)});
    const real_t U_PHYS = UX + FORCE_X / (real_t(2) * real_t(1));

    std::size_t downloads = 0;
    engine.set_host_sync([&]() { ++downloads; });

    opencal::observers::moment::MomentObservationServices<Lattice> services(
        engine, NX * NY, 2, NX, NY, 1);

    const double ek = services.kinetic_energy();
    EXPECT_EQ(services.macro_rebuilds(), 1u);
    EXPECT_EQ(services.host_syncs(), 1u);
    EXPECT_EQ(downloads, 1u);
    EXPECT_NEAR(ek,
                0.5 * static_cast<double>(NX * NY) * static_cast<double>(U_PHYS) *
                    static_cast<double>(U_PHYS),
                1e-10);
    EXPECT_TRUE(services.macro_at(0, 0).has_value());

    opencal::observers::MomentSpectrumStage stage;
    services.stage_spectrum(stage);
    ASSERT_TRUE(stage.velocity.size() ==
                static_cast<std::size_t>(NX * NY * 2));
    EXPECT_NEAR(stage.velocity[0], U_PHYS, 1e-12);
    EXPECT_EQ(services.macro_rebuilds(), 1u);
    EXPECT_EQ(services.host_syncs(), 1u);

    const auto snapshot = services.macro(opencal::observers::MacroRef{0, 0});
    ASSERT_TRUE(snapshot.has_value());
    EXPECT_NEAR(snapshot->ux(0), U_PHYS, 1e-12);
    EXPECT_EQ(services.macro_rebuilds(), 1u);
    EXPECT_TRUE(services.macro_at(0, 0).has_value());
    EXPECT_FALSE(services.macro_at(1, 0).has_value());
}

// ── 装配期一致性 ─────────────────────────────────────────────────────

namespace {

/// 一块带常驻宏观场的 PDF 块，用来构造「部分块可采样」的装配。
opencal::SimulationAssembly::BlockState make_macro_block(Index nx, Index ny) {
    opencal::SimulationAssembly::BlockState blk;
    blk.nx = nx;
    blk.ny = ny;
    blk.nz = 1;
    auto storage =
        std::make_shared<opencal::domain::FieldStorage>(nx * ny, 4);
    auto& d = blk.distributions.emplace_back();
    d.name = "fluid";
    d.lattice_tag = opencal::LatticeTag::D2Q9;
    d.representation = opencal::RepresentationKind::Pdf;
    d.has_macro_fields = true;
    d.has_force_field = false;
    d.macro_storage = storage;
    d.macro_view.emplace(*storage, nx, ny, 1);
    return blk;
}

/// 往块里追加一个带宏观场的独立分布，用来区分「同一块的不同分布」。
void add_macro_distribution(opencal::SimulationAssembly::BlockState& blk) {
    auto storage = std::make_shared<opencal::domain::FieldStorage>(
        blk.nx * blk.ny * blk.nz, 4);
    auto& d = blk.distributions.emplace_back();
    d.name = "aux";
    d.lattice_tag = opencal::LatticeTag::D2Q9;
    d.representation = opencal::RepresentationKind::Pdf;
    d.has_macro_fields = true;
    d.has_force_field = false;
    d.macro_storage = storage;
    d.macro_view.emplace(*storage, blk.nx, blk.ny, blk.nz);
}

/// 把一块某个分布的宏观场填成常量，便于按（块, 分布）区分返回的是哪一份。
void fill_macro(opencal::SimulationAssembly::BlockState& blk,
                std::size_t distribution, real_t rho, real_t ux) {
    auto& view = *blk.distributions[distribution].macro_view;
    for (Index i = 0; i < view.num_nodes(); ++i) {
        view.rho(i) = rho;
        view.ux(i) = ux;
        view.uy(i) = real_t(0);
        view.uz(i) = real_t(0);
    }
}

} // namespace

/// 重建中途抛异常：标记在写入前已被撤销，旧步读不到，重建计数不增加。
/// `macro_at()` 与 `macro_rebuilds()` 查询的正是这两个量。
TEST(ObserverMacroSnapshot, FailedRebuildLeavesNoUsableSnapshot) {
    opencal::observers::moment::StepTaggedSnapshot tag;
    tag.complete(7, 1);
    ASSERT_TRUE(tag.matches(7, 1));
    const std::size_t before = tag.rebuilds();

    auto rebuild = [&tag]() {
        tag.begin_rebuild();
        throw std::runtime_error("rebuild failed");
        // 异常穿出，complete() 不会执行。
    };
    EXPECT_THROW(rebuild(), std::runtime_error);

    EXPECT_FALSE(tag.matches(7, 1));
    EXPECT_FALSE(tag.matches(8, 0));
    EXPECT_EQ(tag.rebuilds(), before);

    // 后续重建成功也只登记新步：旧步依旧不可读，计数才加一。
    tag.begin_rebuild();
    tag.complete(8, 0);
    EXPECT_TRUE(tag.matches(8, 0));
    EXPECT_FALSE(tag.matches(7, 1));
    EXPECT_EQ(tag.rebuilds(), before + 1);
}

/// PDF 服务按（块, 分布）回答：多块多分布时每个槽位必须返回自己的宏观场，
/// 越界地址返回空而不是退回第 0 块。
TEST(ObserverMacroSnapshot, PdfServicesAnswerPerBlockAndDistribution) {
    opencal::SimulationAssembly sim;
    sim.blocks.push_back(make_macro_block(2, 2));
    sim.blocks.push_back(make_macro_block(2, 2));
    add_macro_distribution(sim.blocks[1]);

    fill_macro(sim.blocks[0], 0, real_t(1.0), real_t(0.1));
    fill_macro(sim.blocks[1], 0, real_t(2.0), real_t(0.2));
    fill_macro(sim.blocks[1], 1, real_t(3.0), real_t(0.3));

    opencal::observers::PdfObservationServices services(sim);

    const auto aux = services.macro(opencal::observers::MacroRef{1, 1});
    ASSERT_TRUE(aux.has_value());
    EXPECT_NEAR(aux->rho(0), 3.0, 1e-12);
    EXPECT_NEAR(aux->ux(0), real_t(0.3), 1e-12);

    // 全地址入口：第 0 块的第 0 个分布。
    const auto first =
        services.macro(opencal::observers::MacroRef{0, 0});
    ASSERT_TRUE(first.has_value());
    EXPECT_NEAR(first->rho(0), 1.0, 1e-12);

    EXPECT_FALSE(services.macro(opencal::observers::MacroRef{2, 0}).has_value());
    EXPECT_FALSE(services.macro(opencal::observers::MacroRef{0, 5}).has_value());
}

/// 每个（块, 分布）的视图只构造一次：重复取数命中缓存，不再按名字重查。
TEST(ObserverMacroSnapshot, PdfServicesBuildEachViewOnce) {
    opencal::SimulationAssembly sim;
    sim.blocks.push_back(make_macro_block(2, 2));
    sim.blocks.push_back(make_macro_block(2, 2));
    add_macro_distribution(sim.blocks[1]);

    fill_macro(sim.blocks[0], 0, real_t(1.0), real_t(0.0));
    fill_macro(sim.blocks[1], 0, real_t(1.0), real_t(0.0));
    fill_macro(sim.blocks[1], 1, real_t(1.0), real_t(0.0));

    opencal::observers::PdfObservationServices services(sim);

    ASSERT_TRUE(services.macro(opencal::observers::MacroRef{0, 0}).has_value());
    ASSERT_TRUE(services.macro(opencal::observers::MacroRef{0, 0}).has_value());
    ASSERT_TRUE(services.macro(opencal::observers::MacroRef{1, 0}).has_value());
    ASSERT_TRUE(services.macro(opencal::observers::MacroRef{1, 1}).has_value());
    ASSERT_TRUE(services.macro(opencal::observers::MacroRef{1, 1}).has_value());

    EXPECT_EQ(services.macro_view_builds(), 3u);
}

/// 力矩表示整张网格就是唯一块：只有 (0, 0) 有答案，其它地址为空；同一
/// (step, parity) 内重复取数命中缓存，不重复重建。
TEST(ObserverMacroSnapshot, MomentServicesRejectNonZeroAddress) {
    using Lattice = opencal::core::lattice::D2Q9;
    using Engine = opencal::scheme::HOMEEngine<Lattice>;

    constexpr Index NX = 3, NY = 2;
    constexpr real_t UX = 0.1;

    Engine::grid_t grid;
    grid.nx = static_cast<int>(NX);
    grid.ny = static_cast<int>(NY);
    grid.nz = 1;
    grid.periodic = {true, true, true};

    const std::vector<std::uint8_t> solid(NX * NY, 0);
    const std::vector<opencal::core::SurfaceData> links;

    Engine engine(
        grid,
        opencal::core::span<const std::uint8_t>(solid.data(), solid.size()),
        opencal::core::span<const opencal::core::SurfaceData>(links.data(),
                                                             links.size()),
        real_t(1.9));
    engine.initialize([&](int, int, int, auto view, Index idx) {
        view.set_rho(idx, real_t(1));
        view.set_u(idx, 0, UX);
        view.set_u(idx, 1, real_t(0));
        for (int c = 0;
             c < opencal::representation::moment::MomentLayout<2>::n_pi; ++c)
            view.set_pi(idx, c, real_t(0));
    });

    opencal::observers::moment::MomentObservationServices<Lattice> services(
        engine, NX * NY, 2, NX, NY, 1);

    EXPECT_FALSE(services.macro(opencal::observers::MacroRef{1, 0}).has_value());
    EXPECT_FALSE(services.macro(opencal::observers::MacroRef{0, 1}).has_value());
    EXPECT_EQ(services.macro_rebuilds(), 0u);

    const auto snapshot = services.macro(opencal::observers::MacroRef{0, 0});
    ASSERT_TRUE(snapshot.has_value());
    EXPECT_EQ(services.macro_rebuilds(), 1u);
    EXPECT_NEAR(snapshot->rho(0), 1.0, 1e-12);
    EXPECT_NEAR(snapshot->ux(0), UX, 1e-12);

    ASSERT_TRUE(services.macro(opencal::observers::MacroRef{0, 0}).has_value());
    EXPECT_EQ(services.macro_rebuilds(), 1u);
}

namespace {

using MomentBlockLattice = opencal::core::lattice::D2Q9;
using MultiBlockEngine = opencal::scheme::HOMEEngine<MomentBlockLattice>;

constexpr Index kGlobalNx = 4;
constexpr Index kGlobalNy = 2;
constexpr Index kGlobalNodes = kGlobalNx * kGlobalNy;
constexpr real_t kMultiForceX = real_t(0.4);

real_t multi_rho(int gx, int gy, real_t offset)
{
    return real_t(1) + real_t(0.1 * gx + 0.01 * gy) + offset;
}

real_t multi_ux(int gx, int gy, real_t offset)
{
    return real_t(0.01 * (gx + 1) + 0.02 * gy) + offset;
}

real_t multi_uy(int gx, int gy, real_t offset)
{
    return real_t(-0.03 * (gx + 1) + 0.01 * gy) + offset;
}

/// 两块沿 x 方向划分的 2D 力矩引擎：块内 nx 包含两侧各一层 halo。
std::unique_ptr<MultiBlockEngine> make_two_block_engine()
{
    using Block = MultiBlockEngine::block_t;
    std::vector<std::unique_ptr<Block>> blocks;
    for (int bi = 0; bi < 2; ++bi)
    {
        const Index id = (bi == 0) ? Index{0} : Index{3};
        const int nx = static_cast<int>(kGlobalNx / 2) + 2;
        const int ny = static_cast<int>(kGlobalNy);
        const Index ox = (bi == 0) ? Index{0} : kGlobalNx / 2;
        opencal::domain::BlockDomain bd(id, nx, ny, 1, 1, 0, 0, ox, 0, 0, 0,
                                        true, true, true);
        MultiBlockEngine::grid_t grid;
        grid.nx = nx;
        grid.ny = ny;
        grid.nz = 1;
        grid.periodic = {true, true, true};
        std::vector<std::uint8_t> solid(static_cast<std::size_t>(nx * ny), 0);
        std::vector<opencal::core::SurfaceData> links;
        blocks.push_back(std::make_unique<Block>(
            bd, grid, std::move(solid), std::move(links), real_t(1.9)));
    }
    opencal::GridSpec spec;
    spec.Nx = kGlobalNx;
    spec.Ny = kGlobalNy;
    spec.Nz = 1;
    spec.per_x = true;
    spec.per_y = true;
    spec.per_z = true;
    return std::make_unique<MultiBlockEngine>(
        spec, std::move(blocks), nullptr, real_t(1.9));
}

void fill_two_block_layer(MultiBlockEngine& engine, int layer, real_t offset)
{
    for (int bi = 0; bi < engine.num_local_blocks(); ++bi)
    {
        auto& blk = engine.block(bi);
        const auto& bd = blk.bd;
        MultiBlockEngine::view_t view(blk.storage->state(layer));
        for (Index lz = 0; lz < bd.nz(); ++lz)
            for (Index ly = 0; ly < bd.ny(); ++ly)
                for (Index lx = 0; lx < bd.nx(); ++lx)
                {
                    const int gx = static_cast<int>(lx) - bd.halo_x() +
                                   static_cast<int>(bd.off_x());
                    const int gy = static_cast<int>(ly) - bd.halo_y() +
                                   static_cast<int>(bd.off_y());
                    const Index n = bd.coord_to_index(
                        static_cast<int>(lx), static_cast<int>(ly),
                        static_cast<int>(lz));
                    view.set_rho(n, multi_rho(gx, gy, offset));
                    view.set_u(n, 0, multi_ux(gx, gy, offset));
                    view.set_u(n, 1, multi_uy(gx, gy, offset));
                    for (int c = 0; c < 3; ++c)
                        view.set_pi(n, c, real_t(0.01 * (c + 1)) + offset);
                }
    }
}

} // namespace

/// 多块力矩快照：按块回答、halo 写确定零值、动能与能谱在全局格点上与
/// 解析值逐格一致且不重复累加 halo。
TEST(ObserverMacroSnapshot, MomentServicesMultiBlockMacroEnergyAndSpectrum) {
    auto engine = make_two_block_engine();
    fill_two_block_layer(*engine, 0, real_t(0));
    engine->set_body_force(
        std::array<real_t, 2>{kMultiForceX, real_t(0)});

    using Services = opencal::observers::moment::MomentObservationServices<
        MomentBlockLattice>;
    Services services(*engine, kGlobalNodes, 2, kGlobalNx, kGlobalNy, 1);

    const auto first = services.macro(opencal::observers::MacroRef{0, 0});
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(services.macro_rebuilds(), 1u);
    EXPECT_EQ(services.macro_rebuilds(0), 1u);
    EXPECT_EQ(services.macro_rebuilds(1), 1u);
    EXPECT_EQ(services.macro_rebuilds(2), 0u);

    const auto second = services.macro(opencal::observers::MacroRef{1, 0});
    ASSERT_TRUE(second.has_value());
    EXPECT_EQ(services.macro_rebuilds(), 1u);
    EXPECT_FALSE(services.macro(opencal::observers::MacroRef{2, 0}).has_value());
    EXPECT_FALSE(services.macro(opencal::observers::MacroRef{0, 1}).has_value());
    EXPECT_TRUE(services.macro_at(0, 0, 0).has_value());
    EXPECT_TRUE(services.macro_at(1, 0, 0).has_value());
    EXPECT_FALSE(services.macro_at(2, 0, 0).has_value());
    EXPECT_FALSE(services.macro_at(0, 1, 0).has_value());

    double expected_ek = 0.0;
    for (int bi = 0; bi < engine->num_local_blocks(); ++bi)
    {
        const auto snapshot = services.macro(
            opencal::observers::MacroRef{static_cast<std::size_t>(bi), 0});
        ASSERT_TRUE(snapshot.has_value());
        const auto& bd = engine->block(bi).bd;
        for (Index lz = 0; lz < bd.nz(); ++lz)
            for (Index ly = 0; ly < bd.ny(); ++ly)
                for (Index lx = 0; lx < bd.nx(); ++lx)
                {
                    const int gx = static_cast<int>(lx) - bd.halo_x() +
                                   static_cast<int>(bd.off_x());
                    const int gy = static_cast<int>(ly) - bd.halo_y() +
                                   static_cast<int>(bd.off_y());
                    const Index n = bd.coord_to_index(
                        static_cast<int>(lx), static_cast<int>(ly),
                        static_cast<int>(lz));
                    const bool inner =
                        lx >= bd.inner_x_begin() && lx < bd.inner_x_end() &&
                        ly >= bd.inner_y_begin() && ly < bd.inner_y_end() &&
                        lz >= bd.inner_z_begin() && lz < bd.inner_z_end();
                    if (!inner)
                    {
                        // halo 不携带有效场值：快照写零，采样/输出只读内区。
                        EXPECT_EQ(snapshot->rho(n), real_t(0));
                        EXPECT_EQ(snapshot->ux(n), real_t(0));
                        EXPECT_EQ(snapshot->uy(n), real_t(0));
                        continue;
                    }
                    const real_t rho = multi_rho(gx, gy, real_t(0));
                    const real_t ux =
                        multi_ux(gx, gy, real_t(0)) +
                        kMultiForceX / (real_t(2) * rho);
                    const real_t uy = multi_uy(gx, gy, real_t(0));
                    EXPECT_NEAR(snapshot->rho(n), rho, 1e-12);
                    EXPECT_NEAR(snapshot->ux(n), ux, 1e-12);
                    EXPECT_NEAR(snapshot->uy(n), uy, 1e-12);
                    expected_ek += 0.5 * static_cast<double>(rho) *
                                   (static_cast<double>(ux) * ux +
                                    static_cast<double>(uy) * uy);
                }
    }
    EXPECT_NEAR(services.kinetic_energy(), expected_ek, 1e-9);
    EXPECT_EQ(services.macro_rebuilds(), 1u);

    opencal::observers::MomentSpectrumStage stage;
    services.stage_spectrum(stage);
    EXPECT_EQ(stage.nx, kGlobalNx);
    EXPECT_EQ(stage.ny, kGlobalNy);
    EXPECT_EQ(stage.nz, 1u);
    EXPECT_EQ(stage.dim, 2);
    ASSERT_TRUE(stage.velocity.size() ==
                static_cast<std::size_t>(kGlobalNodes * 2));
    for (Index gy = 0; gy < kGlobalNy; ++gy)
        for (Index gx = 0; gx < kGlobalNx; ++gx)
        {
            const real_t rho = multi_rho(
                static_cast<int>(gx), static_cast<int>(gy), real_t(0));
            const real_t ux = multi_ux(static_cast<int>(gx),
                                       static_cast<int>(gy), real_t(0)) +
                              kMultiForceX / (real_t(2) * rho);
            const real_t uy = multi_uy(static_cast<int>(gx),
                                       static_cast<int>(gy), real_t(0));
            const Index global = gx + kGlobalNx * gy;
            EXPECT_NEAR(stage.velocity[2 * static_cast<std::size_t>(global)],
                        ux, 1e-12);
            EXPECT_NEAR(
                stage.velocity[2 * static_cast<std::size_t>(global) + 1], uy,
                1e-12);
        }
    EXPECT_EQ(services.macro_rebuilds(), 1u);

    // 两块同时切到另一层：原层标记失效，目标层按块重建一次。
    fill_two_block_layer(*engine, 1, real_t(0.25));
    engine->block(0).storage->set_current_index(1);
    engine->block(1).storage->set_current_index(1);
    const auto advanced = services.macro(opencal::observers::MacroRef{0, 0});
    ASSERT_TRUE(advanced.has_value());
    EXPECT_EQ(services.macro_rebuilds(), 2u);
    EXPECT_EQ(services.macro_rebuilds(0), 2u);
    EXPECT_EQ(services.macro_rebuilds(1), 2u);
    EXPECT_FALSE(services.macro_at(0, 0, 0).has_value());
    EXPECT_TRUE(services.macro_at(0, 0, 1).has_value());
    EXPECT_TRUE(services.macro_at(1, 0, 1).has_value());
    const auto& bd0 = engine->block(0).bd;
    const Index inner0 = bd0.coord_to_index(
        static_cast<int>(bd0.inner_x_begin()),
        static_cast<int>(bd0.inner_y_begin()),
        static_cast<int>(bd0.inner_z_begin()));
    EXPECT_NEAR(advanced->rho(inner0), multi_rho(0, 0, real_t(0.25)), 1e-12);
    EXPECT_NEAR(advanced->ux(inner0),
                multi_ux(0, 0, real_t(0.25)) +
                    kMultiForceX / (real_t(2) * multi_rho(0, 0, real_t(0.25))),
                1e-12);
}

/// 同一 rank 上局部块层号不一致时必须一致失败：宏观快照、动能与能谱都
/// 拒绝混用两层状态，而不是各自读到半份数据。
TEST(ObserverMacroSnapshot, MomentServicesRejectDisagreeingLocalLayers) {
    auto engine = make_two_block_engine();
    fill_two_block_layer(*engine, 0, real_t(0));
    engine->block(0).storage->set_current_index(0);
    engine->block(1).storage->set_current_index(1);

    using Services = opencal::observers::moment::MomentObservationServices<
        MomentBlockLattice>;
    Services services(*engine, kGlobalNodes, 2, kGlobalNx, kGlobalNy, 1);

    EXPECT_THROW(services.macro(opencal::observers::MacroRef{0, 0}),
                 std::logic_error);
    EXPECT_THROW((void)services.kinetic_energy(), std::runtime_error);
    opencal::observers::MomentSpectrumStage stage;
    EXPECT_THROW(services.stage_spectrum(stage), std::runtime_error);
    EXPECT_EQ(stage.velocity.size(),
              static_cast<std::size_t>(kGlobalNodes * 2));
    EXPECT_EQ(services.macro_rebuilds(), 0u);
}

namespace {

/// 记录被请求地址的服务：用来确认采样入口按目标块号取数，而不是继续用
/// 装配期缓存的视图。
struct RecordingServices final : opencal::observers::IObservationServices {
    mutable std::vector<opencal::observers::MacroRef> requests;
    /// 返回给采样器的视图；为空时模拟「该地址没有宏观场」。
    std::optional<MacroFieldView> answer;

    std::optional<MacroFieldView>
    macro(opencal::observers::MacroRef where) const override {
        requests.push_back(where);
        return answer;
    }
};

} // namespace

/// 采样目标按块绑定，且每块只绑定一个（块, 分布）地址：两块的入口分别命中
/// {0,0} 与 {1,0}，取数前不触发服务调用，每个目标只调用一次。
TEST(ObserverSampling, MakeSampleTargetsBindsOneAddressPerBlock) {
    opencal::SimulationAssembly sim;
    sim.blocks.push_back(make_macro_block(2, 2));
    sim.blocks.push_back(make_macro_block(2, 2));

    TestField field(2, 2, 1);
    RecordingServices services;
    services.answer = view_of(field, 2, 2, 1);

    auto targets = opencal::observers::make_sample_targets(sim, services);
    ASSERT_TRUE(targets.size() == 2u);
    EXPECT_TRUE(services.requests.empty());

    for (const auto& target : targets)
        EXPECT_TRUE(opencal::observers::live_macro(target).has_value());

    ASSERT_TRUE(services.requests.size() == 2u);
    EXPECT_EQ(services.requests[0].block, 0u);
    EXPECT_EQ(services.requests[0].distribution, 0u);
    EXPECT_EQ(services.requests[1].block, 1u);
    EXPECT_EQ(services.requests[1].distribution, 0u);
}

/// 收敛路径按基线口径回填流体节点：节点表等于各块的 fluid 列表，整块视图
/// 里的 halo 与固壁不能进入残差统计。
TEST(ObserverSampling, ConvergenceTargetsBackfillFluidNodes) {
    opencal::SimulationAssembly sim;
    sim.blocks.resize(2);
    const std::vector<std::vector<Index>> fluid{{0, 1, 3, 4}, {1, 2, 4, 5}};
    for (std::size_t b = 0; b < sim.blocks.size(); ++b) {
        auto& blk = sim.blocks[b];
        blk.nx = 3;
        blk.ny = 2;
        blk.nz = 1;
        blk.index_lists = std::make_shared<opencal::domain::IndexLists>();
        for (Index idx : fluid[b])
            blk.index_lists->add_node(idx, opencal::NodeFlag::FLUID);
    }

    opencal::observers::EmptyObservationServices services;
    auto targets = opencal::observers::make_sample_targets(sim, services);
    ASSERT_TRUE(targets.size() == 2u);
    for (const auto& target : targets)
        EXPECT_TRUE(target.nodes.empty());

    opencal::observers::fill_fluid_nodes(targets);

    // 每个目标的采样节点数等于本块流体节点数（6 个节点里只有 4 个是流体）。
    for (std::size_t b = 0; b < targets.size(); ++b) {
        EXPECT_EQ(targets[b].nodes.size(), fluid[b].size());
        EXPECT_EQ(targets[b].nodes, fluid[b]);
    }
}

/// 装配目标的宏观场入口在配置期绑定：采样器只调用目标自己的闭包，
/// 不再有「先看缓存视图、再回退服务」的第二条路径。
TEST(ObserverSampling, LiveMacroCallsBoundEntryPerBlock) {
    TestField field(2, 2, 1);

    opencal::observers::SampleTarget target;
    target.block_index = 7;

    RecordingServices services;
    target.macro = [&services]() {
        return services.macro(opencal::observers::MacroRef{7, 0});
    };

    const auto view = opencal::observers::live_macro(target);
    EXPECT_FALSE(view.has_value());
    ASSERT_TRUE(services.requests.size() == 1u);
    EXPECT_EQ(services.requests.front().block, 7u);
    EXPECT_EQ(services.requests.front().distribution, 0u);

    // 没有绑定入口的目标不再有隐含回退：直接返回空。
    opencal::observers::SampleTarget unbound;
    EXPECT_FALSE(opencal::observers::live_macro(unbound).has_value());
}

/// 动能只经服务入口取数：块自身没有常驻宏观视图时仍得到非零动能。
TEST(ObserverKineticEnergy, ReadsMacroThroughServicesOnly) {
    TestField field(2, 2, 1);
    for (Index i = 0; i < field.num_nodes(); ++i) {
        field.rho[i] = real_t(1);
        field.ux[i] = real_t(0.25);
    }

    struct FixedViewServices final : opencal::observers::IObservationServices {
        std::optional<MacroFieldView> view;
        std::optional<MacroFieldView>
        macro(opencal::observers::MacroRef where) const override {
            if (where.block != 0 || where.distribution != 0)
                return std::nullopt;
            return view;
        }
    } services;
    services.view = view_of(field, 2, 2, 1);

    // 块只提供几何，没有 distributions，因此没有常驻宏观视图。
    opencal::SimulationAssembly::BlockState block;
    block.nx = 2;
    block.ny = 2;
    block.nz = 1;

    opencal::observers::SampleTarget target;
    target.block = &block;
    target.block_index = 0;
    target.macro = [&services]() {
        return services.macro(opencal::observers::MacroRef{0, 0});
    };

    opencal::observers::KineticEnergy observer;
    opencal::observers::KineticEnergyTestAccess::prime(observer, {target});

    const auto ek = opencal::observers::KineticEnergyTestAccess::compute(observer);
    ASSERT_TRUE(ek.size() == 1u);
    EXPECT_GT(ek.front(), real_t(0));
    // 4 个节点，rho=1，ux=0.25。
    EXPECT_NEAR(ek.front(), 0.5 * 4.0 * 0.25 * 0.25, 1e-12);
}


/// 异构块：一块有宏观视图、一块没有。采样器遇到缺视图的块会整次本地
/// 返回，其他 rank 继续归约就会挂死；装配期必须直接报错。
TEST(ObserverAssembly, RejectsHeterogeneousBlocksWithoutMacroView) {
    opencal::SimulationAssembly sim;
    sim.blocks.push_back(make_macro_block(2, 2));
    sim.blocks.emplace_back();

    opencal::observers::PdfObservationServices services(sim);
    EXPECT_THROW(
        opencal::observers::require_macro_views_everywhere(sim, services),
        std::exception);
}

/// 全部块都能取到视图时不得误报。
TEST(ObserverAssembly, AcceptsBlocksThatAllExposeMacroView) {
    opencal::SimulationAssembly sim;
    sim.blocks.push_back(make_macro_block(2, 2));
    sim.blocks.push_back(make_macro_block(3, 1));

    opencal::observers::PdfObservationServices services(sim);
    EXPECT_NO_THROW(
        opencal::observers::require_macro_views_everywhere(sim, services));
}

/// PDF 服务入口下两块都能取到视图时不得误报；缺一块必须拒绝，否则其余
/// rank 会继续进入归约而挂死。
TEST(ObserverAssembly, RejectsMissingBlockThroughPdfServices) {
    opencal::SimulationAssembly sim;
    sim.blocks.push_back(make_macro_block(2, 2));
    sim.blocks.push_back(make_macro_block(3, 1));

    opencal::observers::PdfObservationServices services(sim);
    EXPECT_NO_THROW(
        opencal::observers::require_macro_views_everywhere(sim, services));

    // 追加一块没有分布的块：它没有宏观场，装配期判定必须失败。
    sim.blocks.emplace_back();
    EXPECT_THROW(
        opencal::observers::require_macro_views_everywhere(sim, services),
        std::exception);
}

} // namespace
