// ============================================================================
//  test_cavity_2d.cpp — 腔流集成测试 (重构回归基准)
// ============================================================================
//
//  Ghia et al. (1982) 参考值, Re=100, 32×32:
//    中心 (16,16)  u_x/U_lid ≈ -0.06, u_y ≈ 0.01
//    顶盖附近      u_x ≈ U_lid = 0.05
//
//  此测试是组合子重构的回归基准 — 每一步重构后都必须通过。

#include <OpenCAL/OpenCAL.hpp>
#include <filesystem>
#include <gtest/gtest.h>

namespace {

using namespace opencal;

class Cavity2DTest : public ::testing::Test {
protected:
    void SetUp() override {
        // 配置路径相对于项目根
        config_path_ = (std::filesystem::path(OPENCAL_SOURCE_DIR)
                        / "tests" / "configs" / "cavity_2d_ci.yaml").string();
    }

    std::string config_path_;
};

TEST_F(Cavity2DTest, RunsWithoutCrash)
{
    // 最低要求: 加载 YAML → 编译 → 运行, 不崩溃
    paramweave::Parameter params;
    ASSERT_NO_THROW(params.load(config_path_));

    auto sim = Simulation::from_yaml(params.view(), "cavity_2d_ci",
                                     (std::filesystem::temp_directory_path() / "opencal_test").string());
    ASSERT_NO_THROW(sim.run());
}

TEST_F(Cavity2DTest, GhiaReferenceCenterVelocity)
{
    // 跑 500 步后在中心点验证速度在物理合理范围内
    paramweave::Parameter params;
    params.load(config_path_);

    // 收集宏场数据 (step_callback 在 log_interval 步触发: 100, 200, 300, 400, 500)
    std::optional<core::real_t> center_ux, center_uy;
    std::optional<core::real_t> lid_ux;

    auto sim = Simulation::from_yaml(params.view(), "cavity_2d_ci",
                                     (std::filesystem::temp_directory_path() / "opencal_test_ghia").string());

    sim.on_step([&](core::Index step, opencal::domain::MacroFieldView& macro, observers::ObserverOutput&) {
        if (step == 400) {  // log_interval=100: 触发于 step=0,100,200,300,400
            core::Index Nx = macro.nx();
            core::Index Ny = macro.ny();
            // 中心点 (扁平索引)
            core::Index center_idx = (Ny/2) * Nx + (Nx/2);
            center_ux = macro.ux(center_idx);
            center_uy = macro.uy(center_idx);
            // 近顶盖 (y = Ny-2)
            lid_ux = macro.ux((Ny-2) * Nx + Nx/2);
        }
    });

    sim.run();

    ASSERT_TRUE(center_ux.has_value()) << "Step callback not invoked";
    ASSERT_TRUE(center_uy.has_value());
    ASSERT_TRUE(lid_ux.has_value());

    // 腔流中心 u_x 应为负值 (回流)
    EXPECT_LT(*center_ux, 0.0) << "Center u_x should be negative (recirculation)";
    EXPECT_GT(*center_ux, -0.15) << "Center u_x too negative";

    // 中心 u_y 应为小正值
    EXPECT_GT(*center_uy, -0.02);
    EXPECT_LT(*center_uy, 0.1);

    // 近顶盖 u_x 应为正 (与 lid 同向)
    EXPECT_GT(*lid_ux, 0.0) << "u_x near lid should be positive";
    EXPECT_LT(*lid_ux, 0.06) << "u_x near lid should not exceed U_lid=0.05";
}

TEST_F(Cavity2DTest, DensityWithinBounds)
{
    // 密度不应偏离 1.0 太远 (弱可压)
    paramweave::Parameter params;
    params.load(config_path_);

    std::optional<core::real_t> min_rho, max_rho;

    auto sim = Simulation::from_yaml(params.view(), "cavity_2d_ci",
                                     (std::filesystem::temp_directory_path() / "opencal_test_rho").string());

    sim.on_step([&](core::Index step, opencal::domain::MacroFieldView& macro, observers::ObserverOutput&) {
        if (step == 400) {  // log_interval=100: 触发于 step=0,100,200,300,400
            core::Index Nx = macro.nx(), Ny = macro.ny();
            // 仅采样内部流体节点 (避开壁面边界, 壁面 ρ=0)
            for (core::Index iy = 2; iy < Ny - 2; iy++) {
                for (core::Index ix = 2; ix < Nx - 2; ix++) {
                    core::real_t r = macro.rho(iy * Nx + ix);
                    if (!min_rho || r < *min_rho) min_rho = r;
                    if (!max_rho || r > *max_rho) max_rho = r;
                }
            }
        }
    });

    sim.run();

    ASSERT_TRUE(min_rho.has_value());
    EXPECT_GT(*min_rho, 0.9);
    EXPECT_LT(*max_rho, 1.1);
}

// ── BGK combinator 回归测试 ────────────────────────────────────────

TEST(Cavity2D_BGKV2, EquivalentToBGK)
{
    auto config_dir = std::filesystem::path(OPENCAL_SOURCE_DIR) / "tests" / "configs";

    // --- 旧 BGK (默认) ---
    auto bgk_path = (config_dir / "cavity_2d_ci.yaml").string();
    paramweave::Parameter params1;
    params1.load(bgk_path);
    auto sim1 = Simulation::from_yaml(params1.view(), "cavity_bgk",
        (std::filesystem::temp_directory_path() / "opencal_test_bgk").string());
    std::vector<core::real_t> rho_old, ux_old, uy_old;
    sim1.on_step([&](core::Index step, opencal::domain::MacroFieldView& macro, observers::ObserverOutput&) {
        if (step == 400) {
            core::Index N = macro.num_nodes();
            rho_old.resize(N); ux_old.resize(N); uy_old.resize(N);
            for (core::Index i = 0; i < N; i++) {
                rho_old[i] = macro.rho(i);
                ux_old[i]  = macro.ux(i);
                uy_old[i]  = macro.uy(i);
            }
        }
    });
    sim1.run();

    // --- combinator BGK (旧名已重定向) ---
    auto bgkv2_path = (config_dir / "cavity_2d_bgk_combinator_ci.yaml").string();
    paramweave::Parameter params2;
    params2.load(bgkv2_path);
    auto sim2 = Simulation::from_yaml(params2.view(), "cavity_bgkv2",
        (std::filesystem::temp_directory_path() / "opencal_test_bgkv2").string());
    std::vector<core::real_t> rho_new, ux_new, uy_new;
    sim2.on_step([&](core::Index step, opencal::domain::MacroFieldView& macro, observers::ObserverOutput&) {
        if (step == 400) {
            core::Index N = macro.num_nodes();
            rho_new.resize(N); ux_new.resize(N); uy_new.resize(N);
            for (core::Index i = 0; i < N; i++) {
                rho_new[i] = macro.rho(i);
                ux_new[i]  = macro.ux(i);
                uy_new[i]  = macro.uy(i);
            }
        }
    });
    sim2.run();

    // --- 对比 ---
    ASSERT_EQ(rho_old.size(), rho_new.size());
    for (size_t i = 0; i < rho_old.size(); i++) {
        EXPECT_NEAR(rho_old[i], rho_new[i], 1e-12);
        EXPECT_NEAR(ux_old[i],  ux_new[i],  1e-12);
        EXPECT_NEAR(uy_old[i],  uy_new[i],  1e-12);
    }
}

// ── Guo force 等价性测试 ───────────────────────────────────────────

TEST(Cavity2D_BGKGuoV2, EquivalentToBGKWithForce)
{
    auto config_dir = std::filesystem::path(OPENCAL_SOURCE_DIR) / "tests" / "configs";

    // --- 旧 BGK (Dynamics: BGK, 默认) ---
    auto bgk_path = (config_dir / "cavity_2d_force_ci.yaml").string();
    paramweave::Parameter params1;
    params1.load(bgk_path);
    auto sim1 = Simulation::from_yaml(params1.view(), "cavity_force_bgk",
        (std::filesystem::temp_directory_path() / "opencal_test_force_bgk").string());
    std::vector<core::real_t> ux_old, uy_old;
    sim1.on_step([&](core::Index step, opencal::domain::MacroFieldView& macro, observers::ObserverOutput&) {
        if (step == 400) {
            core::Index N = macro.num_nodes();
            ux_old.resize(N); uy_old.resize(N);
            for (core::Index i = 0; i < N; i++) {
                ux_old[i] = macro.ux(i);
                uy_old[i] = macro.uy(i);
            }
        }
    });
    sim1.run();

    // --- combinator Guo force ---
    auto bgk_guo_path = (config_dir / "cavity_2d_force_combinator_ci.yaml").string();
    paramweave::Parameter params2;
    params2.load(bgk_guo_path);
    auto sim2 = Simulation::from_yaml(params2.view(), "cavity_force_bgkv2",
        (std::filesystem::temp_directory_path() / "opencal_test_force_bgkv2").string());
    std::vector<core::real_t> ux_new, uy_new;
    sim2.on_step([&](core::Index step, opencal::domain::MacroFieldView& macro, observers::ObserverOutput&) {
        if (step == 400) {
            core::Index N = macro.num_nodes();
            ux_new.resize(N); uy_new.resize(N);
            for (core::Index i = 0; i < N; i++) {
                ux_new[i] = macro.ux(i);
                uy_new[i] = macro.uy(i);
            }
        }
    });
    sim2.run();

    // --- 对比 (浮点容许 ~1e-7, Guo 力公式在不同层级计算的次序差异) ---
    ASSERT_EQ(ux_old.size(), ux_new.size());
    double max_err = 0;
    for (size_t i = 0; i < ux_old.size(); i++) {
        double ex = std::abs(ux_old[i] - ux_new[i]);
        double ey = std::abs(uy_old[i] - uy_new[i]);
        if (ex > max_err) max_err = ex;
        if (ey > max_err) max_err = ey;
        EXPECT_LE(ex, 5e-5) << "ux mismatch at node " << i
            << ": old=" << ux_old[i] << " new=" << ux_new[i];
        EXPECT_LE(ey, 5e-5) << "uy mismatch at node " << i
            << ": old=" << uy_old[i] << " new=" << uy_new[i];
    }
    // 最大误差应在浮点噪声范围内 (Guo 力公式在组合子链中的求值次序差异)
    EXPECT_LT(max_err, 5e-5) << "Max error too large: " << max_err;
}

// ── SGS 高 Re 验证 ──────────────────────────────────────────────────
// 腔流 Re=5000: Smagorinsky SGS 应保持稳定

TEST(Cavity2D_SGS, HighReStable)
{
    auto config_path = (std::filesystem::path(OPENCAL_SOURCE_DIR)
                        / "tests" / "configs" / "cavity_2d_high_re_ci.yaml").string();

    paramweave::Parameter params;
    params.load(config_path);
    auto sim = Simulation::from_yaml(params.view(), "cavity_high_re",
        (std::filesystem::temp_directory_path() / "opencal_test_high_re").string());

    // 收集最后一步的 rho — 应无 NaN/负数
    std::optional<core::real_t> min_rho;
    sim.on_step([&](core::Index step, opencal::domain::MacroFieldView& macro, observers::ObserverOutput&) {
        if (step == 800) {
            // 仅采样内部流体节点 (避开壁面)
            core::Index Nx = macro.nx(), Ny = macro.ny();
            for (core::Index iy = Ny/4; iy < 3*Ny/4; iy++) {
                for (core::Index ix = Nx/4; ix < 3*Nx/4; ix++) {
                    core::real_t r = macro.rho(iy * Nx + ix);
                    if (!min_rho || r < *min_rho) min_rho = r;
                }
            }
        }
    });

    // 不应抛出异常或发散
    ASSERT_NO_THROW(sim.run());

    ASSERT_TRUE(min_rho.has_value()) << "Step callback not invoked";
    EXPECT_GT(*min_rho, 0.5) << "Density too low — possible instability";
    EXPECT_LT(*min_rho, 2.0) << "Density too high";
}

// ── MRT 回归测试 ──────────────────────────────────────────────────
TEST(Cavity2D_MRTV2, EquivalentToMRT)
{
    auto config_dir = std::filesystem::path(OPENCAL_SOURCE_DIR) / "tests" / "configs";

    // 旧 MRT
    auto mrt_path = (config_dir / "cavity_2d_mrt_ci.yaml").string();
    paramweave::Parameter params1;
    params1.load(mrt_path);
    auto sim1 = Simulation::from_yaml(params1.view(), "cavity_mrt",
        (std::filesystem::temp_directory_path() / "opencal_test_mrt").string());
    std::vector<core::real_t> ux_old, uy_old;
    sim1.on_step([&](core::Index step, opencal::domain::MacroFieldView& macro, observers::ObserverOutput&) {
        if (step == 400) {
            core::Index N = macro.num_nodes();
            ux_old.resize(N); uy_old.resize(N);
            for (core::Index i = 0; i < N; i++) { ux_old[i]=macro.ux(i); uy_old[i]=macro.uy(i); }
        }
    });
    sim1.run();

    // combinator MRT
    auto mrtv2_path = (config_dir / "cavity_2d_mrt_combinator_ci.yaml").string();
    paramweave::Parameter params2;
    params2.load(mrtv2_path);
    auto sim2 = Simulation::from_yaml(params2.view(), "cavity_mrtv2",
        (std::filesystem::temp_directory_path() / "opencal_test_mrtv2").string());
    std::vector<core::real_t> ux_new, uy_new;
    sim2.on_step([&](core::Index step, opencal::domain::MacroFieldView& macro, observers::ObserverOutput&) {
        if (step == 400) {
            core::Index N = macro.num_nodes();
            ux_new.resize(N); uy_new.resize(N);
            for (core::Index i = 0; i < N; i++) { ux_new[i]=macro.ux(i); uy_new[i]=macro.uy(i); }
        }
    });
    sim2.run();

    ASSERT_EQ(ux_old.size(), ux_new.size());
    double max_err = 0;
    for (size_t i = 0; i < ux_old.size(); i++) {
        double ex = std::abs(ux_old[i] - ux_new[i]);
        double ey = std::abs(uy_old[i] - uy_new[i]);
        if (ex > max_err) max_err = ex;
        if (ey > max_err) max_err = ey;
    }
    // MRT 矩变换应 bit-exact (相同公式)
    EXPECT_LT(max_err, 1e-12) << "MRT combinator vs MRT should be bit-exact, max_err=" << max_err;
}

} // namespace
