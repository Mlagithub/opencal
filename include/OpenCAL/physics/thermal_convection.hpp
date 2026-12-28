#pragma once
// ============================================================================
//  thermal_convection.hpp — ThermalConvectionModel
// ============================================================================
//
//  Registered as "ThermalConvection" in ModelRegistry.

#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/dynamics/capability_table.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_bgk.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_equilibrium.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/distribution_spec.hpp>
#include <OpenCAL/pipeline/material_spec.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/pipeline/state_factory.hpp>

#include <paramweave/parameter.h>

#include <cstdint>
#include <optional>

namespace opencal
{
    namespace thermal_detail
    {
        constexpr std::uint64_t kTemperaturePerturbationSeed = 42;
        constexpr double kTemperaturePerturbationHalfWidth = 0.05;

        /// SplitMix64 混合器：逐位确定的 64 位伪随机映射，不携带跨调用状态。
        inline std::uint64_t splitmix64(std::uint64_t value) noexcept
        {
            value += 0x9E3779B97F4A7C15ULL;
            value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
            value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
            return value ^ (value >> 31);
        }

        /// 以全局格点坐标与固定种子计算温度扰动；同一全局坐标在任意块划分、
        /// rank 数与线程数下得到同一结果，因此不依赖本地节点顺序。
        inline double temperature_perturbation(int global_x, int global_y, int global_z) noexcept
        {
            std::uint64_t hash = kTemperaturePerturbationSeed;
            hash =
                splitmix64(hash ^ (static_cast<std::uint64_t>(static_cast<std::int32_t>(global_x)) *
                                   0x9E3779B97F4A7C15ULL));
            hash =
                splitmix64(hash ^ (static_cast<std::uint64_t>(static_cast<std::int32_t>(global_y)) *
                                   0xC2B2AE3D27D4EB4FULL));
            hash =
                splitmix64(hash ^ (static_cast<std::uint64_t>(static_cast<std::int32_t>(global_z)) *
                                   0x165667B19E3779F9ULL));
            // 取高 53 位映射到 [0, 1)，再线性映射到 [-half, half)。
            const double unit = static_cast<double>(hash >> 11) * 0x1.0p-53;
            return (unit - 0.5) * (2.0 * kTemperaturePerturbationHalfWidth);
        }
    } // namespace thermal_detail

    template <typename FL, typename TL> class ThermalConvectionModel : public IPhysicsModel
    {
      public:
        std::string_view name() const override
        {
            return "ThermalConvection";
        }
        std::string_view description() const override
        {
            return "Boussinesq thermal convection with per-zone materials";
        }
        std::vector<int> supported_dimensions() const override
        {
            return {2};
        }

        void configure(cfg::View full_config) override
        {
            auto phys = paramweave::get_if_present<paramweave::PhysicsKey>(full_config);
            cfg::View pv = phys ? *phys : full_config;

            Ra_ = paramweave::get_or_default<paramweave::PhysicsRaKey>(pv);
            Pr_ = paramweave::get_or_default<paramweave::PhysicsPrKey>(pv);
            thermal_dynamics_type_ =
                paramweave::get_or_default<paramweave::PhysicsThermaldynamicsKey>(pv);
            const std::string representation =
                paramweave::get_or_default<paramweave::PhysicsRepresentationKey>(pv);
            representation_ =
                representation == "Moment" ? RepresentationKind::Moment : RepresentationKind::Pdf;

            ASSERT_ENSURE(Ra_ > 0, ConfigValidationFailed, "Physics.Ra",
                          "ThermalConvection: Physics.Ra is required and must be > 0");

            OPENCAL_INFO("ThermalConvection: Ra=", Ra_, " Pr=", Pr_,
                         " ThermalDynamics=", thermal_dynamics_type_);
            configured_g_beta_ = paramweave::get_or_default<paramweave::PhysicsGBetaKey>(pv);
            // 显式正值在配置阶段就写入唯一解析值，耦合注册无需等待初始化；
            // 非正值留待初始化按全局高度与瑞利数推导。
            if (configured_g_beta_ > 0.0)
                g_beta_ = configured_g_beta_;
            if (auto t_ref = paramweave::get_if_present<paramweave::PhysicsTRefKey>(pv))
                configured_T_ref_ = *t_ref;
            coupling_gravity_dir_ =
                static_cast<int>(paramweave::get_or_default<paramweave::PhysicsGravityDirKey>(pv));
            ASSERT_ENSURE(coupling_gravity_dir_ >= 0 && coupling_gravity_dir_ <= 2,
                          ConfigValidationFailed, "Physics.gravity_dir",
                          "ThermalConvection: gravity_dir must be 0 (x), 1 (y) or 2 (z)");
        }

        LatticeTag primary_lattice() const override
        {
            return lattice_tag_of<FL>;
        }

        ModelDefinition definition() const override
        {
            BlockDefinition fluid{"fluid", BlockKind::Fluid, lattice_tag_of<FL>, {}, true, true,
                                  "BGK"};
            // 表征是每个分布自己的属性：流体块跟随 Physics.Representation，
            // 温度标量块始终走 PDF 标量输运。
            fluid.representation = representation_;
            return {"ThermalConvection",
                    {fluid,
                     {"temperature",
                      BlockKind::Scalar,
                      lattice_tag_of<TL>,
                      {"temperature"},
                      false,
                      false,
                      thermal_dynamics_type_}}};
        }

        std::optional<TransportCoefficients> transport(const Config & /*spec*/) const override
        {
            // Fluid relaxation is fixed at tau = 0.55.
            const double tau_fluid = 0.55;
            return TransportCoefficients{
                static_cast<core::real_t>(static_cast<double>(FL::cs_sq) * (tau_fluid - 0.5))};
        }

        std::vector<CouplingSpec> coupling_specs() const override
        {
            return {BoussinesqCoupling{1, 0, g_beta_, T_ref_, coupling_gravity_dir_}};
        }

        std::vector<ScalarBoundarySpec> scalar_boundaries() const override
        {
            return {MaterialTemperatureWallSpec{"temperature"}};
        }

        void initialize_fields(SimulationAssembly::BlockState &blk,
                               const pipeline::BlockMap &blocks, const Config &spec,
                               const std::vector<preprocessing::ZoneDescriptor> & /*zones*/,
                               const preprocessing::DistanceField * /*sdf*/) const override
        {
            double tau_f = 0.55;
            double tau_T = 0.5 + (tau_f - 0.5) / Pr_;
            tau_T_ = tau_T;

            auto &fd = *blocks.at("fluid");
            auto &td = *blocks.at("temperature");

            fd.tau = static_cast<core::real_t>(tau_f);
            td.tau = static_cast<core::real_t>(tau_T);

            // 本块的节点数与行宽：块含 halo，按全局尺寸遍历会写到缓冲之外。
            core::Index num_nodes = blk.num_nodes();

            // ── Detect temperature walls from materials ──
            static const MaterialTable kNoMaterials;
            const MaterialTable &materials =
                blk.material_table ? *blk.material_table : kNoMaterials;
            double T_hot = 0.0, T_cold = 0.0;
            bool has_twall = false;
            for (const auto &mat : materials)
            {
                if (!mat.temperature)
                    continue;
                double t = static_cast<double>(*mat.temperature);
                if (!has_twall)
                {
                    T_hot = t;
                    T_cold = t;
                    has_twall = true;
                }
                else
                {
                    if (t > T_hot)
                        T_hot = t;
                    if (t < T_cold)
                        T_cold = t;
                }
            }
            ASSERT_ENSURE(has_twall, ConfigValidationFailed, "Zones.temperature",
                          "ThermalConvection: at least one zone with temperature > 0 required");

            double dT = T_hot - T_cold;
            if (dT <= 0.0)
                dT = 1.0;
            // 特征长度取重力方向上的全局格点数：局部块尺寸含 halo 且随分解方式
            // 变化，用它会让同一算例在不同块划分下算出不同的瑞利数。
            const core::Index gravity_extent =
                coupling_gravity_dir_ == 0
                    ? spec.grid.Nx
                    : (coupling_gravity_dir_ == 2 ? spec.grid.Nz : spec.grid.Ny);
            double H_lb = static_cast<double>(std::max<core::Index>(1, gravity_extent));
            double nu = FL::cs_sq * (0.55 - 0.5); // tau = 0.55
            double alpha = TL::cs_sq * (tau_T_ - 0.5);
            double computed_g_beta = Ra_ * nu * alpha / (dT * H_lb * H_lb * H_lb);

            // 显式配置的正值优先，否则使用由全局高度导出的值；耦合注册与
            // 日志都只读取这一份解析结果，避免两个真值源漂移。浮力参考温度
            // 同理：显式配置优先，否则取冷热壁温均值。
            g_beta_ = configured_g_beta_ > 0.0 ? configured_g_beta_ : computed_g_beta;
            T_ref_ = configured_T_ref_.value_or(0.5 * (T_hot + T_cold));

            if (!g_beta_logged_)
            {
                OPENCAL_INFO("ThermalConvection: T_hot=", T_hot, " T_cold=", T_cold, " dT=", dT,
                             " T_ref=", T_ref_, " H_lb=", H_lb, " g_beta=", g_beta_, " nu=", nu,
                             " alpha=", alpha);
                g_beta_logged_ = true;
            }

            // ── Fluid PDF ──
            ASSERT_ENSURE(blk.distributions.size() >= 2, InvalidArgument, "distributions",
                          "ThermalConvection: expected >= 2 distributions");
            {
                auto &fluid = blk.distributions[0];
                if (fluid.representation == RepresentationKind::Moment)
                {
                    auto &storage = fluid.template moment_state<FL::D>().storage();
                    auto init_layer = [&](auto &state)
                    {
                        opencal::representation::moment::MomentView<FL::D> view(
                            state, storage.macro_params(), storage.pi_params());
                        for (core::Index i = 0; i < num_nodes; ++i)
                        {
                            view.set_rho(i, core::RHO_0);
                            for (int d = 0; d < FL::D; ++d)
                                view.set_u(i, d, core::real_t(0));
                            for (int c = 0;
                                 c < opencal::representation::moment::MomentLayout<FL::D>::n_pi;
                                 ++c)
                                view.set_pi(i, c, core::real_t(0));
                        }
                    };
                    init_layer(storage.current());
                    init_layer(storage.next());
                }
                else
                {
                    auto &pdfs = fluid.pdf_view<FL>();
                    core::Vector<core::real_t, FL::D> u_zero{};
                    for (core::Index i = 0; i < num_nodes; ++i)
                        for (int q = 0; q < FL::Q; ++q)
                            pdfs.write(i, q, 0) = dynamics::compute_feq<FL>(q, core::RHO_0, u_zero);
                }
            }

            // ── Thermal PDF + temperature ──
            {
                auto &td = blk.distributions[1];
                auto &pdfs_t = td.pdf_view<TL>();
                auto &T = td.scalar_views.at("temperature");

                const domain::BlockDomain block_domain = blk.domain();
                const domain::GridGeometry global_grid(spec.grid);
                const domain::BlockGeometry geometry(block_domain, global_grid);

                geometry.for_each_memory_cell(
                    [&](const core::LatticeIndex & /*memory_cell*/,
                        const core::LatticeIndex &global_cell, core::Index i)
                    {
                        double T_val = T_ref_;
                        int16_t mid = blk.material_ids[i];
                        if (mid >= 0 && static_cast<size_t>(mid) < materials.size())
                        {
                            const auto &mat = materials[mid];
                            if (mat.temperature)
                                T_val = static_cast<double>(*mat.temperature);
                        }
                        T_val += thermal_detail::temperature_perturbation(
                            global_cell.x, global_cell.y, global_cell.z);
                        T(i) = static_cast<core::real_t>(T_val);
                        core::Vector<core::real_t, TL::D> u_zero{};
                        for (int q = 0; q < TL::Q; ++q)
                        {
                            core::real_t geq = dynamics::thermal::compute_geq<TL>(
                                q, static_cast<core::real_t>(T_val), u_zero);
                            pdfs_t.write(i, q, 0) = geq;
                        }
                    });
            }
        }

        // ── MaterialTemperatureWallSweep is built by the sweep registry ───────

      private:
        double Ra_ = 0, Pr_ = 0.71;
        std::string thermal_dynamics_type_ = "ThermalBGK";
        mutable double tau_T_ = 0.55, omega_T_ = 1.0 / 0.55;
        // 解析后的唯一真值：耦合注册与日志都读取它。
        mutable double g_beta_ = 0, T_ref_ = 0.5;
        // YAML 显式给出的 g_beta / T_ref；未给出时由瑞利数与壁温推导。
        double configured_g_beta_ = 0.0;
        std::optional<double> configured_T_ref_;
        int coupling_gravity_dir_ = 1;
        RepresentationKind representation_ = RepresentationKind::Pdf;
        mutable bool g_beta_logged_ = false;
    };

    // ── Self-registration ────────────────────────────────────────────────
    OPENCAL_REGISTER_BUILDER(
        ModelRegistry::instance(), (ModelKey{"ThermalConvection", LatticeTag::D2Q9}),
        (make_model<ThermalConvectionModel<core::lattice::D2Q9, core::lattice::D2Q5>>),
        tc_d2q9_d2q5);

} // namespace opencal
