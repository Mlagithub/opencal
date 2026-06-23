#pragma once
// ============================================================================
//  phasefield.hpp — PhaseFieldModel
// ============================================================================
//
//  Zhan, Chai, Shi (2022): Consistent & conservative phase-field LBM
//  for incompressible two-phase flows.
//
//  Allen-Cahn 序参数方程 + 一致守恒动量通量 NS 耦合.
//
//  Registered as "PhaseField" in ModelRegistry.
// ============================================================================

#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/pipeline/material_spec.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/core/model_registry.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/combinator/add_source.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/chemical_potential_source.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/chemical_potential.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/phase_field_coupling.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/wetting_boundary.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/phase_field_dynamics.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/assert_policy.hpp>

#include <cmath>

namespace opencal
{

template <typename FL, typename SL>
class PhaseFieldModel : public IPhysicsModel
{
public:
    std::string_view name() const override { return "PhaseField"; }
    std::string_view description() const override {
        return "Zhan-Chai-Shi (2022) consistent-conservative phase-field two-phase flow";
    }
    std::vector<int> supported_dimensions() const override { return {2, 3}; }

    // ===================================================================
    //  configure() — 从 YAML 解析 PhaseField 专有参数
    // ===================================================================
    void configure(cfg::View full_config) override
    {
        auto phys = full_config.subobj("Physics");
        cfg::View pv = phys ? *phys : full_config;

        // --- PhaseField 子结构 ---
        auto pf_opt = pv.subobj("PhaseField");
        cfg::View pf = pf_opt ? *pf_opt : pv;

        beta_    = core::get_val_or<double>(pf, "beta", 1.0);
        kappa_   = core::get_val_or<double>(pf, "kappa", 0.01);
        phi_A_   = core::get_val_or<double>(pf, "phi_A", -1.0);
        phi_B_   = core::get_val_or<double>(pf, "phi_B", 1.0);
        M_       = core::get_val_or<double>(pf, "M", 0.1);
        rho_A_   = core::get_val_or<double>(pf, "rho_A", 1.0);
        rho_B_   = core::get_val_or<double>(pf, "rho_B", 1.0);
        nu_A_    = core::get_val_or<double>(pf, "nu_A", 0.0);
        nu_B_    = core::get_val_or<double>(pf, "nu_B", 0.0);
        theta_eq_deg_ = core::get_val_or<double>(pf, "theta_eq", 90.0);

        // Gravity
        auto gx = core::get_val_or<double>(pf, "gravity", 0.0);
        auto gy = core::get_val_or<double>(pf, "gravity", 0.0);
        auto gz = core::get_val_or<double>(pf, "gravity", 0.0);
        gravity_ = -std::sqrt(gx*gx + gy*gy + gz*gz);  // magnitude, sign in direction
        if (std::abs(gy) > std::abs(gx) && std::abs(gy) > std::abs(gz)) gravity_dir_ = 1;
        else if (std::abs(gz) > std::abs(gx)) gravity_dir_ = 2;
        else gravity_dir_ = 0;
        if ((gravity_dir_ == 0 && gx > 0) || (gravity_dir_ == 1 && gy > 0) || (gravity_dir_ == 2 && gz > 0))
            gravity_ = -gravity_;

        consistent_flux_ = core::get_val_or<bool>(pf, "consistent_flux", false);

        // Formulation & Equation (currently informational)
        formulation_ = core::get_val_or<std::string>(pf, "Formulation", "ZhanChaiShi2022");
        equation_    = core::get_val_or<std::string>(pf, "Equation", "AllenCahn");

        // --- Read Re from Physics (shared) ---
        Re_ = core::get_val_or<double>(pv, "Re", 0.0);
        if (Re_ == 0.0) {
            // Try deriving from nu or tau
            nu_f_ = core::get_val_or<double>(pv, "Nu", 0.0);
        }

        OPENCAL_INFO("PhaseField: beta=", beta_, " kappa=", kappa_,
                     " phi_A=", phi_A_, " phi_B=", phi_B_,
                     " M=", M_, " rho_A=", rho_A_, " rho_B=", rho_B_,
                     " theta_eq=", theta_eq_deg_,
                     " formulation=", formulation_, " equation=", equation_);
    }

    // ===================================================================
    //  derive_physics() — 计算格子参数
    // ===================================================================
    PhysicsSpec derive_physics(const GridSpec &grid) const override
    {
        PhysicsSpec ps;
        ps.need_force_field = true;

        double tau_f = 0.58;
        if (Re_ > 0.0) {
            double L_lb = static_cast<double>(std::max<core::Index>(1, grid.Ny));
            double u_lb = 0.05;
            double nu_lb = u_lb * L_lb / Re_;
            tau_f = 0.5 + nu_lb / FL::cs_sq;
        } else if (nu_f_ > 0.0) {
            tau_f = 0.5 + nu_f_ / FL::cs_sq;
        }

        // tau_phi = M/cs² + 0.5
        double tau_phi = M_ / SL::cs_sq + 0.5;
        tau_phi_ = tau_phi;
        omega_phi_ = 1.0 / tau_phi;
        tau_f_ = tau_f;

        ps.tau = static_cast<core::real_t>(tau_f);

        OPENCAL_INFO("PhaseField: tau_f=", tau_f, " tau_phi=", tau_phi,
                     " omega_phi=", omega_phi_);
        return ps;
    }

    void set_L0(double L0) override
    {
        // Re-derive tau if L0 is auto-detected
        if (Re_ > 0.0 && L0 > 0.0) {
            double u_lb = 0.05;
            double nu_phys = nu_f_; // physical viscosity if provided
            if (nu_phys <= 0.0) nu_phys = 1.0;
            double N = L0; // lattice nodes across L0
            double nu_lb = u_lb * L0 / Re_;
            tau_f_ = 0.5 + nu_lb / FL::cs_sq;
        }
    }

    // ===================================================================
    //  distribution_specs() — 声明两个分布
    // ===================================================================
    std::vector<DistributionSpec> distribution_specs() const override
    {
        return {
            // 流体分布 — 动量 NS
            {"fluid", lattice_tag_of<FL>, true, true, {},
             "BGK", tau_f_, 1.0, {}},
            // 序参数分布 — Allen-Cahn 标量
            {"phase_field", lattice_tag_of<SL>, false, true,
             {"order_parameter"}, "PhaseFieldScalar", tau_phi_, 0.0, {}},
        };
    }

    // ===================================================================
    //  coupling_specs() — 声明相场耦合
    // ===================================================================
    std::vector<CouplingSpec> coupling_specs() const override
    {
        return {{"PhaseField", {1}, {0}, {
            {"beta", beta_}, {"kappa", kappa_},
            {"phi_A", phi_A_}, {"phi_B", phi_B_},
            {"rho_A", rho_A_}, {"rho_B", rho_B_},
            {"M", M_}, {"theta_eq", theta_eq_deg_},
            {"gravity", gravity_}, {"gravity_dir", int64_t(gravity_dir_)},
            {"consistent_flux", consistent_flux_}
        }}};
    }

    // ===================================================================
    //  init_fields() — 初始化两个分布
    // ===================================================================
    void init_fields(
        SimulationAssembly &sim,
        const SimulationSpec &spec,
        const std::vector<preprocessing::ZoneDescriptor> & /*zones*/,
        const preprocessing::DistanceField * /*sdf*/) const override
    {
        const auto& pdfs0 = sim.distributions[0].pdf_view<FL>();
        const core::Index num_nodes = static_cast<core::Index>(pdfs0.nx())
                                    * pdfs0.ny() * pdfs0.nz();

        OPENCAL_INFO("init_fields: num_nodes=", num_nodes,
                     " material_ids size=", sim.material_ids.size(),
                     " material_table size=", sim.material_table.size());

        // ── 1) 流体 PDF → equilibrium at rest ──
        {
            ASSERT_ENSURE(sim.distributions.size() >= 2, InvalidArgument, "distributions",
                          "PhaseField: expected >= 2 distributions");
            auto &fd = sim.distributions[0];
            auto &pdfs = fd.pdf_view<FL>();

            core::Vector<core::real_t, FL::D> u_zero{};
            for (core::Index i = 0; i < num_nodes; ++i) {
                // Determine density from material
                core::real_t rho_init = static_cast<core::real_t>(rho_A_);
                int16_t mid = sim.material_ids[i];
                if (mid >= 0 && static_cast<size_t>(mid) < sim.material_table.size()) {
                    const auto &mat = sim.material_table[mid];
                    if (mat.density)
                        rho_init = static_cast<core::real_t>(*mat.density);
                }
                for (int q = 0; q < FL::Q; ++q) {
                    pdfs.f(i, q, 0) = pdfs.f(i, q, 1) =
                        dynamics::compute_feq<FL>(q, rho_init, u_zero);
                }
            }
        }

        // ── 2) 序参数 PDF + φ 标量场 + 动力学 ──
        {
            auto &td = sim.distributions[1];
            auto &pdfs_t = td.pdf_view<SL>();
            auto &phi_view = td.scalar_views.at("order_parameter");

            core::Vector<core::real_t, SL::D> u_zero{};
            for (core::Index i = 0; i < num_nodes; ++i) {
                // Determine φ from material
                core::real_t phi_init = static_cast<core::real_t>(phi_A_);
                int16_t mid = sim.material_ids[i];
                if (mid >= 0 && static_cast<size_t>(mid) < sim.material_table.size()) {
                    const auto &mat = sim.material_table[mid];
                    if (mat.phase_value)
                        phi_init = static_cast<core::real_t>(*mat.phase_value);
                    else if (mat.density) {
                        core::real_t rho = static_cast<core::real_t>(*mat.density);
                        core::real_t range = static_cast<core::real_t>(rho_B_ - rho_A_);
                        if (std::abs(range) > 1e-10)
                            phi_init = static_cast<core::real_t>(phi_A_
                                + (phi_B_ - phi_A_) * (rho - rho_A_) / range);
                    }
                }
                phi_view(i) = phi_init;

                // PDF from equilibrium
                for (int q = 0; q < SL::Q; ++q) {
                    core::real_t geq = compute_geq_scalar<SL>(q, phi_init, u_zero);
                    pdfs_t.f(i, q, 0) = pdfs_t.f(i, q, 1) = geq;
                }
            }

            // ── Create PhaseFieldDynamics manually ──
            // (bypasses ComponentFactory—constructor signature doesn't match
            //  the standard create_scalar_dynamics interface)
            auto &fd = sim.distributions[0];
            ASSERT_ENSURE(fd.macro_view.has_value(), InvalidArgument, "macro_view",
                          "PhaseField: fluid distribution has no macro view");
            td.dynamics = std::make_shared<
                dynamics::phase_field::PhaseFieldDynamics<SL>>(
                pdfs_t, phi_view, *td.force_view,
                *fd.macro_view,
                static_cast<core::real_t>(omega_phi_),
                static_cast<core::real_t>(M_));
        }
    }

    // ===================================================================
    //  assemble() — 注册润湿 BC 后碰撞扫掠
    // ===================================================================
    void assemble(SimulationAssembly &sim,
                  const SimulationSpec & /*spec*/) const override
    {
        if (sim.distributions.size() < 2) return;
        auto &td = sim.distributions[1];

        // Collect solid wall nodes
        std::vector<core::Index> solid_nodes;
        for (auto flag : {core::NodeFlag::SOLID_BOUNCE_BACK, core::NodeFlag::SOLID_CURVED}) {
            auto indices = sim.index_lists->get_nodes(flag);
            solid_nodes.insert(solid_nodes.end(), indices.begin(), indices.end());
        }

        if (!solid_nodes.empty()) {
            auto &pdfs_t = td.pdf_view<SL>();
            const auto &phi_view = td.scalar_views.at("order_parameter");

            core::real_t theta_rad = static_cast<core::real_t>(theta_eq_deg_ * 3.14159265358979323846 / 180.0);

            auto wet_sweep = std::make_shared<
                dynamics::phase_field::PhaseFieldWettingSweep<SL>>(
                pdfs_t, phi_view,
                core::span<const core::Index>(solid_nodes.data(), solid_nodes.size()),
                *sim.flag_field,
                static_cast<core::real_t>(beta_),
                static_cast<core::real_t>(kappa_),
                static_cast<core::real_t>(phi_A_),
                static_cast<core::real_t>(phi_B_),
                theta_rad);

            sim.scheduler->add_post_collision_sweep(std::move(wet_sweep));
            OPENCAL_INFO("PhaseField: registered wetting BC sweep on ",
                         solid_nodes.size(), " solid nodes, theta_eq=", theta_eq_deg_, "°");
        }
    }

private:
    // ===================================================================
    //  标量格子平衡态 (根据格子速度集适配)
    // ===================================================================
    template <typename L>
    static core::real_t compute_geq_scalar(int q, core::real_t phi,
                                           core::Vector<core::real_t, L::D> u)
    {
        core::real_t c_dot_u = 0;
        for (int d = 0; d < L::D; ++d)
            c_dot_u += static_cast<core::real_t>(L::c_at(q, d)) * u[d];
        return L::w_at(q) * phi * (core::real_t(1) + c_dot_u / L::cs_sq);
    }

    // --- PhaseField parameters ---
    double beta_ = 1.0, kappa_ = 0.01;
    double phi_A_ = -1.0, phi_B_ = 1.0;
    double M_ = 0.1;
    double rho_A_ = 1.0, rho_B_ = 1.0;
    double nu_A_ = 0.0, nu_B_ = 0.0;
    double theta_eq_deg_ = 90.0;
    double Re_ = 0.0, nu_f_ = 0.0;
    double gravity_ = 0.0;
    int gravity_dir_ = 1;
    bool consistent_flux_ = false;
    std::string formulation_ = "ZhanChaiShi2022";
    std::string equation_ = "AllenCahn";

    // --- Derived ---
    mutable double tau_f_ = 0.58;
    mutable double tau_phi_ = 0.8, omega_phi_ = 1.25;
};

// ===================================================================
//  Self-registration — 2D and 3D
// ===================================================================
static const ModelRegistrar<PhaseFieldModel<core::lattice::D2Q9, core::lattice::D2Q5>>
    _reg_pf_d2q9_d2q5{"PhaseField", LatticeTag::D2Q9};

static const ModelRegistrar<PhaseFieldModel<core::lattice::D3Q19, core::lattice::D3Q7>>
    _reg_pf_d3q19_d3q7{"PhaseField", LatticeTag::D3Q19};

static const ModelRegistrar<PhaseFieldModel<core::lattice::D3Q27, core::lattice::D3Q7>>
    _reg_pf_d3q27_d3q7{"PhaseField", LatticeTag::D3Q27};

} // namespace opencal
