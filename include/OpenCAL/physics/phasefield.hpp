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
#include <OpenCAL/dynamics/multiphase/phase_field/chemical_potential_ch_source.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/chemical_potential.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/phase_field_coupling.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/wetting_boundary.hpp>
#include <OpenCAL/dynamics/composed_dynamics.hpp>
#include <OpenCAL/dynamics/collision/bgk_collision.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/scalar_bgk_collision.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/zcs_equilibrium.hpp>
#include <OpenCAL/dynamics/extra_data_view.hpp>
#include <OpenCAL/dynamics/extra_data_handles.hpp>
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
        M_       = core::get_val_or<double>(pf, "M", 0.1);
        nu_A_    = core::get_val_or<double>(pf, "nu_A", 0.0);
        nu_B_    = core::get_val_or<double>(pf, "nu_B", 0.0);
        theta_eq_deg_ = core::get_val_or<double>(pf, "theta_eq", 90.0);

        // ── Infer φ_A, φ_B, ρ_A, ρ_B from Materials ──
        if (auto mats = full_config.subobj("Materials")) {
            auto obj = mats->object_view();
            if (obj && *obj) {
                bool first = true;
                for (const auto& [name, val] : (*obj)->props) {
                    auto mat_cfg = mats->subobj(name);
                    if (!mat_cfg) continue;
                    double pv_m = core::get_val_or<double>(*mat_cfg, "phase_value", 0.0);
                    double d_m  = core::get_val_or<double>(*mat_cfg, "density", 1.0);
                    if (first) {
                        phi_A_ = phi_B_ = pv_m;
                        rho_A_ = rho_B_ = d_m;
                        first = false;
                    } else {
                        if (pv_m < phi_A_) { phi_A_ = pv_m; rho_A_ = d_m; }
                        if (pv_m > phi_B_) { phi_B_ = pv_m; rho_B_ = d_m; }
                    }
                }
            }
        }

        // Gravity: vector from unified Physics block [gx, gy, gz]
        {
            auto g = core::get_vec_or<double, 3>(pv, "gravity", {0, 0, 0});
            gravity_[0] = g[0]; gravity_[1] = g[1]; gravity_[2] = g[2];
        }

        // Constant body force (e.g., Poiseuille driving force) from Physics block
        {
            body_force_x_ = 0.0; body_force_y_ = 0.0; body_force_z_ = 0.0;
            if (auto v = pv.lookup("BodyForce")) {
                auto arr = v.value().array_view();
                if (arr) {
                    for (size_t j = 0; j < arr->size() && j < 3; ++j) {
                        auto child = v.value().at(j);
                        double val = child ? core::get_val_or<double>(child.value(), 0.0) : 0.0;
                        if (j == 0) body_force_x_ = val;
                        else if (j == 1) body_force_y_ = val;
                        else body_force_z_ = val;
                    }
                }
            }
        }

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
                     " M=", M_,
                     " theta_eq=", theta_eq_deg_,
                     " formulation=", formulation_, " equation=", equation_);
        OPENCAL_INFO("PhaseField (from Materials): phi_A=", phi_A_, " phi_B=", phi_B_,
                     " rho_A=", rho_A_, " rho_B=", rho_B_,
                     " density_ratio=", (rho_A_ / rho_B_));

        // Parse droplet zone bounds for smooth initialization
        has_droplet_zone_ = false;
        auto zones_opt = full_config.lookup("Zones");
        if (zones_opt) {
            auto arr = zones_opt->array_view();
            if (arr) {
                for (size_t i = 0; i < arr->size(); ++i) {
                    auto zone = zones_opt->at(i);
                    if (zone) {
                        std::string zone_name = core::get_val_or<std::string>(*zone, "name", "");
                        if (zone_name == "droplet") {
                            auto geom = zone->lookup("geometry");
                            if (geom) {
                                std::string geom_type = core::get_val_or<std::string>(*geom, "type", "");
                                if (geom_type == "Box") {
                                    core::Vector<double, 3> d_min = core::get_vec_or<double, 3>(*geom, "min", {0, 0, 0});
                                    core::Vector<double, 3> d_max = core::get_vec_or<double, 3>(*geom, "max", {0, 0, 0});
                                    droplet_min_[0] = d_min[0];
                                    droplet_min_[1] = d_min[1];
                                    droplet_min_[2] = d_min[2];
                                    droplet_max_[0] = d_max[0];
                                    droplet_max_[1] = d_max[1];
                                    droplet_max_[2] = d_max[2];
                                    droplet_geom_type_ = "Box";
                                    has_droplet_zone_ = true;
                                    break;
                                } else if (geom_type == "Cylinder" || geom_type == "Sphere") {
                                    droplet_center_ = core::get_vec_or<double, 3>(*geom, "center", {0.5, 0.5, 0.0});
                                    droplet_radius_ = core::get_val_or<double>(*geom, "radius", 0.25);
                                    droplet_geom_type_ = geom_type;
                                    has_droplet_zone_ = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // ===================================================================
    //  derive_physics() — 计算格子参数
    // ===================================================================
    PhysicsSpec derive_physics(const GridSpec &grid) const override
    {
        PhysicsSpec ps;
        ps.need_force_field = true;

        // Propagate constant body force to pipeline
        if (body_force_x_ != 0.0 || body_force_y_ != 0.0 || body_force_z_ != 0.0)
            ps.body_force = core::Vector<core::real_t, 3>{
                static_cast<core::real_t>(body_force_x_),
                static_cast<core::real_t>(body_force_y_),
                static_cast<core::real_t>(body_force_z_)};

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
        // Select collision type:
        //   consistent_flux → PhaseMRT (MRT multi-relaxation, ZCS equilibrium)
        //   otherwise       → BGK   (standard compressible BGK)
        std::string fluid_collision = consistent_flux_ ? "PhaseMRT" : "BGK";
        return {
            // 流体分布 — 动量 NS
            {"fluid", lattice_tag_of<FL>, true, true, {},
             fluid_collision, tau_f_, 1.0, {}},
            // 序参数分布 — Allen-Cahn 标量 (has_macro_fields=true 用于存储 φ + 平流速度)
            {"phase_field", lattice_tag_of<SL>, true, true,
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
            {"gravity_x", gravity_[0]}, {"gravity_y", gravity_[1]}, {"gravity_z", gravity_[2]},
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

        // ── 1) φ 标量场 + 序参数 PDF（第一遍：只需 φ）──
        // Two-pass: first initialise φ everywhere, then compute ∇ρ for
        // well-balanced fluid PDF init using the fully-populated φ field.
        {
            auto &fd = sim.distributions[0];
            auto &pdfs = fd.pdf_view<FL>();
            auto &td = sim.distributions[1];
            auto &pdfs_t = td.pdf_view<SL>();
            auto &phi_view = td.scalar_views.at("order_parameter");

            core::Vector<core::real_t, FL::D> u_zero{};
            core::Vector<core::real_t, SL::D> u_zero_s{};
            core::real_t dphi = static_cast<core::real_t>(phi_B_ - phi_A_);
            core::real_t drho = static_cast<core::real_t>(rho_B_ - rho_A_);
            core::real_t inv_dphi = (std::abs(dphi) > 1e-12)
                ? core::real_t(1) / dphi : core::real_t(0);

            // ── Pass 1: initialise φ + scalar PDF ──
            for (core::Index i = 0; i < num_nodes; ++i) {
                core::real_t phi_init = static_cast<core::real_t>(phi_A_);
                if (has_droplet_zone_) {
                    int x = static_cast<int>(i % spec.grid.Nx);
                    int y = static_cast<int>((i / spec.grid.Nx) % spec.grid.Ny);
                    core::real_t px = spec.grid.domain_min[0] + static_cast<core::real_t>(x) * spec.grid.dx[0];
                    core::real_t py = spec.grid.domain_min[1] + static_cast<core::real_t>(y) * spec.grid.dx[1];

                    core::real_t W_lattice = std::sqrt(core::real_t(2) * kappa_ / beta_);
                    core::real_t W_phys = W_lattice * spec.grid.dx[0];
                    core::real_t d = 0;

                    if (droplet_geom_type_ == "Cylinder" || droplet_geom_type_ == "Sphere") {
                        // ── Circular / spherical droplet ──
                        core::real_t cx = static_cast<core::real_t>(droplet_center_[0]);
                        core::real_t cy = static_cast<core::real_t>(droplet_center_[1]);
                        core::real_t R  = static_cast<core::real_t>(droplet_radius_);
                        core::real_t rx = px - cx;
                        core::real_t ry = py - cy;
                        if (droplet_geom_type_ == "Sphere") {
                            core::real_t pz = spec.grid.domain_min[2]
                                + static_cast<core::real_t>(static_cast<int>(i / (spec.grid.Nx * spec.grid.Ny))) * spec.grid.dx[2];
                            core::real_t cz = static_cast<core::real_t>(droplet_center_[2]);
                            core::real_t rz = pz - cz;
                            d = std::sqrt(rx*rx + ry*ry + rz*rz) - R;
                        } else {
                            d = std::sqrt(rx*rx + ry*ry) - R;
                        }
                    } else {
                        // ── Rounded-box droplet (original Box logic) ──
                        core::real_t xmin = droplet_min_[0];
                        core::real_t xmax = droplet_max_[0];
                        core::real_t ymin = droplet_min_[1];
                        core::real_t ymax = droplet_max_[1];
                        core::real_t X_c = 0.5 * (xmin + xmax);
                        core::real_t Y_c = 0.5 * (ymin + ymax);
                        core::real_t b_x = 0.5 * (xmax - xmin);
                        core::real_t b_y = 0.5 * (ymax - ymin);
                        core::real_t R_round = W_phys * 0.5;
                        core::real_t b_prime_x = b_x - R_round;
                        core::real_t b_prime_y = b_y - R_round;
                        core::real_t dx_val = std::abs(px - X_c) - b_prime_x;
                        core::real_t dy_val = std::abs(py - Y_c) - b_prime_y;
                        if (dx_val <= 0 && dy_val <= 0) {
                            d = std::max(dx_val, dy_val) - R_round;
                        } else {
                            core::real_t mx = std::max(dx_val, core::real_t(0));
                            core::real_t my = std::max(dy_val, core::real_t(0));
                            d = std::sqrt(mx*mx + my*my) - R_round;
                        }
                    }

                    // Tanh profile: phi(d) = (phi_A + phi_B)/2 + (phi_B - phi_A)/2 * tanh(2 * d / W_phys)
                    phi_init = 0.5 * (phi_A_ + phi_B_) + 0.5 * (phi_B_ - phi_A_) * std::tanh(core::real_t(2) * d / W_phys);
                } else {
                    int16_t mid = sim.material_ids[i];
                    if (mid >= 0 && static_cast<size_t>(mid) < sim.material_table.size()) {
                        const auto &mat = sim.material_table[mid];
                        if (mat.phase_value)
                            phi_init = static_cast<core::real_t>(*mat.phase_value);
                        else if (mat.density) {
                            core::real_t rho = static_cast<core::real_t>(*mat.density);
                            if (std::abs(drho) > 1e-10)
                                phi_init = static_cast<core::real_t>(phi_A_
                                    + dphi * (rho - rho_A_) / drho);
                        }
                    }
                }
                phi_view(i) = phi_init;
                // Scalar PDF — linear equilibrium at u=0
                for (int q = 0; q < SL::Q; ++q) {
                    core::real_t geq = compute_geq_scalar<SL>(q, phi_init, u_zero_s);
                    pdfs_t.f(i, q, 0) = pdfs_t.f(i, q, 1) = geq;
                }
            } // ── End Pass 1 ──

            // ── Pass 1.5: tanh smoothing at material interfaces (non-droplet cases) ──
            // When no "droplet" zone exists, φ is a step function from the material
            // table.  Detect fluid-fluid material boundaries and smooth them with
            // tanh profiles so the phase-field dynamics see a physically correct
            // diffuse interface from the first time step.
            if (!has_droplet_zone_) {
                const core::Index Nx = spec.grid.Nx;
                const core::Index Ny = spec.grid.Ny;
                core::real_t W_lattice = std::sqrt(core::real_t(2) * kappa_ / beta_);
                core::real_t W_phys = W_lattice * spec.grid.dx[0];
                core::real_t smoothing_radius = core::real_t(3) * W_phys;

                // Detect horizontal material changes (per x-column, first y-interface)
                std::vector<int> h_iface_y(static_cast<size_t>(Nx), -1);
                for (core::Index xi = 0; xi < Nx; ++xi) {
                    for (core::Index yi = 0; yi < Ny - 1; ++yi) {
                        int16_t m0 = sim.material_ids[yi * Nx + xi];
                        int16_t m1 = sim.material_ids[(yi + 1) * Nx + xi];
                        if (m0 >= 0 && m1 >= 0 && m0 != m1
                            && static_cast<size_t>(m0) < sim.material_table.size()
                            && static_cast<size_t>(m1) < sim.material_table.size()
                            && sim.material_table[m0].phase_value
                            && sim.material_table[m1].phase_value) {
                            h_iface_y[static_cast<size_t>(xi)] = static_cast<int>(yi);
                            break;
                        }
                    }
                }

                // Detect vertical material changes (per y-row, first x-interface)
                std::vector<int> v_iface_x(static_cast<size_t>(Ny), -1);
                for (core::Index yi = 0; yi < Ny; ++yi) {
                    for (core::Index xi = 0; xi < Nx - 1; ++xi) {
                        int16_t m0 = sim.material_ids[yi * Nx + xi];
                        int16_t m1 = sim.material_ids[yi * Nx + xi + 1];
                        if (m0 >= 0 && m1 >= 0 && m0 != m1
                            && static_cast<size_t>(m0) < sim.material_table.size()
                            && static_cast<size_t>(m1) < sim.material_table.size()
                            && sim.material_table[m0].phase_value
                            && sim.material_table[m1].phase_value) {
                            v_iface_x[static_cast<size_t>(yi)] = static_cast<int>(xi);
                            break;
                        }
                    }
                }

                int n_h = 0, n_v = 0;
                for (core::Index xi = 0; xi < Nx; ++xi)
                    if (h_iface_y[static_cast<size_t>(xi)] >= 0) ++n_h;
                for (core::Index yi = 0; yi < Ny; ++yi)
                    if (v_iface_x[static_cast<size_t>(yi)] >= 0) ++n_v;

                if (n_h > 0 || n_v > 0) {
                    OPENCAL_INFO("init_fields: detected ", n_h, " horizontal + ",
                                 n_v, " vertical interface(s); applying tanh smoothing (W=",
                                 W_lattice, " lu)");

                    for (core::Index i = 0; i < num_nodes; ++i) {
                        int xi = static_cast<int>(i % Nx);
                        int yi = static_cast<int>((i / Nx) % Ny);
                        core::real_t px = spec.grid.domain_min[0]
                            + (static_cast<core::real_t>(xi) + core::real_t(0.5)) * spec.grid.dx[0];
                        core::real_t py = spec.grid.domain_min[1]
                            + (static_cast<core::real_t>(yi) + core::real_t(0.5)) * spec.grid.dx[1];

                        core::real_t min_d = smoothing_radius + W_phys;  // sentinel

                        // Nearest horizontal interface for this column
                        int iy = h_iface_y[static_cast<size_t>(xi)];
                        if (iy >= 0) {
                            core::real_t y_iface = spec.grid.domain_min[1]
                                + (static_cast<core::real_t>(iy) + core::real_t(1)) * spec.grid.dx[1];
                            min_d = py - y_iface;
                        }

                        // Nearest vertical interface for this row
                        int ix = v_iface_x[static_cast<size_t>(yi)];
                        if (ix >= 0) {
                            core::real_t x_iface = spec.grid.domain_min[0]
                                + (static_cast<core::real_t>(ix) + core::real_t(1)) * spec.grid.dx[0];
                            core::real_t dx = px - x_iface;
                            if (std::abs(dx) < std::abs(min_d)) min_d = dx;
                        }

                        if (std::abs(min_d) < smoothing_radius) {
                            core::real_t phi_smooth = core::real_t(0.5) * (phi_A_ + phi_B_)
                                + core::real_t(0.5) * (phi_B_ - phi_A_)
                                * std::tanh(core::real_t(2) * min_d / W_phys);
                            phi_view(i) = phi_smooth;
                        }
                    }
                }
            }

            // ── Pass 2: exact well-balanced fluid PDF init ──
            // f_i(x, 0) = w_i · ρ(φ(x + c_i))  — exact, no Taylor expansion.
            // After streaming: Σ f_in_i = ρ(x), Σ c_i·f_in_i = 0 (exact).
            // This is valid for any interface smoothness and any density ratio.
            {
                const core::Index Nx = spec.grid.Nx;
                const core::Index Ny = spec.grid.Ny;
                const core::Index Nz = spec.grid.Nz;
                const bool per_x = spec.grid.per_x;
                const bool per_y = spec.grid.per_y;
                const bool per_z = spec.grid.per_z;
                const core::real_t phi_min = std::min(
                    static_cast<core::real_t>(phi_A_),
                    static_cast<core::real_t>(phi_B_));
                const core::real_t phi_max = std::max(
                    static_cast<core::real_t>(phi_A_),
                    static_cast<core::real_t>(phi_B_));

                for (core::Index i = 0; i < num_nodes; ++i) {
                    int xi = static_cast<int>(i % Nx);
                    int yi = static_cast<int>((i / Nx) % Ny);
                    int zi = static_cast<int>(i / (Nx * Ny));

                    for (int q = 0; q < FL::Q; ++q) {
                        // Neighbour coordinate with proper per-axis boundary
                        int xn = xi + FL::c_at(q, 0);
                        int yn = yi + FL::c_at(q, 1);
                        int zn = zi + ((FL::D >= 3) ? FL::c_at(q, 2) : 0);
                        if (per_x) xn = (xn + static_cast<int>(Nx)) % static_cast<int>(Nx);
                        else        xn = std::clamp(xn, 0, static_cast<int>(Nx) - 1);
                        if (per_y) yn = (yn + static_cast<int>(Ny)) % static_cast<int>(Ny);
                        else        yn = std::clamp(yn, 0, static_cast<int>(Ny) - 1);
                        if (per_z) zn = (zn + static_cast<int>(Nz)) % static_cast<int>(Nz);
                        else        zn = std::clamp(zn, 0, static_cast<int>(Nz) - 1);

                        core::Index ni = (static_cast<core::Index>(zn) * Ny
                            + static_cast<core::Index>(yn)) * Nx
                            + static_cast<core::Index>(xn);

                        core::real_t phi_n = phi_view(ni);
                        core::real_t phi_n_clamped = std::clamp(
                            static_cast<core::real_t>(phi_n), phi_min, phi_max);
                        core::real_t rho_n = static_cast<core::real_t>(rho_A_)
                            + drho * (phi_n_clamped - static_cast<core::real_t>(phi_A_)) * inv_dphi;

                        if (consistent_flux_) {
                            // ZCS eq at u=0: g_q = α_q(p) = w_q·p/c_s² (q≠0),
                            //   g_0 = (w_0-1)·p/c_s² + ρ_0 (ρ_0=0).
                            // With p = ρ_n·c_s²: α_q = w_q·ρ_n (q≠0),
                            //   α_0 = (w_0-1)·ρ_n.
                            // Well-balanced: after streaming, Σf_in=0, j=0.
                            core::real_t g_init;
                            if (q == 0)
                                g_init = (FL::w_at(0) - core::real_t(1)) * rho_n;
                            else
                                g_init = FL::w_at(q) * rho_n;
                            pdfs.f(i, q, 0) = pdfs.f(i, q, 1) = g_init;
                        } else {
                            // Standard BGK well-balanced init:
                            //   g_i(x,0) = w_i · ρ(φ(x + c_i))
                            // After streaming: Σ f_in = ρ(x), Σ c_i f_in = 0 (exact).
                            pdfs.f(i, q, 0) = pdfs.f(i, q, 1) = FL::w_at(q) * rho_n;
                        }
                    }
                }
            } // ── End Pass 2 ──

            // ── Init-field diagnostics ──
            {
                core::real_t phi_min = phi_view(0), phi_max = phi_view(0);
                core::real_t phi_sum = 0;
                for (core::Index i = 0; i < num_nodes; ++i) {
                    core::real_t p = phi_view(i);
                    if (p < phi_min) phi_min = p;
                    if (p > phi_max) phi_max = p;
                    phi_sum += p;
                }
                OPENCAL_INFO("init_fields: phi range [", phi_min, ", ", phi_max, "]",
                             " mean=", phi_sum / static_cast<core::real_t>(num_nodes));

                // Check fluid PDF for potential stability issues
                core::real_t f_min = pdfs.f(0, 0, 0), f_max = pdfs.f(0, 0, 0);
                for (core::Index i = 0; i < num_nodes; ++i) {
                    for (int q = 0; q < FL::Q; ++q) {
                        core::real_t fv = pdfs.f(i, q, 0);
                        if (fv < f_min) f_min = fv;
                        if (fv > f_max) f_max = fv;
                    }
                }
                OPENCAL_INFO("init_fields: fluid f range [", f_min, ", ", f_max, "]");
                if (f_min <= static_cast<core::real_t>(0)) {
                    OPENCAL_WARN("init_fields: negative or zero fluid PDF values detected"
                                 " -- simulation may diverge");
                }
            }
        }

        // ── 3) 序参数动力学 ──
        {
            auto &td = sim.distributions[1];
            auto &pdfs_t = td.pdf_view<SL>();
            auto &phi_view = td.scalar_views.at("order_parameter");

            // ── Configure ExtraDataView + ComposedDynamics (replaces PhaseFieldDynamics) ──
            auto &fd = sim.distributions[0];
            ASSERT_ENSURE(fd.macro_view.has_value(), InvalidArgument, "macro_view",
                          "PhaseField: fluid distribution has no macro view");
            ASSERT_ENSURE(td.macro_view.has_value(), InvalidArgument, "macro_view",
                          "PhaseField: scalar distribution has no macro view");
            ASSERT_ENSURE(td.force_view.has_value(), InvalidArgument, "force_view",
                          "PhaseField: scalar distribution has no force view");

            // Build ExtraDataView for the scalar distribution
            auto& extra = td.extra_data;
            extra.reg_scalar_out("order_parameter", &phi_view);

            // λn: D components point directly to ForceView's internal data (zero copy)
            for (int d = 0; d < SL::D; ++d) {
                std::string comp_name = "lambda_n_" + std::to_string(d);
                extra.reg_scalar_in_ptr(comp_name, td.force_view->component_data(d));
            }

            // Advection velocity source: fluid distribution's MacroView
            int adv_handle = extra.reg_macro("advection_velocity", &*fd.macro_view);

            // Create ComposedDynamics with scalar collision + source term.
            // AC: ChemicalPotentialSource (λn)  /  CH: ChemicalPotentialCHSource (∇μ)
            if (equation_ == "CahnHilliard") {
                using ScalarCollisionCH = dynamics::AddSource<
                    dynamics::ScalarBgkCollision<SL>,
                    dynamics::ChemicalPotentialCHSource<SL>, SL>;
                using ScalarDynamicsCH = dynamics::ComposedDynamics<SL, ScalarCollisionCH>;

                auto scalar_dyn = std::make_shared<ScalarDynamicsCH>(
                    pdfs_t, *td.macro_view,
                    static_cast<core::real_t>(omega_phi_));
                scalar_dyn->set_extra_data(&extra);
                scalar_dyn->collision().set_advection_macro_handle(adv_handle);
                scalar_dyn->collision().source_scheme_.M = static_cast<core::real_t>(M_);
                td.dynamics = std::move(scalar_dyn);

                // Register ∇μ channels for CH source
                constexpr int D = SL::D;
                for (int d = D; d < 3; ++d) {
                    extra.reg_scalar_in_ptr("_pad_ln_gm", nullptr);
                }
                // Note: GRAD_MU handles are registered by interaction_registry
                // after the coupling is created. The coupling writes ∇μ data,
                // and the CH source reads it via extra->scalar_in_ptr(GRAD_MU+d).
            } else {
                using ScalarCollisionAC = dynamics::AddSource<
                    dynamics::ScalarBgkCollision<SL>,
                    dynamics::ChemicalPotentialSource<SL>, SL>;
                using ScalarDynamicsAC = dynamics::ComposedDynamics<SL, ScalarCollisionAC>;

                auto scalar_dyn = std::make_shared<ScalarDynamicsAC>(
                    pdfs_t, *td.macro_view,
                    static_cast<core::real_t>(omega_phi_));
                scalar_dyn->set_extra_data(&extra);
                scalar_dyn->collision().set_advection_macro_handle(adv_handle);
                scalar_dyn->collision().source_scheme_.M = static_cast<core::real_t>(M_);
                td.dynamics = std::move(scalar_dyn);
            }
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

        // Note: ExtraDataView for fluid distribution is auto-connected
        // by the pipeline (simulation.cpp) via d.dynamics->set_extra_data(&d.extra_data).
        // For ZCS mode, the coupling (interaction_registry.cpp) registers
        // m^(φC) and ∇ρ into fd.extra_data during coupling creation.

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
    core::Vector<double, 3> gravity_{0, 0, 0};
    double body_force_x_ = 0.0, body_force_y_ = 0.0, body_force_z_ = 0.0;
    bool consistent_flux_ = false;
    std::string formulation_ = "ZhanChaiShi2022";
    std::string equation_ = "AllenCahn";

    // --- Droplet zone bounds for smooth initialization ---
    bool has_droplet_zone_ = false;
    std::string droplet_geom_type_ = "Box";
    core::Vector<double, 3> droplet_min_{};
    core::Vector<double, 3> droplet_max_{};
    core::Vector<double, 3> droplet_center_{};
    double droplet_radius_ = 0.25;

    // --- Derived ---
    mutable double tau_f_ = 0.58;
    mutable double tau_phi_ = 0.8, omega_phi_ = 1.25;
};

// ===================================================================
//  Self-registration — 2D and 3D
// ===================================================================
static const ModelRegistrar<PhaseFieldModel<core::lattice::D2Q9, core::lattice::D2Q9>>
    _reg_pf_d2q9_d2q9{"PhaseField", LatticeTag::D2Q9};

static const ModelRegistrar<PhaseFieldModel<core::lattice::D3Q19, core::lattice::D3Q19>>
    _reg_pf_d3q19_d3q19{"PhaseField", LatticeTag::D3Q19};

static const ModelRegistrar<PhaseFieldModel<core::lattice::D3Q27, core::lattice::D3Q27>>
    _reg_pf_d3q27_d3q27{"PhaseField", LatticeTag::D3Q27};

} // namespace opencal
