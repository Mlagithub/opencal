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

#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/dynamics/channel.hpp>
#include <OpenCAL/dynamics/collision/pdf/bgk_collision.hpp>
#include <OpenCAL/dynamics/combinator/add_source.hpp>
#include <OpenCAL/dynamics/composed_collision.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/chemical_potential.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/chemical_potential_source.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/phase_field_coupling.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/scalar_bgk_collision.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/wetting_boundary.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/zcs_equilibrium.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/distribution_spec.hpp>
#include <OpenCAL/pipeline/material_spec.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/pipeline/state_factory.hpp>
#include <OpenCAL/scheme/pdf_scheme.hpp>

#include <paramweave/parameter.h>

#include <cmath>

namespace opencal
{

    template <typename FL, typename SL> class PhaseFieldModel : public IPhysicsModel
    {
      public:
        std::string_view name() const override
        {
            return "PhaseField";
        }
        std::string_view description() const override
        {
            return "Zhan-Chai-Shi (2022) consistent-conservative phase-field two-phase flow";
        }
        std::vector<int> supported_dimensions() const override
        {
            return {2, 3};
        }

        ModelDefinition definition() const override
        {
            return {"PhaseField",
                    {{"fluid", BlockKind::Fluid, lattice_tag_of<FL>, {}, true, true, "BGK"},
                     {"phase_field",
                      BlockKind::Scalar,
                      lattice_tag_of<SL>,
                      {"order_parameter"},
                      true,
                      true,
                      "PhaseFieldScalar"}}};
        }

        // ===================================================================
        //  configure() — 从 YAML 解析 PhaseField 专有参数
        // ===================================================================
        void configure(cfg::View full_config) override
        {
            auto phys = paramweave::get_if_present<paramweave::PhysicsKey>(full_config);
            cfg::View pv = phys ? *phys : full_config;

            // --- PhaseField 子结构 ---
            auto pf_opt = paramweave::get_if_present<paramweave::PhysicsPhasefieldKey>(pv);
            cfg::View pf = pf_opt ? *pf_opt : pv;

            beta_ = paramweave::get_or_default<paramweave::PhysicsPhasefieldBetaKey>(pf);
            kappa_ = paramweave::get_or_default<paramweave::PhysicsPhasefieldKappaKey>(pf);
            M_ = paramweave::get_or_default<paramweave::PhysicsPhasefieldMKey>(pf);
            theta_eq_deg_ = paramweave::get_or_default<paramweave::PhysicsPhasefieldThetaEqKey>(pf);

            // ── Infer φ_A, φ_B, ρ_A, ρ_B from Materials ──
            if (auto mats = paramweave::get_if_present<paramweave::MaterialsKey>(full_config))
            {
                auto obj = mats->object_view();
                if (obj && *obj)
                {
                    bool first = true;
                    for (const auto &entry : (*obj)->props)
                    {
                        auto sub = std::get_if<std::shared_ptr<const cfg::Object>>(&entry.second);
                        if (!sub || !*sub)
                            continue;
                        const cfg::View mat_cfg(*sub);
                        double pv_m =
                            paramweave::get_if_present<paramweave::MaterialsAnyPhaseValueKey>(
                                mat_cfg)
                                .value_or(0.0);
                        double d_m =
                            paramweave::get_if_present<paramweave::MaterialsAnyDensityKey>(mat_cfg)
                                .value_or(1.0);
                        if (first)
                        {
                            phi_A_ = phi_B_ = pv_m;
                            rho_A_ = rho_B_ = d_m;
                            first = false;
                        }
                        else
                        {
                            if (pv_m < phi_A_)
                            {
                                phi_A_ = pv_m;
                                rho_A_ = d_m;
                            }
                            if (pv_m > phi_B_)
                            {
                                phi_B_ = pv_m;
                                rho_B_ = d_m;
                            }
                        }
                    }
                }
            }

            // Gravity: vector from unified Physics block [gx, gy, gz]
            {
                const auto gravity_cfg =
                    paramweave::get_or_default<paramweave::PhysicsGravityKey>(pv);
                gravity_[0] = 0.0;
                gravity_[1] = 0.0;
                gravity_[2] = 0.0;
                if (!gravity_cfg.is_number)
                {
                    for (std::size_t j = 0; j < gravity_cfg.values.size() && j < 3; ++j)
                        gravity_[j] = gravity_cfg.values[j];
                }
            }

            // Constant body force (e.g., Poiseuille driving force) from Physics block
            {
                const auto body_force =
                    paramweave::get_or_default<paramweave::PhysicsBodyforceKey>(pv);
                body_force_x_ = body_force.size() > 0 ? body_force[0] : 0.0;
                body_force_y_ = body_force.size() > 1 ? body_force[1] : 0.0;
                body_force_z_ = body_force.size() > 2 ? body_force[2] : 0.0;
            }

            consistent_flux_ =
                paramweave::get_or_default<paramweave::PhysicsPhasefieldConsistentFluxKey>(pf);

            // Equation selection (AllenCahn / CahnHilliard)
            equation_ = paramweave::get_or_default<paramweave::PhysicsPhasefieldEquationKey>(pf);

            // --- Viscosity comes from the shared unit system (Config::units) ---
            // Physics.Re is the only input; tau is applied in initialize_fields().

            OPENCAL_INFO("PhaseField: beta=", beta_, " kappa=", kappa_, " M=", M_,
                         " theta_eq=", theta_eq_deg_, " equation=", equation_);
            OPENCAL_INFO("PhaseField (from Materials): phi_A=", phi_A_, " phi_B=", phi_B_,
                         " rho_A=", rho_A_, " rho_B=", rho_B_,
                         " density_ratio=", (rho_A_ / rho_B_));

            // Parse droplet zone bounds for smooth initialization
            has_droplet_zone_ = false;
            if (auto zones_opt = paramweave::get_if_present<paramweave::ZonesKey>(full_config))
            {
                auto arr = zones_opt->array_view();
                if (arr)
                {
                    for (size_t i = 0; i < arr->size(); ++i)
                    {
                        auto zone_opt = zones_opt->at(i);
                        if (!zone_opt)
                            continue;
                        const cfg::View zone = zone_opt.value();
                        const std::string zone_name =
                            paramweave::get_if_present<paramweave::ZonesAnyNameKey>(zone).value_or(
                                "");
                        if (zone_name != "droplet")
                            continue;
                        if (!paramweave::get_if_present<paramweave::ZonesAnyGeometryKey>(zone))
                            continue;
                        const std::string geom_type =
                            paramweave::get_if_present<paramweave::ZonesAnyGeometryTypeKey>(zone)
                                .value_or("");
                        if (geom_type == "Box")
                        {
                            const auto d_min = core::Vector<double, 3>::from_config(
                                paramweave::get_if_present<paramweave::ZonesAnyGeometryMinKey>(zone)
                                    .value_or(std::vector<double>{}));
                            const auto d_max = core::Vector<double, 3>::from_config(
                                paramweave::get_if_present<paramweave::ZonesAnyGeometryMaxKey>(zone)
                                    .value_or(std::vector<double>{}));
                            droplet_min_[0] = d_min[0];
                            droplet_min_[1] = d_min[1];
                            droplet_min_[2] = d_min[2];
                            droplet_max_[0] = d_max[0];
                            droplet_max_[1] = d_max[1];
                            droplet_max_[2] = d_max[2];
                            droplet_geom_type_ = "Box";
                            has_droplet_zone_ = true;
                            break;
                        }
                        else if (geom_type == "Cylinder" || geom_type == "Sphere")
                        {
                            droplet_center_ = core::Vector<double, 3>::from_config(
                                paramweave::get_if_present<paramweave::ZonesAnyGeometryCenterKey>(
                                    zone)
                                    .value_or(std::vector<double>{0.5, 0.5, 0.0}));
                            droplet_radius_ =
                                paramweave::get_if_present<paramweave::ZonesAnyGeometryRadiusKey>(
                                    zone)
                                    .value_or(0.25);
                            droplet_geom_type_ = geom_type;
                            has_droplet_zone_ = true;
                            break;
                        }
                    }
                }
            }
        }

        // ===================================================================
        //  initialize_fields() — 写初值、绑定通道（分配/方案由 pipeline 负责）
        // ===================================================================
        LatticeTag primary_lattice() const override
        {
            return lattice_tag_of<FL>;
        }

        std::vector<CouplingSpec> coupling_specs() const override
        {
            PhaseFieldCoupling spec;
            spec.source = 1;
            spec.target = 0;
            spec.beta = beta_;
            spec.kappa = kappa_;
            spec.phi_A = phi_A_;
            spec.phi_B = phi_B_;
            spec.rho_A = rho_A_;
            spec.rho_B = rho_B_;
            spec.gravity = {static_cast<core::real_t>(gravity_[0]),
                            static_cast<core::real_t>(gravity_[1]),
                            static_cast<core::real_t>(gravity_[2])};
            spec.mobility = M_;
            spec.consistent_flux = consistent_flux_;
            spec.equation = equation_;
            return {spec};
        }

        std::vector<ScalarBoundarySpec> scalar_boundaries() const override
        {
            PhaseFieldWettingSpec spec;
            spec.block = "phase_field";
            spec.beta = static_cast<core::real_t>(beta_);
            spec.kappa = static_cast<core::real_t>(kappa_);
            spec.phi_A = static_cast<core::real_t>(phi_A_);
            spec.phi_B = static_cast<core::real_t>(phi_B_);
            spec.theta_rad =
                static_cast<core::real_t>(theta_eq_deg_ * 3.14159265358979323846 / 180.0);
            return {spec};
        }

        void initialize_fields(SimulationAssembly::BlockState &blk,
                               const pipeline::BlockMap &blocks, const Config &spec,
                               const std::vector<preprocessing::ZoneDescriptor> & /*zones*/,
                               const preprocessing::DistanceField * /*sdf*/) const override
        {
            // Derive tau values.  Viscosity comes from the shared unit system:
            // Physics.Re (with ReLength, default L0) is the only input.
            const core::UnitSystem &units = spec.units;
            ASSERT_ENSURE(units.resolved(), ConfigValidationFailed, "Physics.Re",
                          "PhaseField: Physics.Re (with Physics.ReLength or "
                          "Physics.L0) is required");
            const double tau_f = units.tau();
            double tau_phi = M_ / SL::cs_sq + 0.5;
            tau_f_ = tau_f;
            tau_phi_ = tau_phi;
            omega_phi_ = 1.0 / tau_phi;

            std::string fluid_collision = consistent_flux_ ? "PhaseMRT" : "BGK";
            auto &fd = *blocks.at("fluid");
            fd.tau = static_cast<core::real_t>(tau_f);
            fd.collision_type = fluid_collision;

            auto &td = *blocks.at("phase_field");
            td.tau = static_cast<core::real_t>(tau_phi);
            td.collision_type = "PhaseFieldScalar";

            const auto &pdfs0 = fd.pdf_view<FL>();
            const core::Index num_nodes = spec.grid.num_nodes();

            OPENCAL_INFO("init_fields: num_nodes=", num_nodes,
                         " material_ids size=", blk.material_ids.size(), " material_table size=",
                         blk.material_table ? blk.material_table->size() : 0u);

            // ── 1) φ 标量场 + 序参数 PDF（第一遍：只需 φ）──
            // Two-pass: first initialise φ everywhere, then compute ∇ρ for
            // well-balanced fluid PDF init using the fully-populated φ field.
            {
                auto &fd = blk.distributions[0];
                auto &pdfs = fd.pdf_view<FL>();
                auto &td = blk.distributions[1];
                auto &pdfs_t = td.pdf_view<SL>();
                auto &phi_view = td.scalar_views.at("order_parameter");

                core::Vector<core::real_t, FL::D> u_zero{};
                core::Vector<core::real_t, SL::D> u_zero_s{};
                core::real_t dphi = static_cast<core::real_t>(phi_B_ - phi_A_);
                core::real_t drho = static_cast<core::real_t>(rho_B_ - rho_A_);
                core::real_t inv_dphi =
                    (std::abs(dphi) > 1e-12) ? core::real_t(1) / dphi : core::real_t(0);

                // ── Pass 1: initialise φ + scalar PDF ──
                for (core::Index i = 0; i < num_nodes; ++i)
                {
                    core::real_t phi_init = static_cast<core::real_t>(phi_A_);
                    if (has_droplet_zone_)
                    {
                        int x = static_cast<int>(i % spec.grid.Nx);
                        int y = static_cast<int>((i / spec.grid.Nx) % spec.grid.Ny);
                        core::real_t px = spec.grid.domain_min[0] +
                                          static_cast<core::real_t>(x) * spec.grid.dx[0];
                        core::real_t py = spec.grid.domain_min[1] +
                                          static_cast<core::real_t>(y) * spec.grid.dx[1];

                        core::real_t W_lattice = std::sqrt(core::real_t(2) * kappa_ / beta_);
                        core::real_t W_phys = W_lattice * spec.grid.dx[0];
                        core::real_t d = 0;

                        if (droplet_geom_type_ == "Cylinder" || droplet_geom_type_ == "Sphere")
                        {
                            // ── Circular / spherical droplet ──
                            core::real_t cx = static_cast<core::real_t>(droplet_center_[0]);
                            core::real_t cy = static_cast<core::real_t>(droplet_center_[1]);
                            core::real_t R = static_cast<core::real_t>(droplet_radius_);
                            core::real_t rx = px - cx;
                            core::real_t ry = py - cy;
                            if (droplet_geom_type_ == "Sphere")
                            {
                                core::real_t pz = spec.grid.domain_min[2] +
                                                  static_cast<core::real_t>(static_cast<int>(
                                                      i / (spec.grid.Nx * spec.grid.Ny))) *
                                                      spec.grid.dx[2];
                                core::real_t cz = static_cast<core::real_t>(droplet_center_[2]);
                                core::real_t rz = pz - cz;
                                d = std::sqrt(rx * rx + ry * ry + rz * rz) - R;
                            }
                            else
                            {
                                d = std::sqrt(rx * rx + ry * ry) - R;
                            }
                        }
                        else
                        {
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
                            if (dx_val <= 0 && dy_val <= 0)
                            {
                                d = std::max(dx_val, dy_val) - R_round;
                            }
                            else
                            {
                                core::real_t mx = std::max(dx_val, core::real_t(0));
                                core::real_t my = std::max(dy_val, core::real_t(0));
                                d = std::sqrt(mx * mx + my * my) - R_round;
                            }
                        }

                        // Tanh profile: phi(d) = (phi_A + phi_B)/2 + (phi_B - phi_A)/2 * tanh(2 * d / W_phys)
                        phi_init =
                            0.5 * (phi_A_ + phi_B_) +
                            0.5 * (phi_B_ - phi_A_) * std::tanh(core::real_t(2) * d / W_phys);
                    }
                    else
                    {
                        int16_t mid = blk.material_ids[i];
                        if (mid >= 0 && blk.material_table &&
                            static_cast<size_t>(mid) < blk.material_table->size())
                        {
                            const auto &mat = (*blk.material_table)[mid];
                            if (mat.phase_value)
                                phi_init = static_cast<core::real_t>(*mat.phase_value);
                            else if (mat.density)
                            {
                                core::real_t rho = static_cast<core::real_t>(*mat.density);
                                if (std::abs(drho) > 1e-10)
                                    phi_init = static_cast<core::real_t>(
                                        phi_A_ + dphi * (rho - rho_A_) / drho);
                            }
                        }
                    }
                    phi_view(i) = phi_init;
                    // Scalar PDF — linear equilibrium at u=0
                    for (int q = 0; q < SL::Q; ++q)
                    {
                        core::real_t geq = compute_geq_scalar<SL>(q, phi_init, u_zero_s);
                        pdfs_t.write(i, q, 0) = geq;
                    }
                } // ── End Pass 1 ──

                // ── Pass 1.5: tanh smoothing at material interfaces (non-droplet cases) ──
                // When no "droplet" zone exists, φ is a step function from the material
                // table.  Detect fluid-fluid material boundaries and smooth them with
                // tanh profiles so the phase-field dynamics see a physically correct
                // diffuse interface from the first time step.
                if (!has_droplet_zone_)
                {
                    const core::Index Nx = spec.grid.Nx;
                    const core::Index Ny = spec.grid.Ny;
                    core::real_t W_lattice = std::sqrt(core::real_t(2) * kappa_ / beta_);
                    core::real_t W_phys = W_lattice * spec.grid.dx[0];
                    core::real_t smoothing_radius = core::real_t(3) * W_phys;

                    // Detect horizontal material changes (per x-column, first y-interface)
                    std::vector<int> h_iface_y(static_cast<size_t>(Nx), -1);
                    for (core::Index xi = 0; xi < Nx; ++xi)
                    {
                        for (core::Index yi = 0; yi < Ny - 1; ++yi)
                        {
                            int16_t m0 = blk.material_ids[yi * Nx + xi];
                            int16_t m1 = blk.material_ids[(yi + 1) * Nx + xi];
                            if (m0 >= 0 && m1 >= 0 && m0 != m1 && blk.material_table &&
                                static_cast<size_t>(m0) < blk.material_table->size() &&
                                static_cast<size_t>(m1) < blk.material_table->size() &&
                                (*blk.material_table)[m0].phase_value &&
                                (*blk.material_table)[m1].phase_value)
                            {
                                h_iface_y[static_cast<size_t>(xi)] = static_cast<int>(yi);
                                break;
                            }
                        }
                    }

                    // Detect vertical material changes (per y-row, first x-interface)
                    std::vector<int> v_iface_x(static_cast<size_t>(Ny), -1);
                    for (core::Index yi = 0; yi < Ny; ++yi)
                    {
                        for (core::Index xi = 0; xi < Nx - 1; ++xi)
                        {
                            int16_t m0 = blk.material_ids[yi * Nx + xi];
                            int16_t m1 = blk.material_ids[yi * Nx + xi + 1];
                            if (m0 >= 0 && m1 >= 0 && m0 != m1 && blk.material_table &&
                                static_cast<size_t>(m0) < blk.material_table->size() &&
                                static_cast<size_t>(m1) < blk.material_table->size() &&
                                (*blk.material_table)[m0].phase_value &&
                                (*blk.material_table)[m1].phase_value)
                            {
                                v_iface_x[static_cast<size_t>(yi)] = static_cast<int>(xi);
                                break;
                            }
                        }
                    }

                    int n_h = 0, n_v = 0;
                    for (core::Index xi = 0; xi < Nx; ++xi)
                        if (h_iface_y[static_cast<size_t>(xi)] >= 0)
                            ++n_h;
                    for (core::Index yi = 0; yi < Ny; ++yi)
                        if (v_iface_x[static_cast<size_t>(yi)] >= 0)
                            ++n_v;

                    if (n_h > 0 || n_v > 0)
                    {
                        OPENCAL_INFO("init_fields: detected ", n_h, " horizontal + ", n_v,
                                     " vertical interface(s); applying tanh smoothing (W=",
                                     W_lattice, " lu)");

                        for (core::Index i = 0; i < num_nodes; ++i)
                        {
                            int xi = static_cast<int>(i % Nx);
                            int yi = static_cast<int>((i / Nx) % Ny);
                            core::real_t px = spec.grid.domain_min[0] +
                                              (static_cast<core::real_t>(xi) + core::real_t(0.5)) *
                                                  spec.grid.dx[0];
                            core::real_t py = spec.grid.domain_min[1] +
                                              (static_cast<core::real_t>(yi) + core::real_t(0.5)) *
                                                  spec.grid.dx[1];

                            core::real_t min_d = smoothing_radius + W_phys; // sentinel

                            // Nearest horizontal interface for this column
                            int iy = h_iface_y[static_cast<size_t>(xi)];
                            if (iy >= 0)
                            {
                                core::real_t y_iface =
                                    spec.grid.domain_min[1] +
                                    (static_cast<core::real_t>(iy) + core::real_t(1)) *
                                        spec.grid.dx[1];
                                min_d = py - y_iface;
                            }

                            // Nearest vertical interface for this row
                            int ix = v_iface_x[static_cast<size_t>(yi)];
                            if (ix >= 0)
                            {
                                core::real_t x_iface =
                                    spec.grid.domain_min[0] +
                                    (static_cast<core::real_t>(ix) + core::real_t(1)) *
                                        spec.grid.dx[0];
                                core::real_t dx = px - x_iface;
                                if (std::abs(dx) < std::abs(min_d))
                                    min_d = dx;
                            }

                            if (std::abs(min_d) < smoothing_radius)
                            {
                                core::real_t phi_smooth =
                                    core::real_t(0.5) * (phi_A_ + phi_B_) +
                                    core::real_t(0.5) * (phi_B_ - phi_A_) *
                                        std::tanh(core::real_t(2) * min_d / W_phys);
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
                    const core::real_t phi_min = std::min(static_cast<core::real_t>(phi_A_),
                                                          static_cast<core::real_t>(phi_B_));
                    const core::real_t phi_max = std::max(static_cast<core::real_t>(phi_A_),
                                                          static_cast<core::real_t>(phi_B_));

                    for (core::Index i = 0; i < num_nodes; ++i)
                    {
                        int xi = static_cast<int>(i % Nx);
                        int yi = static_cast<int>((i / Nx) % Ny);
                        int zi = static_cast<int>(i / (Nx * Ny));

                        for (int q = 0; q < FL::Q; ++q)
                        {
                            // Neighbour coordinate with proper per-axis boundary
                            int xn = xi + FL::c_at(q, 0);
                            int yn = yi + FL::c_at(q, 1);
                            int zn = zi + ((FL::D >= 3) ? FL::c_at(q, 2) : 0);
                            if (per_x)
                                xn = (xn + static_cast<int>(Nx)) % static_cast<int>(Nx);
                            else
                                xn = std::clamp(xn, 0, static_cast<int>(Nx) - 1);
                            if (per_y)
                                yn = (yn + static_cast<int>(Ny)) % static_cast<int>(Ny);
                            else
                                yn = std::clamp(yn, 0, static_cast<int>(Ny) - 1);
                            if (per_z)
                                zn = (zn + static_cast<int>(Nz)) % static_cast<int>(Nz);
                            else
                                zn = std::clamp(zn, 0, static_cast<int>(Nz) - 1);

                            core::Index ni =
                                (static_cast<core::Index>(zn) * Ny + static_cast<core::Index>(yn)) *
                                    Nx +
                                static_cast<core::Index>(xn);

                            core::real_t phi_n = phi_view(ni);
                            core::real_t phi_n_clamped =
                                std::clamp(static_cast<core::real_t>(phi_n), phi_min, phi_max);
                            core::real_t rho_n =
                                static_cast<core::real_t>(rho_A_) +
                                drho * (phi_n_clamped - static_cast<core::real_t>(phi_A_)) *
                                    inv_dphi;

                            if (consistent_flux_)
                            {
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
                                pdfs.write(i, q, 0) = g_init;
                            }
                            else
                            {
                                // Standard BGK well-balanced init:
                                //   g_i(x,0) = w_i · ρ(φ(x + c_i))
                                // After streaming: Σ f_in = ρ(x), Σ c_i f_in = 0 (exact).
                                pdfs.write(i, q, 0) = FL::w_at(q) * rho_n;
                            }
                        }
                    }
                } // ── End Pass 2 ──

                // ── Init-field diagnostics ──
                {
                    core::real_t phi_min = phi_view(0), phi_max = phi_view(0);
                    core::real_t phi_sum = 0;
                    for (core::Index i = 0; i < num_nodes; ++i)
                    {
                        core::real_t p = phi_view(i);
                        if (p < phi_min)
                            phi_min = p;
                        if (p > phi_max)
                            phi_max = p;
                        phi_sum += p;
                    }
                    OPENCAL_INFO("init_fields: phi range [", phi_min, ", ", phi_max, "]",
                                 " mean=", phi_sum / static_cast<core::real_t>(num_nodes));

                    // Check fluid PDF for potential stability issues
                    core::real_t f_min = pdfs.f(0, 0, 0), f_max = pdfs.f(0, 0, 0);
                    for (core::Index i = 0; i < num_nodes; ++i)
                    {
                        for (int q = 0; q < FL::Q; ++q)
                        {
                            core::real_t fv = pdfs.f(i, q, 0);
                            if (fv < f_min)
                                f_min = fv;
                            if (fv > f_max)
                                f_max = fv;
                        }
                    }
                    OPENCAL_INFO("init_fields: fluid f range [", f_min, ", ", f_max, "]");
                    if (f_min <= static_cast<core::real_t>(0))
                    {
                        OPENCAL_WARN("init_fields: negative or zero fluid PDF values detected"
                                     " -- simulation may diverge");
                    }
                }
            }

            // ── 3) 序参数动力学 ──
            {
                auto &td = blk.distributions[1];
                auto &phi_view = td.scalar_views.at("order_parameter");

                // ── Configure ChannelStorage; the scheme is pipeline-built ──
                auto &fd = blk.distributions[0];
                ASSERT_ENSURE(fd.macro_view.has_value(), InvalidArgument, "macro_view",
                              "PhaseField: fluid distribution has no macro view");
                ASSERT_ENSURE(td.macro_view.has_value(), InvalidArgument, "macro_view",
                              "PhaseField: scalar distribution has no macro view");
                ASSERT_ENSURE(td.force_view.has_value(), InvalidArgument, "force_view",
                              "PhaseField: scalar distribution has no force view");

                // Bind channels for the scalar distribution through the block-wide
                // registry so each tag receives a distinct slot handle.
                auto &ch = td.channels;
                auto &registry = blk.channel_registry;
                const auto phi_handle =
                    registry.register_channel<dynamics::channel::OrderParameter>(
                        "phase_field.order_parameter");
                ch.bind_out(phi_handle, phi_view.data());

                // λn: D components from ForceView (zero copy)
                {
                    const core::real_t *lambda_n[3] = {};
                    for (int d = 0; d < SL::D; ++d)
                        lambda_n[d] = td.force_view->component_data(d);
                    const auto lambda_handle =
                        registry.register_channel<dynamics::channel::LambdaN<SL::D>>(
                            "phase_field.lambda_n");
                    ch.bind_vector_in(lambda_handle, lambda_n);
                }

                // Advection velocity: peer fluid distribution's MacroView
                const auto adv_channel =
                    registry.register_channel<dynamics::channel::AdvectionVelocity>(
                        "phase_field.advection_velocity");
                ch.bind_macro(adv_channel, &*fd.macro_view);
                adv_handle_ = adv_channel.slot;
            }
        }

        void configure_schemes(SimulationAssembly::BlockState &blk,
                               const pipeline::BlockMap &blocks) const override
        {
            (void)blk;
            auto &td = *blocks.at("phase_field");
            auto *pdf = dynamic_cast<scheme::IPdfScheme *>(td.engine.get());
            if (!pdf)
                return;
            pdf->set_channels(&td.channels);
            pdf->set_advection_macro_handle(adv_handle_);
            pdf->set_source_mobility(static_cast<core::real_t>(M_));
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
        double theta_eq_deg_ = 90.0;
        core::Vector<double, 3> gravity_{0, 0, 0};
        double body_force_x_ = 0.0, body_force_y_ = 0.0, body_force_z_ = 0.0;
        bool consistent_flux_ = false;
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
        mutable int adv_handle_ = -1;
    };

    // ===================================================================
    //  Self-registration — 2D and 3D
    // ===================================================================
    OPENCAL_REGISTER_BUILDER(
        ModelRegistry::instance(), (ModelKey{"PhaseField", LatticeTag::D2Q9}),
        (make_model<PhaseFieldModel<core::lattice::D2Q9, core::lattice::D2Q9>>), pf_d2q9_d2q9);

    OPENCAL_REGISTER_BUILDER(
        ModelRegistry::instance(), (ModelKey{"PhaseField", LatticeTag::D3Q19}),
        (make_model<PhaseFieldModel<core::lattice::D3Q19, core::lattice::D3Q19>>), pf_d3q19_d3q19);

    OPENCAL_REGISTER_BUILDER(
        ModelRegistry::instance(), (ModelKey{"PhaseField", LatticeTag::D3Q27}),
        (make_model<PhaseFieldModel<core::lattice::D3Q27, core::lattice::D3Q27>>), pf_d3q27_d3q27);

} // namespace opencal
