#pragma once
// ============================================================================
//  isothermal_flow.hpp — IsothermalFlowModel (weakly compressible, N=1)
// ============================================================================

#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/core/model_registry.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/core/config_utils.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <algorithm>

namespace opencal
{

    template <typename Lattice>
    class IsothermalFlowModel : public IPhysicsModel
    {
    public:
        std::string_view name() const override { return "IsothermalFlow"; }
        std::string_view description() const override { return "Weakly compressible isothermal flow"; }
        std::vector<int> supported_dimensions() const override { return {2, 3}; }

        void configure(cfg::View full_config) override
        {
            auto phys = full_config.subobj("Physics");
            cfg::View pv = phys ? *phys : full_config;

            u_lbm_ = core::get_val_or<double>(pv, "LatticeVelocity", 0.05);
            Re_ = core::get_val_or<double>(pv, "Re", 0.0);
            nu_direct_ = core::get_opt<double>(pv, "Nu");
            L0_ = core::get_opt<double>(pv, "L0");
            body_force_ = std::nullopt;
            if (auto v = pv.lookup("BodyForce"))
            {
                auto arr = v.value().array_view();
                if (arr && arr->size() >= Lattice::D)
                {
                    core::Vector<core::real_t, 3> bf{};
                    for (size_t j = 0; j < arr->size() && j < 3; ++j)
                    {
                        auto child = v.value().at(j);
                        if (child)
                            bf[j] = core::get_val_or<core::real_t>(child.value(), 0.0f);
                    }
                    body_force_ = bf;
                }
            }
            dynamics_type_ = core::get_val_or<std::string>(pv, "Dynamics", "BGK");
            sgs_type_ = core::get_opt<std::string>(pv, "Sgs");
            if (sgs_type_ && *sgs_type_ != "None") {
                if (*sgs_type_ == "Smagorinsky") {
                    sgs_cs_ = core::get_val_or<double>(pv, "SmagorinskyCs", 0.1);
                } else if (*sgs_type_ == "Wale") {
                    sgs_cw_ = core::get_val_or<double>(pv, "WaleCw", 0.5);
                }
            }

            ASSERT_ENSURE(Re_ > 0 || nu_direct_.has_value(), ConfigValidationFailed, "Physics.Re",
                          "IsothermalFlow: Physics.Re or Physics.Nu is required");
            ASSERT_ENSURE(u_lbm_ > 0, ConfigValidationFailed, "Physics.LatticeVelocity",
                          "IsothermalFlow: Physics.LatticeVelocity must be > 0");
        }

        PhysicsSpec derive_physics(const GridSpec &grid) const override
        {
            PhysicsSpec ps;
            if (nu_direct_)
            {
                derived_tau_ = 3.0 * (*nu_direct_) + 0.5;
                ps.tau = static_cast<core::real_t>(derived_tau_);
                OPENCAL_INFO("IsothermalFlow: nu_direct=", *nu_direct_, " tau=", ps.tau);
            }
            else
            {
                double L_lb;
                if (L0_)
                {
                    double dx = static_cast<double>(grid.dx[0]);
                    L_lb = *L0_ / dx;
                }
                else
                {
                    L_lb = 0.0;
                    if (!grid.per_x)
                        L_lb = std::max(L_lb, static_cast<double>(grid.Nx));
                    if (!grid.per_y)
                        L_lb = std::max(L_lb, static_cast<double>(grid.Ny));
                    if constexpr (Lattice::D >= 3)
                        if (!grid.per_z)
                            L_lb = std::max(L_lb, static_cast<double>(grid.Nz));
                    ASSERT_ENSURE(L_lb > 0.0, ConfigValidationFailed, "Physics.L0",
                                  "IsothermalFlow: all dimensions are periodic — specify Physics.L0");
                }
                double nu_lb = u_lbm_ * L_lb / Re_;
                double tau = 3.0 * nu_lb + 0.5;
                derived_tau_ = tau;
                ps.tau = static_cast<core::real_t>(tau);
                ps.L_lb = L_lb;
                ps.Re = Re_;
                ps.u_lbm = u_lbm_;
                OPENCAL_INFO("IsothermalFlow: L_lb=", L_lb, " Re=", Re_,
                             " u_lbm=", u_lbm_, " nu_lb=", nu_lb, " tau=", tau);
            }
            if (body_force_)
                ps.body_force = body_force_;
            return ps;
        }

        std::vector<DistributionSpec> distribution_specs() const override
        {
            std::string ct = sgs_type_ && *sgs_type_ != "None" ? *sgs_type_ : dynamics_type_;
            DistributionSpec ds{"fluid", lattice_tag_of<Lattice>, true /*macro*/, false /*force*/,
                                {}, ct, tau_(), 1.0};
            if (sgs_type_ && *sgs_type_ != "None") {
                if (sgs_cs_) ds.sgs_params["Cs"] = *sgs_cs_;
                if (sgs_cw_) ds.sgs_params["Cw"] = *sgs_cw_;
            }
            return {ds};
        }

        void set_L0(double val) override { L0_ = val; }

        void init_fields(
            SimulationAssembly &sim,
            const SimulationSpec &spec,
            const std::vector<preprocessing::ZoneDescriptor> & /*zones*/,
            const preprocessing::DistanceField * /*sdf*/) const override
        {
            ASSERT_ENSURE(!sim.distributions.empty(), InvalidArgument, "distributions",
                          "IsothermalFlow: no distributions in assembly");
            auto &d = sim.distributions[0];
            auto &pdfs = d.pdf_view<Lattice>();
            auto num_nodes = static_cast<core::Index>(pdfs.nx()) * pdfs.ny() * pdfs.nz();
            core::Vector<core::real_t, Lattice::D> u{};

            // Precompute feq once (same for all nodes when u=0, rho=RHO_0).
            // This avoids ~57M heavy debug-mode feq computations (each
            // std::array::operator[] gets STL bounds-checking in MSVC debug).
            core::real_t feq[Lattice::Q];
            for (int q = 0; q < Lattice::Q; ++q)
                feq[q] = dynamics::compute_feq<Lattice>(q, core::RHO_0, u);

            // Fill each component contiguously (SoA layout: parity * Q * N + q * N)
            core::real_t* const base = pdfs.data();
            const core::Index QN = static_cast<core::Index>(Lattice::Q) * num_nodes;
            for (int q = 0; q < Lattice::Q; ++q) {
                std::fill_n(base + 0 * QN + q * num_nodes, num_nodes, feq[q]); // parity 0
                std::fill_n(base + 1 * QN + q * num_nodes, num_nodes, feq[q]); // parity 1
            }
        }

    private:
        double tau_() const { return derived_tau_; }

        double u_lbm_ = 0.05, Re_ = 0;
        mutable double derived_tau_ = 0.58;
        std::optional<double> nu_direct_, L0_;
        std::optional<core::Vector<core::real_t, 3>> body_force_;
        std::string dynamics_type_ = "BGK";
        std::optional<std::string> sgs_type_;
        std::optional<double> sgs_cs_;   // Smagorinsky constant (from YAML)
        std::optional<double> sgs_cw_;   // WALE constant (from YAML)
    };

    // ── Self-registration ────────────────────────────────────────────────
    static const ModelRegistrar<IsothermalFlowModel<core::lattice::D2Q9>>
        _reg_iso_d2q9{"IsothermalFlow", LatticeTag::D2Q9};
    static const ModelRegistrar<IsothermalFlowModel<core::lattice::D3Q19>>
        _reg_iso_d3q19{"IsothermalFlow", LatticeTag::D3Q19};
    static const ModelRegistrar<IsothermalFlowModel<core::lattice::D3Q27>>
        _reg_iso_d3q27{"IsothermalFlow", LatticeTag::D3Q27};

} // namespace opencal
