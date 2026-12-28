#pragma once
// ============================================================================
//  pseudopotential.hpp — PseudopotentialModel (pseudopotential multiphase)
// ============================================================================
//
//  Registered as "Pseudopotential" in ModelRegistry.
//
//  Density range is auto-detected from the Materials section.  The model
//  scans all materials for min/max density, then computes wall_psi from
//  the extremes.  Explicit wall_psi in Physics overrides auto-detection.
//
//  rho_init (default density for nodes without a material) defaults to
//  the lower detected density, and can be overridden in Physics.

#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/constants.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/dynamics/multiphase/shan_chen/eos.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/distribution_spec.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/pipeline/state_factory.hpp>

#include <paramweave/parameter.h>

#include <algorithm>

namespace opencal
{

    template <typename Lattice> class PseudopotentialModel : public IPhysicsModel
    {
      public:
        std::string_view name() const override
        {
            return "Pseudopotential";
        }
        std::string_view description() const override
        {
            return "Pseudopotential multiphase flow";
        }
        std::vector<int> supported_dimensions() const override
        {
            return {2, 3};
        }

        ModelDefinition definition() const override
        {
            return {"Pseudopotential",
                    {{"fluid", BlockKind::Fluid, lattice_tag_of<Lattice>, {}, true, true, "BGK"}}};
        }

        void configure(cfg::View full_config) override
        {
            auto phys = paramweave::get_if_present<paramweave::PhysicsKey>(full_config);
            cfg::View pv = phys ? *phys : full_config;

            G_ = paramweave::get_or_default<paramweave::PhysicsGKey>(pv);
            const paramweave::NumberOrVector gravity_cfg =
                paramweave::get_or_default<paramweave::PhysicsGravityKey>(pv);
            if (gravity_cfg.is_number)
                gravity_ = gravity_cfg.number;
            else if (gravity_cfg.values.size() > 1)
                gravity_ = gravity_cfg.values[1];
            else if (!gravity_cfg.values.empty())
                gravity_ = gravity_cfg.values[0];
            else
                gravity_ = 0.0;
            eos_type_ = paramweave::get_or_default<paramweave::PhysicsEosKey>(pv);

            // ---- Detect density range from Materials --------------------------
            double mat_rho_min = 1e30, mat_rho_max = -1e30;
            bool mat_found = false;
            if (auto mat = paramweave::get_if_present<paramweave::MaterialsKey>(full_config))
            {
                auto obj = mat->object_view();
                if (obj && *obj)
                {
                    for (const auto &[name, val] : (*obj)->props)
                    {
                        auto sub = std::get_if<std::shared_ptr<const cfg::Object>>(&val);
                        if (!sub || !*sub)
                            continue;
                        const cfg::View mat_view(*sub);
                        auto density =
                            paramweave::get_if_present<paramweave::MaterialsAnyDensityKey>(
                                mat_view);
                        if (density && *density > 0.0)
                        {
                            mat_rho_min = std::min(mat_rho_min, *density);
                            mat_rho_max = std::max(mat_rho_max, *density);
                            mat_found = true;
                        }
                    }
                }
            }

            // rho_init: Physics override > lowest material density > schema default
            if (auto rho_init_cfg = paramweave::get_if_present<paramweave::PhysicsRhoInitKey>(pv))
                rho_init_ = *rho_init_cfg;
            else
                rho_init_ =
                    mat_found ? mat_rho_min : paramweave::PhysicsRhoInitKey::default_value();

            // wall_psi: Physics explicit value > auto-computed from density range
            wall_psi_ = paramweave::get_if_present<paramweave::PhysicsWallPsiKey>(pv);
            coupling_wall_psi_ = paramweave::get_or_default<paramweave::PhysicsWallPsiKey>(pv);
            if (!wall_psi_.has_value() && mat_found && mat_rho_max > mat_rho_min + 0.01)
            {
                auto eos = make_eos();
                core::real_t psi_max = eos.psi(static_cast<core::real_t>(mat_rho_max));
                core::real_t psi_min = eos.psi(static_cast<core::real_t>(mat_rho_min));
                wall_psi_ = static_cast<double>(0.5 * (psi_max + psi_min));
            }

            if (eos_type_ != "ShanChen")
            {
                OPENCAL_WARN(
                    "PseudopotentialModel: unsupported EOS type '", eos_type_,
                    "'; only 'ShanChen' is currently implemented. Falling back to ShanChenEOS.");
            }

            OPENCAL_INFO("Pseudopotential: G=", G_, " gravity=", gravity_, " rho_init=", rho_init_,
                         " rho_range=[", mat_rho_min, ", ", mat_rho_max, "]",
                         " wall_psi=", wall_psi_.value_or(0.5), " EOS=", eos_type_);
        }

        LatticeTag primary_lattice() const override
        {
            return lattice_tag_of<Lattice>;
        }

        std::vector<CouplingSpec> coupling_specs() const override
        {
            return {PseudopotentialCoupling{0, G_, gravity_, coupling_wall_psi_}};
        }

        void initialize_fields(SimulationAssembly::BlockState &blk,
                               const pipeline::BlockMap &blocks, const Config &spec,
                               const std::vector<preprocessing::ZoneDescriptor> & /*zones*/,
                               const preprocessing::DistanceField * /*sdf*/) const override
        {
            ASSERT_ENSURE(spec.units.resolved(), ConfigValidationFailed, "Physics.Re",
                          "Pseudopotential: Physics.Re is required — tau is "
                          "derived from the shared unit system");
            OPENCAL_INFO("Pseudopotential: tau=", spec.units.tau(),
                         " (derived from Re=", spec.units.Re, ")");

            auto &d = *blocks.at("fluid");
            d.tau = static_cast<core::real_t>(spec.units.tau());
            auto &pdfs = d.pdf_view<Lattice>();
            auto &macro = *d.macro_view;
            // Use PdfView dimensions — spec.grid is the immutable global domain
            auto num_nodes = static_cast<core::Index>(pdfs.nx()) * pdfs.ny() * pdfs.nz();

            static const MaterialTable kNoMaterials;
            const MaterialTable &materials =
                blk.material_table ? *blk.material_table : kNoMaterials;
            const bool has_materials = !blk.material_ids.empty() && !materials.empty();
            core::Vector<core::real_t, Lattice::D> u{};

            // Step 1: Set material-based densities
            for (core::Index i = 0; i < num_nodes; ++i)
            {
                core::real_t rho_val = static_cast<core::real_t>(rho_init_);
                if (has_materials)
                {
                    int16_t mat_id = blk.material_ids[i];
                    if (mat_id >= 0 && static_cast<size_t>(mat_id) < materials.size())
                    {
                        if (materials[mat_id].density.has_value())
                        {
                            rho_val = *materials[mat_id].density;
                        }
                    }
                }
                macro.rho(i) = rho_val;
            }

            // Step 2: Smooth interface (Laplacian smoothing)
            // Reduces the shock of sharp density jumps for SC stability
            const core::Index Nx = static_cast<core::Index>(pdfs.nx()),
                              Ny = static_cast<core::Index>(pdfs.ny());
            std::vector<core::real_t> tmp(num_nodes);
            for (int pass = 0; pass < 8; ++pass)
            {
                for (core::Index i = 0; i < num_nodes; ++i)
                {
                    core::real_t sum = macro.rho(i);
                    int count = 1;
                    core::Index xi, yi;
                    if constexpr (Lattice::D == 2)
                    {
                        yi = i / Nx;
                        xi = i % Nx;
                        if (xi > 0)
                        {
                            sum += macro.rho(i - 1);
                            ++count;
                        }
                        if (xi + 1 < Nx)
                        {
                            sum += macro.rho(i + 1);
                            ++count;
                        }
                        if (yi > 0)
                        {
                            sum += macro.rho(i - Nx);
                            ++count;
                        }
                        if (yi + 1 < Ny)
                        {
                            sum += macro.rho(i + Nx);
                            ++count;
                        }
                    }
                    tmp[i] = sum / static_cast<core::real_t>(count);
                }
                for (core::Index i = 0; i < num_nodes; ++i)
                    macro.rho(i) = tmp[i];
            }

            // Step 3: Initialize PDFs from smoothed density
            for (core::Index i = 0; i < num_nodes; ++i)
            {
                core::real_t rho_val = macro.rho(i);
                for (int q = 0; q < Lattice::Q; ++q)
                    pdfs.write(i, q, 0) = dynamics::compute_feq<Lattice>(q, rho_val, u);
            }
        }

        // ── Accessors ────────────────────────────────────────────────────────
        double G() const
        {
            return G_;
        }
        double gravity() const
        {
            return gravity_;
        }
        double rho_init() const
        {
            return rho_init_;
        }
        core::real_t wall_psi() const
        {
            return wall_psi_.value_or(core::real_t(0.5));
        }

        dynamics::multiphase::ShanChenEOS make_eos() const
        {
            return dynamics::multiphase::ShanChenEOS(1.0);
        }

      private:
        double G_ = -5.0, gravity_ = -5e-6;
        double rho_init_ = 1.0;
        std::string eos_type_ = "ShanChen";
        mutable std::optional<double> wall_psi_;
        /// Value the coupling actually consumed before typed specs existed;
        /// kept to preserve existing results (auto-detected wall_psi_ is only
        /// used by the model's own diagnostics).
        double coupling_wall_psi_ = 1.0;
    };

    // ── Self-registration ────────────────────────────────────────────────
    OPENCAL_REGISTER_BUILDER(ModelRegistry::instance(),
                             (ModelKey{"Pseudopotential", LatticeTag::D2Q9}),
                             (make_model<PseudopotentialModel<core::lattice::D2Q9>>), pp_d2q9);
    OPENCAL_REGISTER_BUILDER(ModelRegistry::instance(),
                             (ModelKey{"Pseudopotential", LatticeTag::D3Q19}),
                             (make_model<PseudopotentialModel<core::lattice::D3Q19>>), pp_d3q19);
    OPENCAL_REGISTER_BUILDER(ModelRegistry::instance(),
                             (ModelKey{"Pseudopotential", LatticeTag::D3Q27}),
                             (make_model<PseudopotentialModel<core::lattice::D3Q27>>), pp_d3q27);

} // namespace opencal
