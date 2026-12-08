// ============================================================================
//  model_sweep_builders.cpp — concrete builders for model-declared sweeps
// ============================================================================
//
//  Builders live here so model headers stay declarative: the model returns a
//  SweepSpec, and this translation unit owns the knowledge of how to construct
//  the concrete sweep from the assembly and the spec payload.

#include <OpenCAL/pipeline/model_sweep_registry.hpp>
#include <OpenCAL/pipeline/pdf_scheme_access.hpp>

#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_equilibrium.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/wetting_boundary.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace opencal {
namespace {

// ── Material temperature wall (thermal scalar block) ───────────────────

template <typename ThermalLattice>
class MaterialTemperatureWallSweep final : public core::ISweep {
public:
    MaterialTemperatureWallSweep(
        opencal::representation::pdf::PdfView<ThermalLattice>& g_pdfs,
        core::span<const core::Index> wall_nodes,
        const std::vector<int16_t>& material_ids,
        const MaterialTable& material_table,
        const domain::FlagField& flag_field)
        : g_pdfs_(g_pdfs),
          wall_nodes_(wall_nodes.begin(), wall_nodes.end()),
          material_ids_(&material_ids),
          material_table_(&material_table),
          flag_field_(&flag_field) {}

    void execute(int current_parity, core::Index) override
    {
        const int next_parity = 1 - current_parity;
        core::Vector<core::real_t, ThermalLattice::D> u_zero{};
        for (core::Index idx : wall_nodes_) {
            const int16_t mid = (*material_ids_)[idx];
            bool has_t = false;
            core::real_t T_wall = 0;
            if (mid >= 0 &&
                static_cast<std::size_t>(mid) < material_table_->size()) {
                const auto& mat = (*material_table_)[mid];
                if (mat.temperature) {
                    has_t = true;
                    T_wall = static_cast<core::real_t>(*mat.temperature);
                }
            }

            if (has_t) {
                for (int q = 0; q < ThermalLattice::Q; ++q) {
                    const core::real_t geq =
                        dynamics::thermal::compute_geq<ThermalLattice>(
                            q, T_wall, u_zero);
                    g_pdfs_.f(idx, q, next_parity) = geq;
                }
            } else {
                for (int q = 0; q < ThermalLattice::Q; ++q) {
                    auto opt_neighbor =
                        domain::BlockDomain::neighbor_static<ThermalLattice>(
                            idx, q, g_pdfs_.nx(), g_pdfs_.ny(), g_pdfs_.nz(),
                            g_pdfs_.per_x(), g_pdfs_.per_y(), g_pdfs_.per_z());
                    if (opt_neighbor &&
                        flag_field_->get_flag(*opt_neighbor) ==
                            core::NodeFlag::FLUID) {
                        g_pdfs_.f(idx, q, next_parity) =
                            g_pdfs_.f(*opt_neighbor, ThermalLattice::opp[q],
                                      next_parity);
                    }
                }
            }
        }
    }

private:
    opencal::representation::pdf::PdfView<ThermalLattice>& g_pdfs_;
    std::vector<core::Index> wall_nodes_;
    const std::vector<int16_t>* material_ids_;
    const MaterialTable* material_table_;
    const domain::FlagField* flag_field_;
};

std::shared_ptr<core::ISweep> build_temperature_wall(
    SimulationAssembly& sim, const SweepSpec& spec)
{
    auto* d = sim.find(spec.block);
    if (!d || !sim.flag_field || !sim.index_lists)
        return nullptr;

    std::vector<core::Index> wall_nodes;
    for (auto flag : {core::NodeFlag::SOLID_BOUNCE_BACK,
                      core::NodeFlag::SOLID_CURVED}) {
        auto indices = sim.index_lists->get_nodes(flag);
        wall_nodes.insert(wall_nodes.end(), indices.begin(), indices.end());
    }
    if (wall_nodes.empty())
        return nullptr;

    std::shared_ptr<core::ISweep> result;
    dispatch_by_lattice(d->lattice_tag, [&](auto lat) {
        using TL = typename decltype(lat)::type;
        auto& pdfs = d->pdf_view<TL>();
        result = std::make_shared<MaterialTemperatureWallSweep<TL>>(
            pdfs,
            core::span<const core::Index>(wall_nodes.data(), wall_nodes.size()),
            sim.material_ids, sim.material_table, *sim.flag_field);
    });
    return result;
}

// ── Phase-field wetting boundary (scalar phase-field block) ────────────

std::shared_ptr<core::ISweep> build_phasefield_wetting(
    SimulationAssembly& sim, const SweepSpec& spec)
{
    auto* d = sim.find(spec.block);
    if (!d || !sim.flag_field || !sim.index_lists)
        return nullptr;

    const auto* params =
        std::any_cast<dynamics::phase_field::PhaseFieldWettingParams>(
            &spec.payload);
    if (!params) {
        throw std::invalid_argument(
            "PhaseFieldWetting: missing parameter payload");
    }

    const auto it = d->scalar_views.find("order_parameter");
    if (it == d->scalar_views.end())
        return nullptr;

    std::vector<core::Index> solid_nodes;
    for (auto flag : {core::NodeFlag::SOLID_BOUNCE_BACK,
                      core::NodeFlag::SOLID_CURVED}) {
        auto indices = sim.index_lists->get_nodes(flag);
        solid_nodes.insert(solid_nodes.end(), indices.begin(), indices.end());
    }
    if (solid_nodes.empty())
        return nullptr;

    std::shared_ptr<core::ISweep> result;
    dispatch_by_lattice(d->lattice_tag, [&](auto lat) {
        using SL = typename decltype(lat)::type;
        if constexpr (std::is_same_v<SL, core::lattice::D2Q9> ||
                      std::is_same_v<SL, core::lattice::D3Q19> ||
                      std::is_same_v<SL, core::lattice::D3Q27>) {
            auto& pdfs = d->pdf_view<SL>();
            result = std::make_shared<
                dynamics::phase_field::PhaseFieldWettingSweep<SL>>(
                pdfs, it->second,
                core::span<const core::Index>(solid_nodes.data(),
                                              solid_nodes.size()),
                *sim.flag_field, params->beta, params->kappa, params->phi_A,
                params->phi_B, params->theta_rad);
        }
    });
    return result;
}

OPENCAL_REGISTER_BUILDER(pipeline::model_sweep_registry(),
                         std::string("MaterialTemperatureWall"),
                         build_temperature_wall, material_temperature_wall);

OPENCAL_REGISTER_BUILDER(pipeline::model_sweep_registry(),
                         std::string("PhaseFieldWetting"),
                         build_phasefield_wetting, phasefield_wetting);

} // namespace
} // namespace opencal

namespace opencal::pipeline {

ModelSweepRegistry& model_sweep_registry()
{
    return ModelSweepRegistry::instance();
}

void create_model_sweeps(SimulationAssembly& sim,
                         const std::vector<SweepSpec>& specs)
{
    for (const auto& spec : specs) {
        if (!model_sweep_registry().contains(spec.kind)) {
            throw std::invalid_argument(
                "ModelSweepRegistry: unknown sweep '" + spec.kind + "'");
        }
        auto sweep = model_sweep_registry().try_create(spec.kind, sim, spec);
        // A builder may decline (e.g. the spec has no matching wall); that is
        // not an unknown kind.
        if (!sweep)
            continue;
        switch (spec.phase) {
        case SweepPhase::PreCollision:
            as_pdf_scheme(sim)->add_pre_collision_sweep(std::move(sweep), spec.kind);
            break;
        case SweepPhase::Boundary:
            as_pdf_scheme(sim)->add_boundary_sweep(std::move(sweep), spec.kind);
            break;
        case SweepPhase::PostCollision:
            as_pdf_scheme(sim)->add_post_collision_sweep(std::move(sweep), spec.kind);
            break;
        }
    }
}

} // namespace opencal::pipeline
