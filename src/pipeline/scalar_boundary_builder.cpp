// ============================================================================
//  scalar_boundary_builder.cpp — construction of model-declared scalar boundaries
// ============================================================================
//
//  The model only names a typed boundary; this translation unit owns the
//  knowledge of how to turn it into a concrete sweep over the allocated block.

#include <OpenCAL/pipeline/scalar_boundary_builder.hpp>
#include <OpenCAL/pipeline/pdf_scheme_access.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_equilibrium.hpp>
#include <OpenCAL/dynamics/multiphase/phase_field/wetting_boundary.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace opencal::pipeline {
namespace {

// ── Material temperature wall (thermal distribution block) ─────────────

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
                            NodeFlag::FLUID) {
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

} // namespace

ScalarBoundaryBuilder::ScalarBoundaryBuilder(SimulationAssembly& sim)
    : sim_(sim)
{
}

std::vector<core::Index> ScalarBoundaryBuilder::solid_nodes() const
{
    std::vector<core::Index> nodes;
    if (!sim_.index_lists)
        return nodes;
    for (auto flag : {NodeFlag::SOLID_BOUNCE_BACK, NodeFlag::SOLID_CURVED}) {
        auto indices = sim_.index_lists->get_nodes(flag);
        nodes.insert(nodes.end(), indices.begin(), indices.end());
    }
    return nodes;
}

void ScalarBoundaryBuilder::add(const ScalarBoundarySpec& spec)
{
    std::visit(
        [this](const auto& value) {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, MaterialTemperatureWallSpec>)
                add_material_temperature_wall(value);
            else
                add_phasefield_wetting(value);
        },
        spec);
}

void ScalarBoundaryBuilder::add_all(
    const std::vector<ScalarBoundarySpec>& specs)
{
    for (const auto& spec : specs)
        add(spec);
}

void ScalarBoundaryBuilder::add_material_temperature_wall(
    const MaterialTemperatureWallSpec& spec)
{
    auto* block = sim_.find(spec.block);
    if (!block || !sim_.flag_field || !sim_.index_lists)
        return;

    const auto nodes = solid_nodes();
    if (nodes.empty())
        return;

    std::shared_ptr<core::ISweep> sweep;
    dispatch_by_lattice(block->lattice_tag, [&](auto lat) {
        using L = typename decltype(lat)::type;
        auto& pdfs = block->pdf_view<L>();
        sweep = std::make_shared<MaterialTemperatureWallSweep<L>>(
            pdfs, core::span<const core::Index>(nodes.data(), nodes.size()),
            sim_.material_ids, sim_.material_table, *sim_.flag_field);
    });

    if (sweep)
        as_pdf_scheme(sim_)->add_post_collision_sweep(
            std::move(sweep), "MaterialTemperatureWall");
}

void ScalarBoundaryBuilder::add_phasefield_wetting(
    const PhaseFieldWettingSpec& spec)
{
    auto* block = sim_.find(spec.block);
    if (!block || !sim_.flag_field || !sim_.index_lists)
        return;

    const auto order_parameter = block->scalar_views.find("order_parameter");
    if (order_parameter == block->scalar_views.end())
        return;

    const auto nodes = solid_nodes();
    if (nodes.empty())
        return;

    std::shared_ptr<core::ISweep> sweep;
    dispatch_by_lattice(block->lattice_tag, [&](auto lat) {
        using L = typename decltype(lat)::type;
        if constexpr (std::is_same_v<L, core::lattice::D2Q9> ||
                      std::is_same_v<L, core::lattice::D3Q19> ||
                      std::is_same_v<L, core::lattice::D3Q27>) {
            auto& pdfs = block->pdf_view<L>();
            sweep = std::make_shared<
                dynamics::phase_field::PhaseFieldWettingSweep<L>>(
                pdfs, order_parameter->second,
                core::span<const core::Index>(nodes.data(), nodes.size()),
                *sim_.flag_field, spec.beta, spec.kappa, spec.phi_A, spec.phi_B,
                spec.theta_rad);
        }
    });

    if (sweep)
        as_pdf_scheme(sim_)->add_post_collision_sweep(
            std::move(sweep), "PhaseFieldWetting");
}

} // namespace opencal::pipeline
