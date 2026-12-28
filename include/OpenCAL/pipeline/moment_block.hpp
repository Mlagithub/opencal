#pragma once
// ============================================================================
//  moment_block.hpp — one halo-padded moment block
// ============================================================================
//
//  A block owns exactly the state one kernel advances: a domain descriptor
//  (local dimensions, halo width and global offset), the solid mask, the cut
//  links, the two moment layers, the kernel, the boundary registry and the
//  list of nodes the gather is allowed to update.
//
//  The serial solver is the special case of one block with zero halo, so both
//  paths share the same kernel and boundary code.

#include <OpenCAL/boundaries/moment/boundaries.hpp>
#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/boundaries/moment/cut_link_wall.hpp>
#include <OpenCAL/boundaries/moment/moment_boundary_condition.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>
#include <OpenCAL/representation/moment/state.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace opencal::pipeline
{

    template <typename Lattice, class MacroT, class PiT,
              class SgsModel = opencal::dynamics::relaxation::NoSgs>
    struct MomentBlock
    {
        static constexpr int dim = Lattice::D;

        using kernel_t = opencal::dynamics::relaxation::MomentRelaxationKernel<Lattice, MacroT, PiT, SgsModel>;
        using grid_t = typename kernel_t::Grid;
        using storage_t = opencal::representation::moment::MomentStorage<dim, MacroT, PiT>;
        using view_t = opencal::representation::moment::MomentView<dim, MacroT, PiT>;
        using boundary_t = boundaries::moment::IMomentBoundary<dim, MacroT, PiT>;
        using boundary_context_t =
            boundaries::moment::BoundaryContext<dim, MacroT, PiT>;
        using boundary_condition_t =
            core::IBoundaryCondition<boundary_context_t>;
        using registry_t = boundaries::moment::BoundaryRegistry<dim, MacroT, PiT>;
        using BoundaryKind = ::opencal::BoundaryKind;
        using BoundarySpec = boundaries::moment::BoundarySpec;

        MomentBlock(domain::BlockDomain domain, grid_t grid_in,
                    std::vector<std::uint8_t> solid_in,
                    std::vector<core::SurfaceData> links_in,
                    core::real_t omega_in, SgsModel sgs = {})
            : MomentBlock(std::move(domain), grid_in, std::move(solid_in),
                          std::move(links_in),
                          std::make_shared<storage_t>(grid_in.num_nodes()),
                          omega_in, sgs) {}

        /// Storage may be supplied by a state factory so the block advances
        /// buffers another component allocated instead of its own copy.
        MomentBlock(domain::BlockDomain domain, grid_t grid_in, std::vector<std::uint8_t> solid_in,
                    std::vector<core::SurfaceData> links_in, std::shared_ptr<storage_t> storage_in,
                    core::real_t omega_in, SgsModel sgs = {})
            : block_domain(std::move(domain)), grid(grid_in), solid(std::move(solid_in)),
              links(std::move(links_in)), storage(std::move(storage_in)),
              kernel(std::make_unique<kernel_t>(grid, solid, omega_in, sgs)), omega(omega_in)
        {
            boundaries::moment::register_builtin_boundaries(registry);
            refresh_update_nodes();

            // Zones are addressable from the start, even before the first wall
            // pass, so the force table keeps a stable shape.
            std::size_t zones = 0;
            for (const core::SurfaceData &link : links)
                if (link.zone_id >= 0)
                    zones = std::max(
                        zones, static_cast<std::size_t>(link.zone_id) + 1);
            wall_force.zones.resize(zones);
        }

        /// Rebuild the owned update set and split it into nodes whose gather
        /// stencil stays inside the block (no ghost cells, safe before the
        /// halo wait) and nodes that read ghost values (after EndHalo).
        void refresh_update_nodes()
        {
            update_nodes = kernel->interior_nodes();
            interior_update_nodes = kernel->local_stencil_nodes();
            outer_update_nodes.clear();
            outer_update_nodes.reserve(update_nodes.size() - interior_update_nodes.size());
            std::set_difference(update_nodes.begin(), update_nodes.end(),
                                interior_update_nodes.begin(), interior_update_nodes.end(),
                                std::back_inserter(outer_update_nodes));
        }

        /// Build a moment boundary and keep it alive for the scheme.
        ///
        /// The returned handle is the single instance both the pre-stream and
        /// post-stream sweeps reference, so stateful conditions (moving wall
        /// velocity, gradients) stay consistent across the two stages.
        std::shared_ptr<boundary_condition_t> add_boundary(BoundaryKind kind,
                                                           const BoundarySpec &spec)
        {
            auto boundary = registry.create(kind, spec);
            if (kind == BoundaryKind::MovingWall)
            {
                auto *wall = dynamic_cast<
                    boundaries::moment::MovingWall<dim, MacroT, PiT> *>(
                    boundary.get());
                if (wall != nullptr)
                {
                    const int zone = wall->zone_id();
                    if (zone < 0)
                        throw std::invalid_argument(
                            "MomentBlock: wall velocity zone must be non-negative");
                    if (static_cast<std::size_t>(zone) >= zone_wall_velocity.size())
                        zone_wall_velocity.resize(
                            static_cast<std::size_t>(zone) + 1);
                    std::array<core::real_t, dim> u{};
                    for (int d = 0; d < dim; ++d)
                        u[d] = wall->velocity()[d];
                    zone_wall_velocity[static_cast<std::size_t>(zone)] = u;
                    if (static_cast<std::size_t>(zone) >= wall_force.zones.size())
                        wall_force.zones.resize(static_cast<std::size_t>(zone) + 1);
                }
            }
            auto condition = std::make_shared<
                boundaries::moment::MomentBoundaryCondition<dim, MacroT, PiT>>(
                std::move(boundary));
            boundaries.push_back(condition);
            return condition;
        }

        const domain::BlockDomain &domain() const noexcept
        {
            return block_domain;
        }

        view_t current_view()
        {
            return view_t(storage->current(), storage->macro_params(),
                          storage->pi_params());
        }
        view_t next_view()
        {
            return view_t(storage->next(), storage->macro_params(),
                          storage->pi_params());
        }

        /// Read-only adapter over the layer the next observation should read.
        /// It is the moment counterpart of Distribution::pdf_state(): cold-path
        /// consumers can address this block without naming the lattice.
        opencal::representation::moment::MomentStateView<dim, MacroT, PiT> state_view() const
        {
            return opencal::representation::moment::MomentStateView<dim, MacroT, PiT>(
                std::make_shared<const view_t>(
                    storage->current(), storage->macro_params(),
                    storage->pi_params()));
        }

        // Declaration order matters: the kernel keeps spans into solid/links.
        domain::BlockDomain block_domain;
        grid_t grid;
        std::vector<std::uint8_t> solid;
        std::vector<core::SurfaceData> links;
        std::shared_ptr<storage_t> storage;
        std::unique_ptr<kernel_t> kernel;
        boundaries::moment::WallForceSink<dim> wall_force;
        std::vector<std::array<core::real_t, dim>> zone_wall_velocity;
        registry_t registry;
        std::vector<std::shared_ptr<boundary_condition_t>> boundaries;
        std::vector<core::Index> update_nodes;
        /// Subset of update_nodes whose source stencil is fully local.
        std::vector<core::Index> interior_update_nodes;
        /// Remaining update nodes, gathered after EndHalo.
        std::vector<core::Index> outer_update_nodes;
        core::real_t omega;
    };

} // namespace opencal::pipeline
