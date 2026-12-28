// ============================================================================
//  grid_transfer_operator.cpp — conservative moment transfer between levels
// ============================================================================

#include <OpenCAL/communication/grid_transfer_operator.hpp>

#include <OpenCAL/core/lattice_index.hpp>

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace opencal::communication
{
    namespace
    {
        using core::Index;
        using core::real_t;

        constexpr int kMaxDim = 3;
        constexpr int kMaxMacroComponents = kMaxDim + 1;
        constexpr int kMaxPiComponents = kMaxDim * (kMaxDim + 1) / 2;
        constexpr int kMaxNodeComponents = kMaxMacroComponents + kMaxPiComponents;

        struct BoxInfo
        {
            const domain::BlockDomain *domain = nullptr;
            std::array<int, 3> memory{0, 0, 0};
            std::array<int, 3> origin{0, 0, 0};
            std::array<int, 3> inner_origin{0, 0, 0};
            std::array<int, 3> inner_size{0, 0, 0};
            std::array<bool, 3> wraps{false, false, false};
        };

        BoxInfo make_box_info(const domain::BlockDomain &domain)
        {
            BoxInfo info;
            info.domain = &domain;
            info.memory = {static_cast<int>(domain.nx()), static_cast<int>(domain.ny()),
                           static_cast<int>(domain.nz())};
            info.origin = {static_cast<int>(domain.off_x()) - domain.halo_x(),
                           static_cast<int>(domain.off_y()) - domain.halo_y(),
                           static_cast<int>(domain.off_z()) - domain.halo_z()};
            info.inner_origin = {static_cast<int>(domain.off_x()), static_cast<int>(domain.off_y()),
                                 static_cast<int>(domain.off_z())};
            info.inner_size = {static_cast<int>(domain.nx()) - 2 * domain.halo_x(),
                               static_cast<int>(domain.ny()) - 2 * domain.halo_y(),
                               static_cast<int>(domain.nz()) - 2 * domain.halo_z()};
            const std::array<bool, 3> periodic{domain.per_x(), domain.per_y(), domain.per_z()};
            const std::array<int, 3> halo{domain.halo_x(), domain.halo_y(), domain.halo_z()};
            for (int axis = 0; axis < 3; ++axis)
                info.wraps[axis] = periodic[axis] && halo[axis] == 0;
            return info;
        }

        int wrap_global(const BoxInfo &info, int axis, int coordinate)
        {
            if (!info.wraps[axis])
                return coordinate;
            return info.inner_origin[axis] +
                   core::periodic_wrap(coordinate - info.inner_origin[axis], info.inner_size[axis]);
        }

        bool locate_local(const BoxInfo &info, const std::array<int, 3> &global, Index &local)
        {
            std::array<int, 3> coordinates{0, 0, 0};
            for (int axis = 0; axis < 3; ++axis)
            {
                const int wrapped = wrap_global(info, axis, global[axis]);
                const int offset = wrapped - info.origin[axis];
                if (offset < 0 || offset >= info.memory[axis])
                    return false;
                coordinates[axis] = offset;
            }
            local = core::lattice_flat_index(
                core::LatticeIndex{coordinates[0], coordinates[1], coordinates[2]}, info.memory[0],
                info.memory[1]);
            return true;
        }

        int floor_div2(int value)
        {
            return value >= 0 ? value / 2 : -((-value + 1) / 2);
        }

        bool is_solid(const GridTransferGrid &grid, Index node)
        {
            return !grid.solid.empty() && grid.solid[node] != 0;
        }

        void validate_field(const GridTransferGrid &grid, const GridTransferMomentField &field,
                            const char *label)
        {
            if (grid.domain == nullptr)
                throw std::invalid_argument(std::string("ConservativeGridTransferOperator: ") +
                                            label + " grid has no block domain");
            if (field.dim != 2 && field.dim != 3)
                throw std::invalid_argument(std::string("ConservativeGridTransferOperator: ") +
                                            label + " field dimension must be 2 or 3");
            const int expected_pi = field.dim * (field.dim + 1) / 2;
            if (field.n_pi != expected_pi)
                throw std::invalid_argument(std::string("ConservativeGridTransferOperator: ") +
                                            label + " field has " + std::to_string(field.n_pi) +
                                            " second-moment components, expected " +
                                            std::to_string(expected_pi));
            if (field.num_nodes != grid.domain->total_nodes())
                throw std::invalid_argument(std::string("ConservativeGridTransferOperator: ") +
                                            label + " field node count disagrees with its block");
            if (field.num_nodes > 0 && (field.macro == nullptr || field.pi == nullptr))
                throw std::invalid_argument(std::string("ConservativeGridTransferOperator: ") +
                                            label + " field storage is null");
            if (field.macro_stride < field.num_nodes || field.pi_stride < field.num_nodes)
                throw std::invalid_argument(std::string("ConservativeGridTransferOperator: ") +
                                            label + " field stride is smaller than node count");
            if (!grid.solid.empty() && grid.solid.size() != field.num_nodes)
                throw std::invalid_argument(std::string("ConservativeGridTransferOperator: ") +
                                            label + " solid mask size disagrees with node count");
        }

        void validate_pair(const GridTransferGrid &coarse_grid,
                           const GridTransferMomentField &coarse, const GridTransferGrid &fine_grid,
                           const GridTransferMomentField &fine)
        {
            validate_field(coarse_grid, coarse, "coarse");
            validate_field(fine_grid, fine, "fine");
            if (coarse.dim != fine.dim || coarse.n_pi != fine.n_pi)
                throw std::invalid_argument(
                    "ConservativeGridTransferOperator: coarse and fine fields disagree in "
                    "dimension or second-moment layout");
        }

        int node_component_count(const GridTransferMomentField &field)
        {
            return 1 + field.dim + field.n_pi;
        }

        /// Load density, momentum density and the non-equilibrium second moment.
        /// Interpolating momentum density instead of velocity keeps the total
        /// momentum conserved when density varies.
        void load_quantities(const GridTransferMomentField &field, Index node,
                             std::array<real_t, kMaxNodeComponents> &out)
        {
            const real_t density = field.rho(node);
            out[0] = density;
            for (int axis = 0; axis < field.dim; ++axis)
                out[1 + axis] = density * field.velocity(node, axis);
            for (int component = 0; component < field.n_pi; ++component)
                out[1 + field.dim + component] = field.pi_component(node, component);
        }

        void store_quantities(GridTransferMomentField &field, Index node,
                              const std::array<real_t, kMaxNodeComponents> &in, real_t pi_scale)
        {
            const real_t density = in[0];
            field.rho(node) = density;
            const real_t inv_density = density > real_t(0) ? real_t(1) / density : real_t(0);
            for (int axis = 0; axis < field.dim; ++axis)
                field.velocity(node, axis) = in[1 + axis] * inv_density;
            for (int component = 0; component < field.n_pi; ++component)
                field.pi_component(node, component) = in[1 + field.dim + component] * pi_scale;
        }

        real_t axis_offset_weight(int side, int offset)
        {
            if (offset == 0)
                return real_t(1);
            const real_t magnitude = real_t(1) / real_t(8);
            if (side == 0)
                return offset < 0 ? magnitude : -magnitude;
            return offset < 0 ? -magnitude : magnitude;
        }
    } // namespace

    ConservativeGridTransferOperator::ConservativeGridTransferOperator(real_t tau_coarse,
                                                                       real_t tau_fine)
        : tau_coarse_(tau_coarse), tau_fine_(tau_fine)
    {
        if (!(tau_coarse > real_t(0)) || !std::isfinite(static_cast<double>(tau_coarse)))
            throw std::invalid_argument(
                "ConservativeGridTransferOperator: coarse relaxation time must be positive and "
                "finite");
        if (!(tau_fine > real_t(0)) || !std::isfinite(static_cast<double>(tau_fine)))
            throw std::invalid_argument(
                "ConservativeGridTransferOperator: fine relaxation time must be positive and "
                "finite");
        // For the same strain rate the BGK non-equilibrium second moment is
        // proportional to the relaxation time, so matching the two levels
        // scales it by tau_f / tau_c and restriction undoes that factor.
        prolongation_pi_scale_ = tau_fine_ / tau_coarse_;
        restriction_pi_scale_ = tau_coarse_ / tau_fine_;
    }

    bool ConservativeGridTransferOperator::supports(Index resolution_ratio,
                                                    Index resolution_denom) const
    {
        return (resolution_ratio == 1 && resolution_denom == refinement_ratio) ||
               (resolution_ratio == refinement_ratio && resolution_denom == 1);
    }

    namespace
    {
        void prolongate_one_node(const BoxInfo &coarse_info, const GridTransferGrid &coarse_grid,
                                 const GridTransferMomentField &coarse, const BoxInfo &fine_info,
                                 const GridTransferGrid &fine_grid, GridTransferMomentField &fine,
                                 Index fine_node, real_t pi_scale)
        {
            const int dim = coarse.dim;
            const int components = node_component_count(coarse);
            if (is_solid(fine_grid, fine_node))
                return;
            const int local_x =
                static_cast<int>(fine_node % static_cast<Index>(fine_info.memory[0]));
            const int local_y =
                static_cast<int>((fine_node / static_cast<Index>(fine_info.memory[0])) %
                                 static_cast<Index>(fine_info.memory[1]));
            const int local_z =
                static_cast<int>(fine_node / (static_cast<Index>(fine_info.memory[0]) *
                                              static_cast<Index>(fine_info.memory[1])));
            const std::array<int, 3> fine_global{fine_info.origin[0] + local_x,
                                                 fine_info.origin[1] + local_y,
                                                 fine_info.origin[2] + local_z};
            std::array<int, 3> parent_global{0, 0, 0};
            for (int axis = 0; axis < 3; ++axis)
                parent_global[axis] =
                    axis < dim ? floor_div2(fine_global[axis]) : fine_global[axis];

            Index center_local = 0;
            if (!locate_local(coarse_info, parent_global, center_local))
                return;
            if (is_solid(coarse_grid, center_local))
                return;

            std::array<int, 3> side{0, 0, 0};
            for (int axis = 0; axis < dim; ++axis)
                side[axis] = fine_global[axis] - 2 * parent_global[axis];

            int stencil_count = 1;
            for (int axis = 0; axis < dim; ++axis)
                stencil_count *= 3;

            std::array<real_t, kMaxNodeComponents> center_values{};
            load_quantities(coarse, center_local, center_values);
            std::array<real_t, kMaxNodeComponents> result = center_values;

            for (int code = 0; code < stencil_count; ++code)
            {
                int remaining = code;
                std::array<int, 3> offset{0, 0, 0};
                real_t weight = real_t(1);
                bool all_zero = true;
                for (int axis = 0; axis < dim; ++axis)
                {
                    const int step = remaining % 3 - 1;
                    remaining /= 3;
                    offset[axis] = step;
                    if (step != 0)
                        all_zero = false;
                    weight *= axis_offset_weight(side[axis], step);
                }
                if (all_zero)
                    continue;

                std::array<int, 3> neighbor_global = parent_global;
                for (int axis = 0; axis < dim; ++axis)
                    neighbor_global[axis] += offset[axis];

                Index neighbor_local = 0;
                if (!locate_local(coarse_info, neighbor_global, neighbor_local))
                    continue;
                if (is_solid(coarse_grid, neighbor_local))
                    continue;

                std::array<real_t, kMaxNodeComponents> neighbor_values{};
                load_quantities(coarse, neighbor_local, neighbor_values);
                for (int component = 0; component < components; ++component)
                {
                    result[component] +=
                        weight * (neighbor_values[component] - center_values[component]);
                }
            }

            store_quantities(fine, fine_node, result, pi_scale);
        }

        void restrict_one_node(const BoxInfo &coarse_info, const GridTransferGrid &coarse_grid,
                               GridTransferMomentField &coarse, const BoxInfo &fine_info,
                               const GridTransferGrid &fine_grid,
                               const GridTransferMomentField &fine, Index coarse_node,
                               real_t pi_scale)
        {
            const int dim = coarse.dim;
            const int components = node_component_count(coarse);
            if (is_solid(coarse_grid, coarse_node))
                return;
            const int local_x =
                static_cast<int>(coarse_node % static_cast<Index>(coarse_info.memory[0]));
            const int local_y =
                static_cast<int>((coarse_node / static_cast<Index>(coarse_info.memory[0])) %
                                 static_cast<Index>(coarse_info.memory[1]));
            const int local_z =
                static_cast<int>(coarse_node / (static_cast<Index>(coarse_info.memory[0]) *
                                                static_cast<Index>(coarse_info.memory[1])));
            const std::array<int, 3> coarse_global{coarse_info.origin[0] + local_x,
                                                   coarse_info.origin[1] + local_y,
                                                   coarse_info.origin[2] + local_z};

            int child_count = 1;
            for (int axis = 0; axis < dim; ++axis)
                child_count *= 2;

            int present_count = 0;
            int fluid_count = 0;
            std::array<real_t, kMaxNodeComponents> sum{};
            for (int code = 0; code < child_count; ++code)
            {
                int remaining = code;
                std::array<int, 3> child_global = coarse_global;
                for (int axis = 0; axis < dim; ++axis)
                {
                    const int child_side = remaining % 2;
                    remaining /= 2;
                    child_global[axis] = 2 * coarse_global[axis] + child_side;
                }
                Index child_local = 0;
                if (!locate_local(fine_info, child_global, child_local))
                    continue;
                ++present_count;
                if (is_solid(fine_grid, child_local))
                    continue;
                std::array<real_t, kMaxNodeComponents> values{};
                load_quantities(fine, child_local, values);
                for (int component = 0; component < components; ++component)
                    sum[component] += values[component];
                ++fluid_count;
            }
            if (present_count != child_count || fluid_count == 0)
                return;
            const real_t inv_count = real_t(1) / static_cast<real_t>(fluid_count);
            for (int component = 0; component < components; ++component)
                sum[component] *= inv_count;
            store_quantities(coarse, coarse_node, sum, pi_scale);
        }
    } // namespace

    void ConservativeGridTransferOperator::prolongate(const GridTransferGrid &coarse_grid,
                                                      const GridTransferMomentField &coarse,
                                                      const GridTransferGrid &fine_grid,
                                                      GridTransferMomentField &fine) const
    {
        validate_pair(coarse_grid, coarse, fine_grid, fine);
        const BoxInfo coarse_info = make_box_info(*coarse_grid.domain);
        const BoxInfo fine_info = make_box_info(*fine_grid.domain);
        for (int local_z = 0; local_z < fine_info.memory[2]; ++local_z)
            for (int local_y = 0; local_y < fine_info.memory[1]; ++local_y)
                for (int local_x = 0; local_x < fine_info.memory[0]; ++local_x)
                {
                    const Index fine_node =
                        core::lattice_flat_index(core::LatticeIndex{local_x, local_y, local_z},
                                                 fine_info.memory[0], fine_info.memory[1]);
                    prolongate_one_node(coarse_info, coarse_grid, coarse, fine_info, fine_grid,
                                        fine, fine_node, prolongation_pi_scale_);
                }
    }

    void ConservativeGridTransferOperator::restrict(const GridTransferGrid &fine_grid,
                                                    const GridTransferMomentField &fine,
                                                    const GridTransferGrid &coarse_grid,
                                                    GridTransferMomentField &coarse) const
    {
        validate_pair(coarse_grid, coarse, fine_grid, fine);
        const BoxInfo coarse_info = make_box_info(*coarse_grid.domain);
        const BoxInfo fine_info = make_box_info(*fine_grid.domain);
        for (int local_z = 0; local_z < coarse_info.memory[2]; ++local_z)
            for (int local_y = 0; local_y < coarse_info.memory[1]; ++local_y)
                for (int local_x = 0; local_x < coarse_info.memory[0]; ++local_x)
                {
                    const Index coarse_node =
                        core::lattice_flat_index(core::LatticeIndex{local_x, local_y, local_z},
                                                 coarse_info.memory[0], coarse_info.memory[1]);
                    restrict_one_node(coarse_info, coarse_grid, coarse, fine_info, fine_grid, fine,
                                      coarse_node, restriction_pi_scale_);
                }
    }

    void ConservativeGridTransferOperator::prolongate_nodes(
        const GridTransferGrid &coarse_grid, const GridTransferMomentField &coarse,
        const GridTransferGrid &fine_grid, GridTransferMomentField &fine,
        core::span<const core::Index> fine_nodes) const
    {
        validate_pair(coarse_grid, coarse, fine_grid, fine);
        const BoxInfo coarse_info = make_box_info(*coarse_grid.domain);
        const BoxInfo fine_info = make_box_info(*fine_grid.domain);
        for (const Index fine_node : fine_nodes)
        {
            if (fine_node >= fine.num_nodes)
                throw std::invalid_argument(
                    "ConservativeGridTransferOperator: fine node index is out of range");
            prolongate_one_node(coarse_info, coarse_grid, coarse, fine_info, fine_grid, fine,
                                fine_node, prolongation_pi_scale_);
        }
    }

    void ConservativeGridTransferOperator::restrict_nodes(
        const GridTransferGrid &fine_grid, const GridTransferMomentField &fine,
        const GridTransferGrid &coarse_grid, GridTransferMomentField &coarse,
        core::span<const core::Index> coarse_nodes) const
    {
        validate_pair(coarse_grid, coarse, fine_grid, fine);
        const BoxInfo coarse_info = make_box_info(*coarse_grid.domain);
        const BoxInfo fine_info = make_box_info(*fine_grid.domain);
        for (const Index coarse_node : coarse_nodes)
        {
            if (coarse_node >= coarse.num_nodes)
                throw std::invalid_argument(
                    "ConservativeGridTransferOperator: coarse node index is out of range");
            restrict_one_node(coarse_info, coarse_grid, coarse, fine_info, fine_grid, fine,
                              coarse_node, restriction_pi_scale_);
        }
    }
} // namespace opencal::communication
