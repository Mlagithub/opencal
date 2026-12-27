#pragma once
// ============================================================================
//  grid_transfer.hpp — PDF adapter for conservative moment transfer
// ============================================================================
//
//  The conservative transfer is defined on moments.  A PDF state is converted
//  to moments with the same second-moment definition used by the moment
//  kernel, transferred in moment space, and rebuilt from the transferred
//  moments with the shared equilibrium and non-equilibrium reconstruction.
//  Solid nodes are left untouched, and the second-order moment closure is used
//  when rebuilding a distribution because the moment state carries no
//  third-order tensor.

#include <OpenCAL/communication/grid_transfer_operator.hpp>
#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/dynamics/moment_math.hpp>
#include <OpenCAL/dynamics/noneq_stress.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace opencal::pipeline
{
    namespace grid_transfer_detail
    {
        template <class Lattice>
        void extract_pdf_node(const representation::pdf::PdfView<Lattice> &pdf, core::Index node,
                              int parity, core::real_t &rho_out,
                              std::array<core::real_t, Lattice::D> &velocity_out,
                              std::array<core::real_t, Lattice::D *(Lattice::D + 1) / 2> &pi_out)
        {
            using real_t = core::real_t;
            constexpr int dim = Lattice::D;
            constexpr int q = Lattice::Q;
            using layout = representation::moment::MomentLayout<dim>;

            std::array<real_t, q> populations{};
            real_t density = real_t(0);
            std::array<real_t, dim> momentum{};
            for (int direction = 0; direction < q; ++direction)
            {
                const real_t value = pdf.read(node, direction, parity);
                populations[direction] = value;
                density += value;
                for (int axis = 0; axis < dim; ++axis)
                {
                    momentum[axis] += value * static_cast<real_t>(Lattice::c_at(direction, axis));
                }
            }

            std::array<real_t, dim> velocity{};
            if (density > real_t(0))
            {
                const real_t inv_density = real_t(1) / density;
                for (int axis = 0; axis < dim; ++axis)
                    velocity[axis] = momentum[axis] * inv_density;
            }

            const auto stress = dynamics::compute_noneq_stress<Lattice>(populations.data(), density,
                                                                        velocity.data());
            for (int row = 0; row < dim; ++row)
            {
                for (int column = row; column < dim; ++column)
                {
                    pi_out[layout::pi_index(row, column)] = stress(row, column);
                }
            }

            rho_out = density;
            velocity_out = velocity;
        }

        template <class Lattice>
        void write_pdf_node(representation::pdf::PdfView<Lattice> &pdf, core::Index node,
                            int parity, core::real_t rho,
                            const std::array<core::real_t, Lattice::D> &velocity,
                            const std::array<core::real_t, Lattice::D *(Lattice::D + 1) / 2> &pi)
        {
            constexpr int dim = Lattice::D;
            const auto terms = dynamics::moment_math::make_moment_terms<dim>(
                rho, velocity.data(), pi.data(), /*third_order=*/false);
            for (int direction = 0; direction < Lattice::Q; ++direction)
            {
                pdf.write(node, direction, parity) =
                    dynamics::moment_math::post_value<Lattice>(terms, direction);
            }
        }

        template <class Lattice>
        void validate_pdf_grid(const representation::pdf::PdfView<Lattice> &pdf,
                               const communication::GridTransferGrid &grid)
        {
            if (grid.domain == nullptr)
                throw std::invalid_argument("grid_transfer: PDF grid has no block domain");
            if (pdf.num_nodes() != grid.domain->total_nodes() || pdf.nx() != grid.domain->nx() ||
                pdf.ny() != grid.domain->ny() || pdf.nz() != grid.domain->nz())
                throw std::invalid_argument(
                    "grid_transfer: PDF view shape disagrees with its block domain");
        }
    } // namespace grid_transfer_detail

    /// Convert a PDF block to a moment field backed by the supplied buffers.
    /// The buffers are resized to the block node count; the returned field
    /// points into them and stays valid until they are resized or destroyed.
    template <class Lattice>
    void pdf_to_moment_field(const representation::pdf::PdfView<Lattice> &pdf, int parity,
                             const communication::GridTransferGrid &grid,
                             std::vector<core::real_t> &macro_buffer,
                             std::vector<core::real_t> &pi_buffer,
                             communication::GridTransferMomentField &field)
    {
        using real_t = core::real_t;
        constexpr int dim = Lattice::D;
        using layout = representation::moment::MomentLayout<dim>;
        grid_transfer_detail::validate_pdf_grid<Lattice>(pdf, grid);

        const core::Index num_nodes = grid.domain->total_nodes();
        macro_buffer.assign(num_nodes * static_cast<core::Index>(1 + dim), real_t(0));
        pi_buffer.assign(num_nodes * static_cast<core::Index>(layout::n_pi), real_t(0));

        field.macro = macro_buffer.data();
        field.pi = pi_buffer.data();
        field.num_nodes = num_nodes;
        field.macro_stride = num_nodes;
        field.pi_stride = num_nodes;
        field.dim = dim;
        field.n_pi = layout::n_pi;

        for (core::Index node = 0; node < num_nodes; ++node)
        {
            if (!grid.solid.empty() && grid.solid[node] != 0)
                continue;

            real_t density = real_t(0);
            std::array<real_t, dim> velocity{};
            std::array<real_t, layout::n_pi> pi{};
            grid_transfer_detail::extract_pdf_node<Lattice>(pdf, node, parity, density, velocity,
                                                            pi);

            macro_buffer[node] = density;
            for (int axis = 0; axis < dim; ++axis)
            {
                macro_buffer[static_cast<core::Index>(axis + 1) * num_nodes + node] =
                    velocity[axis];
            }
            for (int component = 0; component < layout::n_pi; ++component)
            {
                pi_buffer[static_cast<core::Index>(component) * num_nodes + node] = pi[component];
            }
        }
    }

    /// Rebuild every non-solid PDF node from a moment field.
    template <class Lattice>
    void moment_field_to_pdf(const communication::GridTransferMomentField &field, int parity,
                             const communication::GridTransferGrid &grid,
                             representation::pdf::PdfView<Lattice> &pdf)
    {
        using real_t = core::real_t;
        constexpr int dim = Lattice::D;
        using layout = representation::moment::MomentLayout<dim>;
        grid_transfer_detail::validate_pdf_grid<Lattice>(pdf, grid);
        if (field.num_nodes != grid.domain->total_nodes() || field.dim != dim ||
            field.n_pi != layout::n_pi)
            throw std::invalid_argument(
                "grid_transfer: moment field shape disagrees with the PDF block");

        for (core::Index node = 0; node < field.num_nodes; ++node)
        {
            if (!grid.solid.empty() && grid.solid[node] != 0)
                continue;

            std::array<real_t, dim> velocity{};
            for (int axis = 0; axis < dim; ++axis)
                velocity[axis] = field.velocity(node, axis);
            std::array<real_t, layout::n_pi> pi{};
            for (int component = 0; component < layout::n_pi; ++component)
                pi[component] = field.pi_component(node, component);

            grid_transfer_detail::write_pdf_node<Lattice>(pdf, node, parity, field.rho(node),
                                                          velocity, pi);
        }
    }

    /// Transfer a PDF block pair through temporary moment fields.  The operator
    /// owns the resolution ratio and relaxation-time scaling; this adapter only
    /// converts the storage representation and leaves solid nodes untouched.
    template <class Lattice> class PdfGridTransfer
    {
      public:
        using pdf_view_t = representation::pdf::PdfView<Lattice>;

        explicit PdfGridTransfer(const communication::IGridTransferOperator &transfer)
            : transfer_(transfer)
        {
        }

        void prolongate(const communication::GridTransferGrid &coarse_grid,
                        const pdf_view_t &coarse_pdf, int coarse_parity,
                        const communication::GridTransferGrid &fine_grid, pdf_view_t &fine_pdf,
                        int fine_parity) const
        {
            std::vector<core::real_t> coarse_macro;
            std::vector<core::real_t> coarse_pi;
            std::vector<core::real_t> fine_macro;
            std::vector<core::real_t> fine_pi;
            communication::GridTransferMomentField coarse_field;
            communication::GridTransferMomentField fine_field;
            pdf_to_moment_field<Lattice>(coarse_pdf, coarse_parity, coarse_grid, coarse_macro,
                                         coarse_pi, coarse_field);
            pdf_to_moment_field<Lattice>(fine_pdf, fine_parity, fine_grid, fine_macro, fine_pi,
                                         fine_field);
            transfer_.prolongate(coarse_grid, coarse_field, fine_grid, fine_field);
            moment_field_to_pdf<Lattice>(fine_field, fine_parity, fine_grid, fine_pdf);
        }

        void restrict(const communication::GridTransferGrid &fine_grid, const pdf_view_t &fine_pdf,
                      int fine_parity, const communication::GridTransferGrid &coarse_grid,
                      pdf_view_t &coarse_pdf, int coarse_parity) const
        {
            std::vector<core::real_t> fine_macro;
            std::vector<core::real_t> fine_pi;
            std::vector<core::real_t> coarse_macro;
            std::vector<core::real_t> coarse_pi;
            communication::GridTransferMomentField fine_field;
            communication::GridTransferMomentField coarse_field;
            pdf_to_moment_field<Lattice>(fine_pdf, fine_parity, fine_grid, fine_macro, fine_pi,
                                         fine_field);
            pdf_to_moment_field<Lattice>(coarse_pdf, coarse_parity, coarse_grid, coarse_macro,
                                         coarse_pi, coarse_field);
            transfer_.restrict(fine_grid, fine_field, coarse_grid, coarse_field);
            moment_field_to_pdf<Lattice>(coarse_field, coarse_parity, coarse_grid, coarse_pdf);
        }

      private:
        const communication::IGridTransferOperator &transfer_;
    };
} // namespace opencal::pipeline
