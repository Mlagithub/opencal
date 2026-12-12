#pragma once
// ============================================================================
//  vtk.hpp — moment fields as legacy VTK, XML VTU and PVTU
// ============================================================================
//
//  Three writers share one point layout.  A structured lattice is flattened
//  with x fastest, so the storage order is already the VTK point order and no
//  permutation is needed.
//
//    legacy .vtk   a single structured-points file, handy for a quick look
//    .vtu          one unstructured-grid piece; a parallel run writes one per
//                  rank, with the piece origin shifted to its global position
//    .pvtu         the master file that lists the pieces and their arrays
//
//  These are ASCII writers on purpose: archive size is not the bottleneck for
//  the moment state, and readable output keeps validation simple.  The binary
//  checkpoint covers restart, so VTK is for inspection only.

#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/io/moment/field_names.hpp>

#include <array>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace opencal::io::moment
{

    /// Lattice extent plus the physical mapping of its origin node.
    struct GridExtent
    {
        int nx{1}, ny{1}, nz{1};
        std::array<double, 3> origin{0, 0, 0};
        std::array<double, 3> spacing{1, 1, 1};

        core::Index num_points() const
        {
            return static_cast<core::Index>(nx) * ny * nz;
        }
    };

    namespace detail
    {

        inline void check_grid(core::Index num_nodes, const GridExtent &grid)
        {
            if (grid.nx <= 0 || grid.ny <= 0 || grid.nz <= 0)
                throw std::invalid_argument("VTK: grid extents must be positive");
            if (num_nodes != grid.num_points())
                throw std::invalid_argument(
                    "VTK: view size does not match the grid extent");
        }

        inline std::ofstream open_for_write(const std::string &path)
        {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            if (!out)
                throw std::runtime_error("VTK: cannot open " + path);
            out << std::setprecision(17);
            return out;
        }

        inline std::string xml_escape(const std::string &text)
        {
            std::string out;
            out.reserve(text.size());
            for (char c : text)
            {
                switch (c)
                {
                case '&':
                    out += "&amp;";
                    break;
                case '<':
                    out += "&lt;";
                    break;
                case '>':
                    out += "&gt;";
                    break;
                case '"':
                    out += "&quot;";
                    break;
                default:
                    out += c;
                }
            }
            return out;
        }

        inline void point_coords(core::Index n, const GridExtent &grid,
                                 double &x, double &y, double &z)
        {
            const core::Index nx = static_cast<core::Index>(grid.nx);
            const core::Index ny = static_cast<core::Index>(grid.ny);
            const core::Index i = n % nx;
            const core::Index j = (n / nx) % ny;
            const core::Index k = n / (nx * ny);
            x = grid.origin[0] + static_cast<double>(i) * grid.spacing[0];
            y = grid.origin[1] + static_cast<double>(j) * grid.spacing[1];
            z = grid.origin[2] + static_cast<double>(k) * grid.spacing[2];
        }

        /// Element type named by the legacy header.  The payload is written at
        /// compute precision, so the label follows the build instead of
        /// claiming a width the values do not have.
        inline constexpr const char *real_t_name =
            (sizeof(opencal::core::real_t) == 4) ? "float" : "double";

    } // namespace detail

    template <int D, class MacroT, class PiT>
    void write_vtk_legacy(const std::string &path,
                          const opencal::representation::moment::MomentView<D, MacroT, PiT> &view,
                          core::span<const std::uint8_t> solid,
                          const GridExtent &grid)
    {
        detail::check_grid(view.num_nodes(), grid);
        if (!solid.empty() && solid.size() != view.num_nodes())
            throw std::invalid_argument("VTK: solid mask has the wrong size");

        auto out = detail::open_for_write(path);
        const core::Index count = view.num_nodes();

        out << "# vtk DataFile Version 3.0\n";
        out << "OpenCAL moment state\n";
        out << "ASCII\n";
        out << "DATASET STRUCTURED_POINTS\n";
        out << "DIMENSIONS " << grid.nx << ' ' << grid.ny << ' ' << grid.nz
            << "\n";
        out << "ORIGIN " << grid.origin[0] << ' ' << grid.origin[1] << ' '
            << grid.origin[2] << "\n";
        out << "SPACING " << grid.spacing[0] << ' ' << grid.spacing[1] << ' '
            << grid.spacing[2] << "\n";
        out << "POINT_DATA " << count << "\n";

        out << "SCALARS rho " << detail::real_t_name
            << " 1\nLOOKUP_TABLE default\n";
        for (core::Index n = 0; n < count; ++n)
            out << view.rho(n) << '\n';

        out << "VECTORS velocity " << detail::real_t_name << "\n";
        for (core::Index n = 0; n < count; ++n)
        {
            double u[3] = {0, 0, 0};
            for (int d = 0; d < D; ++d)
                u[d] = view.u(n, d);
            out << u[0] << ' ' << u[1] << ' ' << u[2] << '\n';
        }

        const auto pi_names = pi_component_names<D>();
        for (int c = 0; c < static_cast<int>(pi_names.size()); ++c)
        {
            out << "SCALARS " << pi_names[c] << ' ' << detail::real_t_name
                << " 1\n";
            out << "LOOKUP_TABLE default\n";
            for (core::Index n = 0; n < count; ++n)
                out << view.pi(n, c) << '\n';
        }

        if (!solid.empty())
        {
            out << "SCALARS solid unsigned_char 1\nLOOKUP_TABLE default\n";
            for (core::Index n = 0; n < count; ++n)
                out << static_cast<int>(solid[n]) << '\n';
        }

        if (!out)
            throw std::runtime_error("VTK: write failed for " + path);
    }

    template <int D, class MacroT, class PiT>
    void write_vtu(const std::string &path,
                   const opencal::representation::moment::MomentView<D, MacroT, PiT> &view,
                   core::span<const std::uint8_t> solid,
                   const GridExtent &grid)
    {
        detail::check_grid(view.num_nodes(), grid);
        if (!solid.empty() && solid.size() != view.num_nodes())
            throw std::invalid_argument("VTK: solid mask has the wrong size");

        auto out = detail::open_for_write(path);
        const core::Index count = view.num_nodes();

        out << "<?xml version=\"1.0\"?>\n";
        out << "<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" "
               "byte_order=\"LittleEndian\">\n";
        out << "  <UnstructuredGrid>\n";
        out << "    <Piece NumberOfPoints=\"" << count
            << "\" NumberOfCells=\"0\">\n";

        out << "      <Points>\n";
        out << "        <DataArray type=\"Float64\" Name=\"Points\" "
               "NumberOfComponents=\"3\" format=\"ascii\">\n          ";
        for (core::Index n = 0; n < count; ++n)
        {
            double x = 0, y = 0, z = 0;
            detail::point_coords(n, grid, x, y, z);
            out << x << ' ' << y << ' ' << z << ' ';
        }
        out << "\n        </DataArray>\n";
        out << "      </Points>\n";

        out << "      <PointData Scalars=\"rho\" Vectors=\"velocity\">\n";

        out << "        <DataArray type=\"Float64\" Name=\"rho\" "
               "NumberOfComponents=\"1\" format=\"ascii\">\n          ";
        for (core::Index n = 0; n < count; ++n)
            out << view.rho(n) << ' ';
        out << "\n        </DataArray>\n";

        out << "        <DataArray type=\"Float64\" Name=\"velocity\" "
               "NumberOfComponents=\"3\" format=\"ascii\">\n          ";
        for (core::Index n = 0; n < count; ++n)
        {
            const double ux = view.u(n, 0);
            const double uy = D > 1 ? view.u(n, 1) : 0.0;
            const double uz = D > 2 ? view.u(n, 2) : 0.0;
            out << ux << ' ' << uy << ' ' << uz << ' ';
        }
        out << "\n        </DataArray>\n";

        const auto pi_names = pi_component_names<D>();
        for (int c = 0; c < static_cast<int>(pi_names.size()); ++c)
        {
            out << "        <DataArray type=\"Float64\" Name=\""
                << pi_names[c]
                << "\" NumberOfComponents=\"1\" format=\"ascii\">\n          ";
            for (core::Index n = 0; n < count; ++n)
                out << view.pi(n, c) << ' ';
            out << "\n        </DataArray>\n";
        }

        if (!solid.empty())
        {
            out << "        <DataArray type=\"UInt8\" Name=\"solid\" "
                   "NumberOfComponents=\"1\" format=\"ascii\">\n          ";
            for (core::Index n = 0; n < count; ++n)
                out << static_cast<int>(solid[n]) << ' ';
            out << "\n        </DataArray>\n";
        }

        out << "      </PointData>\n";
        out << "    </Piece>\n";
        out << "  </UnstructuredGrid>\n";
        out << "</VTKFile>\n";

        if (!out)
            throw std::runtime_error("VTK: write failed for " + path);
    }

    /// Master file for a set of .vtu pieces.  It only declares the arrays and
    /// lists the sources; each piece already carries its own coordinates.
    inline void write_pvtu(const std::string &path,
                           const std::vector<std::string> &piece_files,
                           int dim, bool include_solid)
    {
        if (dim != 2 && dim != 3)
            throw std::invalid_argument("PVTU: dim must be 2 or 3");

        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out)
            throw std::runtime_error("PVTU: cannot open " + path);

        out << "<?xml version=\"1.0\"?>\n";
        out << "<VTKFile type=\"PUnstructuredGrid\" version=\"1.0\" "
               "byte_order=\"LittleEndian\">\n";
        out << "  <PUnstructuredGrid GhostLevel=\"0\">\n";
        out << "    <PPoints>\n";
        out << "      <PDataArray type=\"Float64\" NumberOfComponents=\"3\"/>\n";
        out << "    </PPoints>\n";
        out << "    <PPointData Scalars=\"rho\" Vectors=\"velocity\">\n";
        out << "      <PDataArray type=\"Float64\" Name=\"rho\" "
               "NumberOfComponents=\"1\"/>\n";
        out << "      <PDataArray type=\"Float64\" Name=\"velocity\" "
               "NumberOfComponents=\"3\"/>\n";

        std::vector<std::string> names;
        if (dim == 2)
            names = pi_component_names<2>();
        else
            names = pi_component_names<3>();

        for (const auto &name : names)
            out << "      <PDataArray type=\"Float64\" Name=\"" << name
                << "\" NumberOfComponents=\"1\"/>\n";

        if (include_solid)
            out << "      <PDataArray type=\"UInt8\" Name=\"solid\" "
                   "NumberOfComponents=\"1\"/>\n";

        out << "    </PPointData>\n";
        for (const auto &source : piece_files)
            out << "    <Piece Source=\"" << detail::xml_escape(source)
                << "\"/>\n";
        out << "  </PUnstructuredGrid>\n";
        out << "</VTKFile>\n";

        if (!out)
            throw std::runtime_error("PVTU: write failed for " + path);
    }

} // namespace opencal::io::moment
