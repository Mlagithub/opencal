#include <OpenCAL/io/exporter.hpp>

#include <cstdint>
#include <cstring>

namespace
{

    /// Legacy VTK type name for core::real_t.
    constexpr const char *kLegacyVtkType =
        (sizeof(opencal::core::real_t) == 4) ? "float" : "double";

} // anonymous namespace

namespace opencal::io
{

    void Exporter::write_vtk(const std::string &filepath, bool use_binary) const
    {
        write_vtk_impl(filepath, use_binary);
    }

    void Exporter::add_scalar(const std::string &name, const core::real_t *data_ptr)
    {
        scalars_.push_back({name, data_ptr});
    }

    void Exporter::add_vector(const std::string &name, const core::real_t *c0,
                              const core::real_t *c1, const core::real_t *c2)
    {
        vectors_.push_back({name, c0, c1, c2});
    }

    void Exporter::add_field(domain::AnyFieldView field, const std::string &prefix)
    {
        for (int c = 0; c < field.num_components(); ++c)
        {
            std::string name = prefix + field.name(c);
            add_scalar(name, field.data(c));
        }
    }

    void Exporter::set_output_dir(const std::string &dir, const std::string &case_name)
    {
        output_dir_ = dir;
        case_name_ = case_name;
    }

    void Exporter::write_step(core::Index step, bool use_binary) const
    {
        std::string fname = output_dir_ + "/" + case_name_ + "_" + std::to_string(step) + ".vtk";
        write_vtk_impl(fname, use_binary);
    }

    void Exporter::write_vtk_impl(const std::string &filepath, bool use_binary) const
    {
        std::ofstream out;
        if (use_binary)
        {
            out.open(filepath, std::ios::out | std::ios::binary);
        }
        else
        {
            out.open(filepath);
        }

        if (!out.is_open())
        {
            OPENCAL_ERROR("Exporter failed to open file: ", filepath);
            return;
        }

        // Write Header
        out << "# vtk DataFile Version 3.0\n"
            << "OpenCAL LBM Macroscopic Field\n"
            << (use_binary ? "BINARY\n" : "ASCII\n") << "DATASET STRUCTURED_POINTS\n"
            << "DIMENSIONS " << macro_.nx() << " " << macro_.ny() << " " << macro_.nz() << "\n"
            << "ORIGIN 0 0 0\n"
            << "SPACING " << dx_ << " " << dy_ << " " << dz_ << "\n"
            << "POINT_DATA " << macro_.num_nodes() << "\n";

        // Write Density
        out << "SCALARS Density " << kLegacyVtkType << " 1\nLOOKUP_TABLE default\n";
        write_scalar_data(out, macro_.rho_data(), use_binary);

        // Write Velocity
        out << "VECTORS Velocity " << kLegacyVtkType << "\n";
        write_vector_data(out, macro_.ux_data(), macro_.uy_data(), macro_.uz_data(), use_binary);

        // Write registered custom scalars
        for (const auto &s : scalars_)
        {
            out << "SCALARS " << s.name << " " << kLegacyVtkType << " 1\nLOOKUP_TABLE default\n";
            write_scalar_data(out, s.data, use_binary);
        }

        // Write registered custom vectors
        for (const auto &v : vectors_)
        {
            out << "VECTORS " << v.name << " " << kLegacyVtkType << "\n";
            write_vector_data(out, v.c0, v.c1, v.c2, use_binary);
        }
    }

    core::real_t Exporter::swap_endian(core::real_t val) const
    {
        if constexpr (std::endian::native == std::endian::little)
        {
            if constexpr (sizeof(core::real_t) == 4)
            {
                uint32_t bytes;
                std::memcpy(&bytes, &val, sizeof(bytes));
                bytes = ((bytes >> 24) & 0xff) | ((bytes << 8) & 0xff0000) |
                        ((bytes >> 8) & 0xff00) | ((bytes << 24) & 0xff000000);
                core::real_t result;
                std::memcpy(&result, &bytes, sizeof(result));
                return result;
            }
            else if constexpr (sizeof(core::real_t) == 8)
            {
                uint64_t bytes;
                std::memcpy(&bytes, &val, sizeof(bytes));
                bytes = ((bytes >> 56) & 0xff) | ((bytes << 40) & 0xff000000000000) |
                        ((bytes << 24) & 0xff0000000000) | ((bytes << 8) & 0xff00000000) |
                        ((bytes >> 8) & 0xff000000) | ((bytes >> 24) & 0xff0000) |
                        ((bytes >> 40) & 0xff00) | ((bytes << 56) & 0xff00000000000000);
                core::real_t result;
                std::memcpy(&result, &bytes, sizeof(result));
                return result;
            }
        }
        return val;
    }

    void Exporter::write_scalar_data(std::ofstream &out, const core::real_t *data,
                                     bool binary) const
    {
        if (binary)
        {
            std::vector<core::real_t> buf(macro_.num_nodes());
            for (core::Index i = 0; i < macro_.num_nodes(); ++i)
            {
                buf[i] = swap_endian(static_cast<core::real_t>(data[i]));
            }
            out.write(reinterpret_cast<const char *>(buf.data()),
                      buf.size() * sizeof(core::real_t));
            out << "\n";
        }
        else
        {
            for (core::Index i = 0; i < macro_.num_nodes(); ++i)
            {
                out << static_cast<core::real_t>(data[i]) << "\n";
            }
        }
    }

    void Exporter::write_vector_data(std::ofstream &out, const core::real_t *ux,
                                     const core::real_t *uy, const core::real_t *uz,
                                     bool binary) const
    {
        if (binary)
        {
            std::vector<core::real_t> buf(macro_.num_nodes() * 3);
            for (core::Index i = 0; i < macro_.num_nodes(); ++i)
            {
                buf[i * 3 + 0] = swap_endian(static_cast<core::real_t>(ux[i]));
                buf[i * 3 + 1] = swap_endian(static_cast<core::real_t>(uy[i]));
                buf[i * 3 + 2] = swap_endian(static_cast<core::real_t>(uz[i]));
            }
            out.write(reinterpret_cast<const char *>(buf.data()),
                      buf.size() * sizeof(core::real_t));
            out << "\n";
        }
        else
        {
            for (core::Index i = 0; i < macro_.num_nodes(); ++i)
            {
                out << static_cast<core::real_t>(ux[i]) << " " << static_cast<core::real_t>(uy[i])
                    << " " << static_cast<core::real_t>(uz[i]) << "\n";
            }
        }
    }

} // namespace opencal::io
