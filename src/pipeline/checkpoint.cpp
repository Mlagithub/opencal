// ============================================================================
//  checkpoint.cpp — assembly snapshot codec, periodic writer, restore
// ============================================================================

#include <OpenCAL/io/checkpoint.hpp>

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/io/atomic_file.hpp>
#include <OpenCAL/io/checksum.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/io/state_codec.hpp>
#include <OpenCAL/io/state_codec_moment.hpp>
#include <OpenCAL/io/state_codec_pdf.hpp>
#include <OpenCAL/observers/observation_services.hpp>
#include <OpenCAL/pipeline/checkpoint.hpp>
#include <OpenCAL/pipeline/driver.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/representation/moment/state.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <istream>
#include <memory>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

namespace opencal::pipeline
{

    namespace
    {

        constexpr std::uint64_t kLegacyAssemblyMagic = 0x00504B434C41434FULL; // "OCALCKP\0"
        constexpr std::uint32_t kLegacyV5Version = 5;
        constexpr std::uint32_t kCrcVersion = 3;

        /// Stream writer that folds every byte into a running checksum.
        class Writer final : public io::StateSink
        {
          public:
            explicit Writer(std::ostream &out) : out_(out)
            {
            }

            template <typename T> void value(const T &v)
            {
                write(&v, sizeof(T));
            }

            void write(const void *data, std::size_t size) override
            {
                out_.write(static_cast<const char *>(data), static_cast<std::streamsize>(size));
                if (!out_)
                    throw std::runtime_error("checkpoint: write failed");
                hash_.update(data, size);
            }

            void reals(const core::real_t *data, std::size_t count)
            {
                write(data, count * sizeof(core::real_t));
            }

            std::uint64_t checksum() const
            {
                return hash_.value();
            }

            void trailer(std::uint64_t checksum)
            {
                out_.write(reinterpret_cast<const char *>(&checksum), sizeof(checksum));
                if (!out_)
                    throw std::runtime_error("checkpoint: trailer write failed");
            }

          private:
            std::ostream &out_;
            io::Checksum hash_{io::ChecksumAlgorithm::Crc64};
        };

        /// In-memory writer used to stage a snapshot on the main thread.
        class BufferWriter final : public io::StateSink
        {
          public:
            explicit BufferWriter(std::vector<char> &out) : out_(out)
            {
            }

            template <typename T> void value(const T &v)
            {
                write(&v, sizeof(T));
            }

            void write(const void *data, std::size_t size) override
            {
                const auto *first = static_cast<const char *>(data);
                out_.insert(out_.end(), first, first + size);
            }

            void reals(const core::real_t *data, std::size_t count)
            {
                write(data, count * sizeof(core::real_t));
            }

          private:
            std::vector<char> &out_;
        };

        /// Reader that recomputes the same checksum while reading.
        class Reader final : public io::StateSource
        {
          public:
            explicit Reader(std::istream &in) : in_(in)
            {
            }

            /// Read a value without folding it into the checksum.
            template <typename T> T raw_value()
            {
                T v{};
                in_.read(reinterpret_cast<char *>(&v), sizeof(T));
                if (!in_)
                    throw std::runtime_error("checkpoint: truncated file");
                return v;
            }

            void start_checksum(io::ChecksumAlgorithm algorithm)
            {
                hash_.reset(algorithm);
            }

            void feed_checksum(const void *data, std::size_t size)
            {
                hash_.update(data, size);
            }

            template <typename T> T value()
            {
                T v{};
                bytes(&v, sizeof(T));
                return v;
            }

            void read(void *data, std::size_t size) override
            {
                bytes(data, size);
            }

            void bytes(void *data, std::size_t size)
            {
                in_.read(static_cast<char *>(data), static_cast<std::streamsize>(size));
                if (!in_)
                    throw std::runtime_error("checkpoint: truncated file");
                hash_.update(data, size);
            }

            void reals(core::real_t *data, std::size_t count)
            {
                bytes(data, count * sizeof(core::real_t));
            }

            /// Length-prefixed name: the declared length is validated before
            /// the string is allocated.
            std::string name()
            {
                const auto size = value<std::uint32_t>();
                io::check_state_count(size, io::kStateMaxNameLength, "name length");
                std::string text(size, '\0');
                if (size != 0)
                    bytes(text.data(), size);
                return text;
            }

            void skip(std::size_t size) override
            {
                std::array<char, 4096> chunk{};
                while (size != 0)
                {
                    const std::size_t count = std::min(size, chunk.size());
                    in_.read(chunk.data(), static_cast<std::streamsize>(count));
                    if (!in_)
                        throw std::runtime_error("checkpoint: truncated file");
                    hash_.update(chunk.data(), count);
                    size -= count;
                }
            }

            std::uint64_t checksum() const
            {
                return hash_.value();
            }

            std::uint64_t trailer()
            {
                std::uint64_t stored = 0;
                in_.read(reinterpret_cast<char *>(&stored), sizeof(stored));
                if (!in_)
                    throw std::runtime_error("checkpoint: truncated checksum");
                return stored;
            }

          private:
            std::istream &in_;
            io::Checksum hash_{io::ChecksumAlgorithm::Crc64};
        };

        std::string storage_name(const SimulationAssembly::Distribution &d)
        {
            return d.name;
        }

        /// Reads the component-major storage of a version-5 block field.
        void read_components(Reader &reader, domain::FieldStorage &storage, bool apply)
        {
            const std::size_t count = static_cast<std::size_t>(storage.padded_nodes());
            const std::size_t bytes = count * sizeof(core::real_t);
            for (core::Index c = 0; c < storage.num_components(); ++c)
            {
                if (apply)
                    reader.reals(storage.component(c), count);
                else
                    reader.skip(bytes);
            }
        }

        int read_moment_state(Reader &reader, SimulationAssembly::Distribution &d,
                              const std::string &name, bool apply)
        {
            const std::uint64_t nodes = reader.value<std::uint64_t>();
            const std::uint32_t dim = reader.value<std::uint32_t>();
            const std::uint32_t n_macro = reader.value<std::uint32_t>();
            const std::uint32_t n_pi = reader.value<std::uint32_t>();
            const std::uint32_t current = reader.value<std::uint32_t>();

            int layer = 0;
            std::visit(
                [&](auto &storage)
                {
                    using storage_t = std::decay_t<decltype(storage)>;
                    if constexpr (std::is_same_v<storage_t, std::monostate>)
                    {
                        throw std::runtime_error("checkpoint: case has no moment storage for '" +
                                                 name + "'");
                    }
                    else
                    {
                        auto &state = storage.storage();
                        using layout = typename std::decay_t<decltype(state)>::layout;
                        if (nodes != state.num_nodes() || dim != layout::dim ||
                            n_macro != layout::n_macro || n_pi != layout::n_pi)
                            throw std::runtime_error("checkpoint: moment layout mismatch for '" +
                                                     name + "'");
                        if (current != 0 && current != 1)
                            throw std::runtime_error("checkpoint: invalid moment layer for '" +
                                                     name + "'");
                        for (int l = 0; l < 2; ++l)
                        {
                            read_components(reader, state.state(l).macro, apply);
                            read_components(reader, state.state(l).pi, apply);
                        }
                        if (apply)
                            state.set_current_index(static_cast<int>(current));
                        layer = static_cast<int>(current);
                    }
                },
                d.moment_storage);
            return layer;
        }

        std::optional<int> read_distribution(Reader &reader, SimulationAssembly::Distribution &d,
                                             core::Index num_nodes, bool apply)
        {
            const std::string name = reader.name();
            const auto lattice = reader.value<std::uint32_t>();
            const auto representation =
                static_cast<RepresentationKind>(reader.value<std::uint8_t>());
            const bool has_macro = reader.value<std::uint8_t>() != 0;
            const bool has_force = reader.value<std::uint8_t>() != 0;
            (void)reader.value<std::uint8_t>();
            (void)reader.value<std::uint8_t>();
            const auto n_scalars = reader.value<std::uint32_t>();

            if (name != storage_name(d))
                throw std::runtime_error("checkpoint: distribution '" + name +
                                         "' does not exist in this case");
            if (lattice != static_cast<std::uint32_t>(d.lattice_tag))
                throw std::runtime_error("checkpoint: lattice mismatch for '" + name + "'");
            if (representation != d.representation)
                throw std::runtime_error("checkpoint: representation mismatch for '" + name + "'");

            if (representation == RepresentationKind::Pdf)
            {
                const std::uint64_t nodes = reader.value<std::uint64_t>();
                const std::uint64_t padded = reader.value<std::uint64_t>();
                const std::uint32_t components = reader.value<std::uint32_t>();

                auto &pdfs = *d.pdf_storage();
                if (nodes != pdfs.num_nodes() || padded != pdfs.padded_nodes() ||
                    components != pdfs.num_components())
                    throw std::runtime_error("checkpoint: layout mismatch for distribution '" +
                                             name + "'");
                read_components(reader, pdfs, apply);

                if (has_macro)
                {
                    if (!d.macro_storage)
                        throw std::runtime_error("checkpoint: case has no macro field for '" +
                                                 name + "'");
                    read_components(reader, *d.macro_storage, apply);
                }
                if (has_force)
                {
                    if (!d.force_storage)
                        throw std::runtime_error("checkpoint: case has no force field for '" +
                                                 name + "'");
                    read_components(reader, *d.force_storage, apply);
                }

                if (n_scalars != d.scalar_views.size())
                    throw std::runtime_error("checkpoint: scalar field count mismatch for '" +
                                             name + "'");
                const std::size_t scalar_bytes =
                    static_cast<std::size_t>(num_nodes) * sizeof(core::real_t);
                for (std::uint32_t s = 0; s < n_scalars; ++s)
                {
                    const std::string scalar = reader.name();
                    auto it = d.scalar_views.find(scalar);
                    if (it == d.scalar_views.end())
                        throw std::runtime_error("checkpoint: unknown scalar field '" + scalar +
                                                 "'");
                    if (apply)
                        reader.reals(it->second.data(), static_cast<std::size_t>(num_nodes));
                    else
                        reader.skip(scalar_bytes);
                }
                return std::nullopt;
            }
            return read_moment_state(reader, d, name, apply);
        }

        void read_block_flags(Reader &reader, SimulationAssembly::BlockState &blk, bool apply)
        {
            const std::uint64_t n_flags = reader.value<std::uint64_t>();
            if (blk.flag_field)
            {
                if (n_flags != blk.flag_field->num_nodes())
                    throw std::runtime_error("checkpoint: flag count mismatch");
                if (apply)
                {
                    std::vector<std::uint8_t> flags(static_cast<std::size_t>(n_flags));
                    reader.bytes(flags.data(), flags.size());
                    for (core::Index i = 0; i < blk.flag_field->num_nodes(); ++i)
                        blk.flag_field->set_flag(
                            i, static_cast<NodeFlag>(flags[static_cast<std::size_t>(i)]));
                }
                else
                {
                    reader.skip(static_cast<std::size_t>(n_flags));
                }
            }
            else
            {
                reader.skip(static_cast<std::size_t>(n_flags));
            }
        }

        void read_block_body(Reader &reader, SimulationAssembly::BlockState &blk, bool apply,
                             std::optional<int> &moment_layer)
        {
            const std::uint64_t nx = reader.value<std::uint64_t>();
            const std::uint64_t ny = reader.value<std::uint64_t>();
            const std::uint64_t nz = reader.value<std::uint64_t>();
            const std::uint32_t n_dist = reader.value<std::uint32_t>();

            if (nx != blk.nx || ny != blk.ny || nz != blk.nz)
                throw std::runtime_error("checkpoint: grid extent mismatch for block " +
                                         std::to_string(blk.block_id()));
            if (n_dist != blk.distributions.size())
                throw std::runtime_error(
                    "checkpoint: distribution count mismatch for block " +
                    std::to_string(blk.block_id()) + " (file=" + std::to_string(n_dist) +
                    ", case=" + std::to_string(blk.distributions.size()) + ")");

            for (auto &d : blk.distributions)
            {
                const auto layer = read_distribution(reader, d, blk.num_nodes(), apply);
                if (layer)
                {
                    if (moment_layer && *moment_layer != *layer)
                        throw std::runtime_error(
                            "checkpoint: moment layers disagree across blocks");
                    moment_layer = *layer;
                }
            }
            read_block_flags(reader, blk, apply);
        }

        io::StateGridInfo make_grid_info(const SimulationAssembly &sim)
        {
            io::StateGridInfo grid;
            const domain::GridGeometry geometry(sim.global_domain);
            grid.nx = geometry.dims().x;
            grid.ny = geometry.dims().y;
            grid.nz = geometry.dims().z;
            grid.periodic_x = sim.global_domain.per_x;
            grid.periodic_y = sim.global_domain.per_y;
            grid.periodic_z = sim.global_domain.per_z;
            for (int axis = 0; axis < 3; ++axis)
            {
                grid.domain_min[axis] = sim.global_domain.domain_min[axis];
                grid.spacing[axis] = sim.global_domain.dx[axis];
            }
            return grid;
        }

        io::StateBlockLayout make_block_layout(const SimulationAssembly::BlockState &blk)
        {
            io::StateBlockLayout layout;
            layout.block_id = blk.block_id();
            const domain::BlockDomain block_domain = blk.domain();
            layout.offset_x = block_domain.off_x();
            layout.offset_y = block_domain.off_y();
            layout.offset_z = block_domain.off_z();
            layout.nx = blk.nx;
            layout.ny = blk.ny;
            layout.nz = blk.nz;
            layout.halo_x = block_domain.halo_x();
            layout.halo_y = block_domain.halo_y();
            layout.halo_z = block_domain.halo_z();
            layout.level = static_cast<core::Index>(block_domain.level());
            layout.periodic_x = block_domain.per_x();
            layout.periodic_y = block_domain.per_y();
            layout.periodic_z = block_domain.per_z();
            return layout;
        }

        RepresentationKind assembly_representation(const SimulationAssembly &sim)
        {
            for (const auto &blk : sim.blocks)
                for (const auto &d : blk.distributions)
                    if (d.representation == RepresentationKind::Moment)
                        return RepresentationKind::Moment;
            return RepresentationKind::Pdf;
        }

        io::StateHeader make_assembly_header(const SimulationAssembly &sim, core::Index step,
                                             int parity)
        {
            io::StateHeader header;
            header.version = io::kStateVersion;
            header.real_size = static_cast<std::uint32_t>(sizeof(core::real_t));
            header.container = io::StateContainer::Assembly;
            header.representation = assembly_representation(sim);
            header.lattice_tag = 0;
            header.dimension = 0;
            for (const auto &blk : sim.blocks)
            {
                if (!blk.distributions.empty())
                {
                    header.lattice_tag =
                        static_cast<std::uint32_t>(blk.distributions.front().lattice_tag);
                    header.dimension = static_cast<std::uint32_t>(
                        lattice_d(blk.distributions.front().lattice_tag));
                    break;
                }
            }
            header.grid = make_grid_info(sim);
            header.step = step;
            header.parity = parity;
            auto &mpi = communication::MpiGuard::instance();
            header.rank = static_cast<std::uint32_t>(mpi.rank());
            header.rank_count = static_cast<std::uint32_t>(mpi.size());
            header.blocks.reserve(sim.blocks.size() +
                                  (sim.fine_level ? sim.fine_level->blocks.size() : 0u));
            for (const auto &blk : sim.blocks)
                header.blocks.push_back(make_block_layout(blk));
            if (sim.fine_level)
                for (const auto &blk : sim.fine_level->blocks)
                    header.blocks.push_back(make_block_layout(blk));
            if (sim.driver && sim.driver->has_level_hierarchy())
                header.level_clocks = sim.driver->level_clocks();
            return header;
        }

        void validate_assembly_header(const SimulationAssembly &sim, const io::StateHeader &file)
        {
            if (file.container != io::StateContainer::Assembly)
                throw std::runtime_error("checkpoint: container mismatch");
            if (file.parity != 0 && file.parity != 1)
                throw std::runtime_error("checkpoint: bad parity");

            const io::StateGridInfo expected_grid = make_grid_info(sim);
            bool grid_ok = file.grid.nx == expected_grid.nx && file.grid.ny == expected_grid.ny &&
                           file.grid.nz == expected_grid.nz &&
                           file.grid.periodic_x == expected_grid.periodic_x &&
                           file.grid.periodic_y == expected_grid.periodic_y &&
                           file.grid.periodic_z == expected_grid.periodic_z;
            for (int axis = 0; axis < 3; ++axis)
                if (file.grid.domain_min[axis] != expected_grid.domain_min[axis] ||
                    file.grid.spacing[axis] != expected_grid.spacing[axis])
                    grid_ok = false;
            if (!grid_ok)
                throw std::runtime_error(
                    "checkpoint: global geometry mismatch (extent, periodicity or "
                    "domain spacing differs from the compiled case)");

            const std::size_t expected_block_count =
                sim.blocks.size() +
                (sim.fine_level ? sim.fine_level->blocks.size() : std::size_t{0});
            if (file.blocks.size() != expected_block_count)
                throw std::runtime_error(
                    "checkpoint: block count mismatch (file=" + std::to_string(file.blocks.size()) +
                    ", case=" + std::to_string(expected_block_count) + ")");

            std::unordered_map<core::Index, const io::StateBlockLayout *> file_by_id;
            for (const auto &block : file.blocks)
            {
                if (!file_by_id.emplace(block.block_id, &block).second)
                    throw std::runtime_error("checkpoint: duplicate block id " +
                                             std::to_string(block.block_id));
            }
            std::unordered_map<core::Index, const io::StateBlockLayout *> expected_by_id;
            auto validate_block_set = [&](const SimulationAssembly &part)
            {
                for (const auto &blk : part.blocks)
                {
                    const io::StateBlockLayout layout = make_block_layout(blk);
                    expected_by_id.emplace(layout.block_id, nullptr);
                    auto it = file_by_id.find(layout.block_id);
                    if (it == file_by_id.end())
                        throw std::runtime_error("checkpoint: block " +
                                                 std::to_string(layout.block_id) +
                                                 " is missing from the file");
                    const io::StateBlockLayout &found = *it->second;
                    if (found.offset_x != layout.offset_x || found.offset_y != layout.offset_y ||
                        found.offset_z != layout.offset_z || found.halo_x != layout.halo_x ||
                        found.halo_y != layout.halo_y || found.halo_z != layout.halo_z ||
                        found.level != layout.level || found.periodic_x != layout.periodic_x ||
                        found.periodic_y != layout.periodic_y ||
                        found.periodic_z != layout.periodic_z)
                        throw std::runtime_error("checkpoint: block geometry mismatch for block " +
                                                 std::to_string(layout.block_id) +
                                                 " (offset, halo, level or periodicity differs)");
                    if (found.nx != layout.nx || found.ny != layout.ny || found.nz != layout.nz)
                        throw std::runtime_error("checkpoint: grid extent mismatch for block " +
                                                 std::to_string(layout.block_id));
                }
            };
            validate_block_set(sim);
            if (sim.fine_level)
                validate_block_set(*sim.fine_level);
            for (const auto &entry : file_by_id)
                if (expected_by_id.find(entry.first) == expected_by_id.end())
                    throw std::runtime_error("checkpoint: block " + std::to_string(entry.first) +
                                             " in the file is not owned by this rank");

            std::vector<int> expected_levels;
            if (sim.driver && sim.driver->has_level_hierarchy())
            {
                const auto &clocks = sim.driver->level_clocks();
                expected_levels.reserve(clocks.size());
                for (const auto &clock : clocks)
                    expected_levels.push_back(clock.level);
            }
            if (file.level_clocks.size() != expected_levels.size())
                throw std::runtime_error("checkpoint: level clock count mismatch (file=" +
                                         std::to_string(file.level_clocks.size()) +
                                         ", case=" + std::to_string(expected_levels.size()) + ")");
            for (std::size_t index = 0; index < expected_levels.size(); ++index)
            {
                if (file.level_clocks[index].level != expected_levels[index])
                    throw std::runtime_error("checkpoint: level clock identity mismatch at index " +
                                             std::to_string(index));
                if (file.level_clocks[index].parity != 0 && file.level_clocks[index].parity != 1)
                    throw std::runtime_error("checkpoint: bad level parity");
            }
            if (!file.level_clocks.empty())
            {
                const core::LevelClock &coarse = file.level_clocks.front();
                if (coarse.step != file.step || coarse.parity != file.parity)
                    throw std::runtime_error(
                        "checkpoint: coarse level clock disagrees with the snapshot clock");
            }
        }

        SimulationAssembly::BlockState *find_local_block(SimulationAssembly &sim,
                                                         core::Index block_id)
        {
            for (auto &blk : sim.blocks)
                if (blk.block_id() == block_id)
                    return &blk;
            if (sim.fine_level)
                for (auto &blk : sim.fine_level->blocks)
                    if (blk.block_id() == block_id)
                        return &blk;
            return nullptr;
        }

        int block_parity(const io::StateHeader &file, const io::StateBlockLayout &block)
        {
            for (const core::LevelClock &clock : file.level_clocks)
                if (clock.level == static_cast<int>(block.level))
                    return clock.parity;
            return file.parity;
        }

        std::unique_ptr<io::IStateCodec> make_distribution_codec(
            SimulationAssembly::Distribution &d, const io::StateHeader &file,
            const io::StateBlockLayout &block)
        {
            const int parity = block_parity(file, block);
            if (d.representation == RepresentationKind::Pdf)
            {
                std::unique_ptr<io::IStateCodec> codec;
                dispatch_by_lattice(d.lattice_tag,
                                    [&](auto lat)
                                    {
                                        using lattice_type = typename decltype(lat)::type;
                                        auto &pdfs = d.pdf_view<lattice_type>();
                                        auto *macro = d.macro_view ? &*d.macro_view : nullptr;
                                        auto *force = (d.force_storage && d.force_view)
                                                          ? &*d.force_view
                                                          : nullptr;
                                        codec = std::make_unique<io::PdfStateCodec<lattice_type>>(
                                            pdfs, macro, nullptr, file.step, parity, file.grid,
                                            block, nullptr, force, &d.scalar_views);
                                    });
                if (!codec)
                    throw std::runtime_error("checkpoint: unknown lattice for distribution '" +
                                             d.name + "'");
                return codec;
            }

            std::unique_ptr<io::IStateCodec> codec;
            std::visit(
                [&](auto &storage)
                {
                    using storage_t = std::decay_t<decltype(storage)>;
                    if constexpr (std::is_same_v<storage_t, std::monostate>)
                    {
                        throw std::runtime_error("checkpoint: moment distribution has no storage");
                    }
                    else
                    {
                        using raw_storage_t = typename storage_t::storage_t;
                        constexpr int dimension = raw_storage_t::layout::dim;
                        codec = std::make_unique<io::MomentStateCodec<dimension>>(
                            storage.storage(), file.step, parity, file.grid, block, core::real_t(0),
                            io::StateContainer::Assembly);
                    }
                },
                d.moment_storage);
            return codec;
        }

        void write_assembly_payload(io::StateSink &sink, SimulationAssembly &sim,
                                    const io::StateHeader &file)
        {
            for (const auto &block_layout : file.blocks)
            {
                auto *blk = find_local_block(sim, block_layout.block_id);
                if (blk == nullptr)
                    throw std::runtime_error("checkpoint: block " +
                                             std::to_string(block_layout.block_id) +
                                             " is not present in this assembly");
                io::write_value<std::uint32_t>(
                    sink, static_cast<std::uint32_t>(blk->distributions.size()));
                for (auto &d : blk->distributions)
                {
                    io::write_value<std::uint32_t>(sink, static_cast<std::uint32_t>(d.name.size()));
                    sink.write(d.name.data(), d.name.size());
                    io::write_value<std::uint32_t>(sink, static_cast<std::uint32_t>(d.lattice_tag));
                    io::write_value<std::uint8_t>(sink,
                                                  static_cast<std::uint8_t>(d.representation));
                    auto codec = make_distribution_codec(d, file, block_layout);
                    codec->write_payload(sink);
                }
                if (blk->flag_field)
                {
                    const core::Index count = blk->flag_field->num_nodes();
                    io::write_value<std::uint64_t>(sink, static_cast<std::uint64_t>(count));
                    sink.write(blk->flag_field->data(), static_cast<std::size_t>(count));
                }
                else
                {
                    io::write_value<std::uint64_t>(sink, 0);
                }
            }
        }

        void read_assembly_payload(io::StateSource &source, const io::StateHeader &file,
                                   SimulationAssembly &sim, bool apply)
        {
            for (const auto &block_layout : file.blocks)
            {
                auto *blk = find_local_block(sim, block_layout.block_id);
                if (blk == nullptr)
                    throw std::runtime_error("checkpoint: block " +
                                             std::to_string(block_layout.block_id) +
                                             " in the file is not owned by this rank");
                const auto n_dist = io::read_value<std::uint32_t>(source);
                if (n_dist != blk->distributions.size())
                    throw std::runtime_error(
                        "checkpoint: distribution count mismatch for block " +
                        std::to_string(block_layout.block_id) + " (file=" + std::to_string(n_dist) +
                        ", case=" + std::to_string(blk->distributions.size()) + ")");
                for (auto &d : blk->distributions)
                {
                    const std::string name = io::read_state_name(source);
                    const auto lattice = io::read_value<std::uint32_t>(source);
                    const auto representation =
                        static_cast<RepresentationKind>(io::read_value<std::uint8_t>(source));
                    if (name != d.name)
                        throw std::runtime_error("checkpoint: distribution '" + name +
                                                 "' does not exist in this case");
                    if (lattice != static_cast<std::uint32_t>(d.lattice_tag))
                        throw std::runtime_error("checkpoint: lattice mismatch for '" + name + "'");
                    if (representation != d.representation)
                        throw std::runtime_error("checkpoint: representation mismatch for '" +
                                                 name + "'");
                    auto codec = make_distribution_codec(d, file, block_layout);
                    codec->validate_header(file);
                    codec->read_payload(source, file, apply);
                }
                const auto n_flags = io::read_value<std::uint64_t>(source);
                if (blk->flag_field)
                {
                    if (n_flags != blk->flag_field->num_nodes())
                        throw std::runtime_error("checkpoint: flag count mismatch");
                    if (apply)
                        source.read(blk->flag_field->data(), static_cast<std::size_t>(n_flags));
                    else
                        source.skip(static_cast<std::size_t>(n_flags));
                }
                else
                {
                    source.skip(static_cast<std::size_t>(n_flags));
                }
            }
        }

        CheckpointSummary parse_legacy_v5_body(Reader &reader, SimulationAssembly &sim, bool apply)
        {
            const std::uint32_t real_size = reader.value<std::uint32_t>();
            if (real_size != sizeof(core::real_t))
                throw std::runtime_error(
                    "checkpoint: precision mismatch (file=" + std::to_string(real_size) +
                    " bytes, build=" + std::to_string(sizeof(core::real_t)) + " bytes)");

            CheckpointSummary summary;
            std::optional<int> moment_layer;
            summary.step = static_cast<core::Index>(reader.value<std::uint64_t>());
            summary.parity = static_cast<int>(reader.value<std::int32_t>());
            const std::uint32_t n_blocks = reader.value<std::uint32_t>();
            io::check_state_count(n_blocks, sim.blocks.size(), "block count");
            const std::uint32_t rank = reader.value<std::uint32_t>();
            const std::uint32_t size = reader.value<std::uint32_t>();
            auto &mpi = communication::MpiGuard::instance();
            if (apply && mpi.enabled() && size != static_cast<std::uint32_t>(mpi.size()))
                OPENCAL_WARN("Checkpoint: MPI size mismatch (file=", size, ", run=", mpi.size(),
                             ") — the restored blocks may not match this decomposition");
            (void)rank;

            const std::uint64_t global_nx = reader.value<std::uint64_t>();
            const std::uint64_t global_ny = reader.value<std::uint64_t>();
            const std::uint64_t global_nz = reader.value<std::uint64_t>();
            const std::uint32_t periodic_mask = reader.value<std::uint32_t>();
            core::real_t domain_min[3] = {};
            core::real_t spacing[3] = {};
            for (int axis = 0; axis < 3; ++axis)
                domain_min[axis] = reader.value<core::real_t>();
            for (int axis = 0; axis < 3; ++axis)
                spacing[axis] = reader.value<core::real_t>();

            const domain::GridGeometry global_geometry(sim.global_domain);
            const std::uint32_t expected_mask = (sim.global_domain.per_x ? 1u : 0u) |
                                                (sim.global_domain.per_y ? 2u : 0u) |
                                                (sim.global_domain.per_z ? 4u : 0u);
            bool global_geometry_valid = true;
            if (global_nx != static_cast<std::uint64_t>(global_geometry.dims().x) ||
                global_ny != static_cast<std::uint64_t>(global_geometry.dims().y) ||
                global_nz != static_cast<std::uint64_t>(global_geometry.dims().z) ||
                periodic_mask != expected_mask)
                global_geometry_valid = false;
            for (int axis = 0; axis < 3; ++axis)
                if (domain_min[axis] != sim.global_domain.domain_min[axis] ||
                    spacing[axis] != sim.global_domain.dx[axis])
                    global_geometry_valid = false;
            if (!global_geometry_valid)
                throw std::runtime_error(
                    "checkpoint: global geometry mismatch (extent, periodicity or "
                    "domain spacing differs from the compiled case)");

            if (n_blocks != sim.blocks.size())
                throw std::runtime_error(
                    "checkpoint: block count mismatch (file=" + std::to_string(n_blocks) +
                    ", case=" + std::to_string(sim.blocks.size()) + ")");

            std::unordered_map<core::Index, SimulationAssembly::BlockState *> by_id;
            for (auto &blk : sim.blocks)
            {
                if (!by_id.emplace(blk.block_id(), &blk).second)
                    throw std::runtime_error("checkpoint: duplicate local block id " +
                                             std::to_string(blk.block_id()));
            }

            for (std::uint32_t b = 0; b < n_blocks; ++b)
            {
                const auto file_id = static_cast<core::Index>(reader.value<std::uint32_t>());
                auto it = by_id.find(file_id);
                if (it == by_id.end())
                    throw std::runtime_error("checkpoint: block " + std::to_string(file_id) +
                                             " in the file is not owned by this rank");
                const std::uint64_t off_x = reader.value<std::uint64_t>();
                const std::uint64_t off_y = reader.value<std::uint64_t>();
                const std::uint64_t off_z = reader.value<std::uint64_t>();
                const std::uint32_t halo_x = reader.value<std::uint32_t>();
                const std::uint32_t halo_y = reader.value<std::uint32_t>();
                const std::uint32_t halo_z = reader.value<std::uint32_t>();
                const std::uint32_t level = reader.value<std::uint32_t>();
                const std::uint32_t block_periodic_mask = reader.value<std::uint32_t>();
                const domain::BlockDomain expected_domain = it->second->domain();
                const std::uint32_t expected_block_mask = (expected_domain.per_x() ? 1u : 0u) |
                                                          (expected_domain.per_y() ? 2u : 0u) |
                                                          (expected_domain.per_z() ? 4u : 0u);
                if (off_x != static_cast<std::uint64_t>(expected_domain.off_x()) ||
                    off_y != static_cast<std::uint64_t>(expected_domain.off_y()) ||
                    off_z != static_cast<std::uint64_t>(expected_domain.off_z()) ||
                    halo_x != static_cast<std::uint32_t>(expected_domain.halo_x()) ||
                    halo_y != static_cast<std::uint32_t>(expected_domain.halo_y()) ||
                    halo_z != static_cast<std::uint32_t>(expected_domain.halo_z()) ||
                    level != static_cast<std::uint32_t>(expected_domain.level()) ||
                    block_periodic_mask != expected_block_mask)
                    throw std::runtime_error("checkpoint: block geometry mismatch for block " +
                                             std::to_string(file_id) +
                                             " (offset, halo, level or periodicity differs)");
                read_block_body(reader, *it->second, apply, moment_layer);
                by_id.erase(it);
            }

            const std::uint64_t stored = reader.trailer();
            if (stored != reader.checksum())
                throw std::runtime_error("checkpoint: checksum mismatch");
            if (moment_layer && *moment_layer != summary.parity)
                throw std::runtime_error(
                    "checkpoint: moment state layer disagrees with snapshot parity");
            return summary;
        }

        /// Parses a complete snapshot byte stream.  `apply == false` validates
        /// metadata, block ids, layers and checksum without touching state.
        CheckpointSummary parse_snapshot_body(SimulationAssembly &sim, std::istream &in, bool apply)
        {
            Reader reader(in);
            const std::uint64_t magic = reader.raw_value<std::uint64_t>();
            const std::uint32_t version = reader.raw_value<std::uint32_t>();
            if (magic == io::kStateMagic)
            {
                if (version != io::kStateVersion)
                    throw std::runtime_error(io::state_version_error(version));
                reader.start_checksum(io::ChecksumAlgorithm::Crc64);
                reader.feed_checksum(&magic, sizeof(magic));
                reader.feed_checksum(&version, sizeof(version));
                io::StateHeader file;
                file.version = version;
                // The limit follows the compiled assembly so a legitimate case
                // with more than the generic cap still reads its own snapshot.
                const std::size_t max_blocks =
                    sim.blocks.size() +
                    (sim.fine_level ? sim.fine_level->blocks.size() : std::size_t{0});
                io::read_state_header_fields(reader, file, max_blocks);
                validate_assembly_header(sim, file);
                CheckpointSummary summary;
                summary.step = file.step;
                summary.parity = file.parity;
                summary.level_clocks = file.level_clocks;
                read_assembly_payload(reader, file, sim, apply);
                const std::uint64_t stored = reader.trailer();
                if (stored != reader.checksum())
                    throw std::runtime_error("checkpoint: checksum mismatch");
                return summary;
            }
            if (magic == kLegacyAssemblyMagic)
            {
                if (version != kLegacyV5Version)
                    throw std::runtime_error(io::state_version_error(version));
                reader.start_checksum(io::ChecksumAlgorithm::Crc64);
                reader.feed_checksum(&magic, sizeof(magic));
                reader.feed_checksum(&version, sizeof(version));
                return parse_legacy_v5_body(reader, sim, apply);
            }
            throw std::runtime_error("checkpoint: bad magic");
        }

    } // namespace

    // ── 后台落盘：主线程 staging，任务只持有拷贝 ──────────────────────────

    namespace
    {
        void sync_scheme_host(SimulationAssembly &sim)
        {
            if (sim.scheme)
                sim.scheme->sync_host_state();
            if (sim.auxiliary_scheme)
                sim.auxiliary_scheme->sync_host_state();
        }

        io::ChecksumAlgorithm checksum_algorithm_of(const std::vector<char> &body)
        {
            std::uint32_t version = 0;
            constexpr std::size_t offset = sizeof(std::uint64_t);
            if (body.size() >= offset + sizeof(version))
                std::memcpy(&version, body.data() + offset, sizeof(version));
            return version >= kCrcVersion ? io::ChecksumAlgorithm::Crc64
                                          : io::ChecksumAlgorithm::Fnv1a;
        }

        std::uint64_t checksum_of(const std::vector<char> &body)
        {
            io::Checksum hash(checksum_algorithm_of(body));
            if (!body.empty())
                hash.update(body.data(), body.size());
            return hash.value();
        }

        bool write_payload_atomically(const std::string &path, const std::vector<char> &body,
                                      std::uint64_t checksum)
        {
            const std::string tmp = path + ".tmp";
            {
                std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
                if (!out.is_open())
                    return false;
                out.write(body.data(), static_cast<std::streamsize>(body.size()));
                out.write(reinterpret_cast<const char *>(&checksum), sizeof(checksum));
                out.flush();
                if (!out.good())
                {
                    out.close();
                    std::error_code ec;
                    std::filesystem::remove(tmp, ec);
                    return false;
                }
                out.close();
                if (out.fail())
                {
                    std::error_code ec;
                    std::filesystem::remove(tmp, ec);
                    return false;
                }
            }
            if (!io::replace_file(path, tmp))
            {
                std::error_code ec;
                std::filesystem::remove(tmp, ec);
                return false;
            }
            return true;
        }
    } // namespace

    std::string checkpoint_directory(const CheckpointSpec &spec, const std::string &output_dir)
    {
        std::filesystem::path dir(spec.directory);
        if (dir.is_relative())
            dir = std::filesystem::path(output_dir) / dir;
        return dir.string();
    }

    // ========================================================================
    //  AssemblyCheckpointCodec
    // ========================================================================

    AssemblyCheckpointCodec::AssemblyCheckpointCodec(SimulationAssembly &sim, core::Index step,
                                                     int parity)
        : sim_(sim)
    {
        summary_.step = step;
        summary_.parity = parity;
    }

    RepresentationKind AssemblyCheckpointCodec::representation() const
    {
        return assembly_representation(sim_);
    }

    io::StateHeader AssemblyCheckpointCodec::header() const
    {
        return make_assembly_header(sim_, summary_.step, summary_.parity);
    }

    void AssemblyCheckpointCodec::validate_header(const io::StateHeader &file) const
    {
        validate_assembly_header(sim_, file);
    }

    void AssemblyCheckpointCodec::write_payload(io::StateSink &sink) const
    {
        write_assembly_payload(sink, sim_, header());
    }

    void AssemblyCheckpointCodec::read_payload(io::StateSource &source, const io::StateHeader &file,
                                               bool apply)
    {
        read_assembly_payload(source, file, sim_, apply);
    }

    void AssemblyCheckpointCodec::apply_header(const io::StateHeader &file)
    {
        summary_.step = file.step;
        summary_.parity = file.parity;
        summary_.level_clocks = file.level_clocks;
    }

    std::optional<domain::AnyFieldView> AssemblyCheckpointCodec::field_snapshot() const
    {
        return std::nullopt;
    }

    void AssemblyCheckpointCodec::write(std::ostream &out) const
    {
        sync_scheme_host(sim_);
        io::IStateCodec::write(out);
    }

    void AssemblyCheckpointCodec::encode(std::vector<char> &body) const
    {
        sync_scheme_host(sim_);
        BufferWriter writer(body);
        const io::StateHeader file = header();
        io::write_state_header(writer, file);
        write_assembly_payload(writer, sim_, file);
    }

    void AssemblyCheckpointCodec::read(std::istream &in)
    {
        const std::streampos start = in.tellg();
        if (start < std::streampos(0))
            throw std::runtime_error("checkpoint: input stream is not seekable");
        (void)parse_snapshot_body(sim_, in, false);
        in.clear();
        in.seekg(start);
        if (!in)
            throw std::runtime_error("checkpoint: cannot rewind checkpoint stream");
        summary_ = parse_snapshot_body(sim_, in, true);
    }

    // ========================================================================
    //  Driver-facing helpers
    // ========================================================================

    bool publish_staged_snapshot(const std::string &path, const std::vector<char> &body)
    {
        return write_payload_atomically(path, body, checksum_of(body));
    }

    bool save_checkpoint(SimulationAssembly &sim, core::Index step, int parity,
                         const CheckpointSpec &spec, const std::string &output_dir)
    {
        if (!sim.driver)
            return false;
        io::CheckpointManager manager(checkpoint_directory(spec, output_dir), spec.keep);
        AssemblyCheckpointCodec codec(sim, step, parity);
        return manager.save(step, codec);
    }

    void cleanup_checkpoints(const CheckpointSpec &spec, const std::string &output_dir)
    {
        if (spec.keep <= 0)
            return;
        io::CheckpointManager manager(checkpoint_directory(spec, output_dir), spec.keep);
        manager.cleanup();
    }

    bool restore_checkpoint(SimulationAssembly &sim, const CheckpointSpec &spec,
                            const std::string &output_dir, CheckpointSummary &summary)
    {
        io::CheckpointManager manager(checkpoint_directory(spec, output_dir), spec.keep);
        const auto steps = manager.list();
        const bool local_had_files = !steps.empty();
        std::ifstream in;
        std::string path;
        CheckpointSummary local_summary;
        bool ok = false;
        std::string local_error;
        if (!local_had_files)
        {
            OPENCAL_INFO("No checkpoint in ", manager.dir(), " — starting from step 0");
        }
        else
        {
            path = manager.path_for(steps.back());
            in.open(path, std::ios::binary);
            if (!in.is_open())
            {
                local_error = "cannot read checkpoint '" + path + "'";
                OPENCAL_ERROR("CheckpointManager: cannot read ", path);
            }
            else
            {
                try
                {
                    // 先完整校验但不写状态，等所有 rank 对「能否恢复、恢复到
                    // 哪一步」达成一致后才真正应用；任何一步不一致都不会让
                    // 某些 rank 带着快照状态、另一些带着初始状态继续推进。
                    local_summary = parse_snapshot_body(sim, in, false);
                    ok = true;
                }
                catch (const std::exception &ex)
                {
                    local_error = ex.what();
                    OPENCAL_ERROR("CheckpointManager: ", path, ": ", ex.what());
                }
            }
        }

        const bool any = communication::global_lor(local_had_files);
        if (!any)
            return false;
        const bool all_ok = communication::global_land(ok);
        if (!all_ok)
        {
            const std::string detail =
                local_error.empty()
                    ? std::string("incompatible or corrupt checkpoint on at least one rank")
                    : local_error;
            throw std::runtime_error("checkpoint restore failed: " + detail);
        }

        // Exact uint64_t comparison avoids FP32 truncation for step counts > 2^24.
        const std::uint64_t local_step = static_cast<std::uint64_t>(local_summary.step);
        const std::uint64_t local_parity =
            static_cast<std::uint64_t>(static_cast<std::uint32_t>(local_summary.parity));
        std::array<std::uint64_t, 4> extremes{local_step, ~local_step, local_parity, ~local_parity};
        communication::global_max_array_u64(
            core::span<std::uint64_t>(extremes.data(), extremes.size()));
        const bool same_step = extremes[0] == local_step && extremes[1] == ~local_step;
        const bool same_parity = extremes[2] == local_parity && extremes[3] == ~local_parity;
        if (!same_step || !same_parity)
        {
            throw std::runtime_error(
                "checkpoint restore picked different steps or layers across ranks");
        }

        in.clear();
        in.seekg(0);
        if (!in)
            throw std::runtime_error("checkpoint: cannot rewind validated checkpoint '" + path +
                                     "'");
        // 校验遍历已确认整份字节与当前装配匹配；这里写入失败属于磁盘错误，
        // 直接抛出终止运行，不退回第 0 步掩盖半份恢复状态。
        const CheckpointSummary applied = parse_snapshot_body(sim, in, true);
        summary = applied;
        OPENCAL_INFO("Checkpoint restored: ", path);
        return true;
    }

    void publish_restored_state(SimulationAssembly &sim, core::Index step, int parity)
    {
        CheckpointSummary summary;
        summary.step = step;
        summary.parity = parity;
        if (sim.driver && sim.driver->has_level_hierarchy())
        {
            summary.level_clocks.reserve(sim.driver->level_clocks().size());
            for (const auto &clock : sim.driver->level_clocks())
            {
                const core::Index scaled =
                    clock.level == 0
                        ? step
                        : step * (core::Index(1) << static_cast<unsigned>(clock.level));
                summary.level_clocks.push_back(
                    core::LevelClock{clock.level, scaled, clock.level == 0 ? parity : 0});
            }
        }
        publish_restored_state(sim, summary);
    }

    void publish_restored_state(SimulationAssembly &sim, const CheckpointSummary &summary)
    {
        const bool hierarchy = sim.driver && sim.driver->has_level_hierarchy();
        if (hierarchy)
        {
            sim.driver->restore_level_clocks(summary.level_clocks);
        }
        else
        {
            if (sim.scheme)
            {
                sim.scheme->set_clock(summary.step, summary.parity);
                sim.scheme->state_restored();
            }
            if (sim.driver)
                sim.driver->set_clock(summary.step, summary.parity);
        }
        // 恢复可能落在与已缓存快照相同的 (step, parity) 上：内容已被替换而键
        // 没变，必须在发布时钟前撤销观测服务的同步标记与宏观快照。
        if (sim.observation_services)
            sim.observation_services->state_restored();
        if (sim.fine_level && sim.fine_level->observation_services)
            sim.fine_level->observation_services->state_restored();

#ifdef OPENCAL_ENABLE_CUDA
        if (sim.device_assemblies.empty())
            return;
        auto &device = sim.device_assemblies.front();
        // 设备分布按块顺序平铺：块的分布依次接在前一块之后，恢复时按同一
        // 顺序对齐，不能只看第一块。没有引擎或非 PDF 的分布不会在设备上
        // 建立镜像，跳过它们时不能推进设备下标，否则后续分布会整体错位。
        std::size_t dev_index = 0;
        auto upload_blocks = [&](auto &blocks)
        {
            for (auto &host_block : blocks)
            {
                for (auto &host : host_block.distributions)
                {
                    if (!host.engine)
                        continue;
                    if (host.representation != RepresentationKind::Pdf || !host.state)
                        continue;
                    if (!backend::collision_has_device_mirror(host.collision_type))
                        continue;
                    if (dev_index >= device.distributions.size())
                    {
                        OPENCAL_ERROR("publish_restored_state: device has no mirror "
                                      "for host distribution '",
                                      host.name, "'");
                        return false;
                    }
                    auto &dev = device.distributions[dev_index++];
                    dev.pdf_storage.copy_from_host(*host.pdf_storage());
                    if (host.macro_storage)
                        dev.macro_storage.copy_from_host(*host.macro_storage);
                    if (host.force_storage && dev.force_storage)
                        dev.force_storage->copy_from_host(*host.force_storage);
                    for (const auto &entry : host.scalar_views)
                    {
                        auto it = dev.scalar_storages.find(entry.first);
                        if (it == dev.scalar_storages.end())
                            continue;
                        it->second.copy_from_host(
                            entry.second.data(),
                            static_cast<core::Index>(entry.second.num_nodes()));
                    }
                }
            }
            return true;
        };
        if (!upload_blocks(sim.blocks))
            return;
        if (sim.fine_level && !upload_blocks(sim.fine_level->blocks))
            return;
        if (dev_index != device.distributions.size())
            OPENCAL_WARN("publish_restored_state: device holds ", device.distributions.size(),
                         " distributions but only ", dev_index, " match host distributions");
#endif
    }

    // ========================================================================
    //  CheckpointObserver
    // ========================================================================

    CheckpointObserver::CheckpointObserver(SimulationAssembly &sim, CheckpointSpec spec,
                                           std::string output_dir)
        : sim_(sim), spec_(spec), output_dir_(std::move(output_dir)), sink_(sim.export_sink())
    {
        // 目录在主线程建好：后台任务只写已存在的目录，不做事先的目录创建。
        std::error_code ec;
        std::filesystem::create_directories(checkpoint_directory(spec_, output_dir_), ec);
        if (ec)
            OPENCAL_ERROR("CheckpointObserver: cannot create ",
                          checkpoint_directory(spec_, output_dir_), ": ", ec.message());
    }

    bool CheckpointObserver::should_execute(core::Index step) const
    {
        return spec_.interval > 0 && step > 0 && step % spec_.interval == 0;
    }

    void CheckpointObserver::process(core::Index step, int parity) const
    {
        io::CheckpointManager manager(checkpoint_directory(spec_, output_dir_), spec_.keep);

        // 保留策略只由主线程执行：后台任务只写自己那一步的文件（临时文件 +
        // rename），既不列举目录也不删除。目录里尚未出现的在途快照不参与
        // 本次裁剪，因此不会删掉仍在写的步号。
        manager.cleanup();

        // 主线程只做 staging：整份快照先序列化到内存，后台任务拿到的是这份
        // 拷贝。路径与 rank 后缀都在这里定死，后台线程只写字节。
        std::vector<char> body;
        AssemblyCheckpointCodec codec(sim_, step, parity);
        codec.encode(body);

        const std::string path = manager.path_for(step);

        auto payload = std::make_shared<std::vector<char>>(std::move(body));
        const std::size_t payload_bytes = payload->size();

        // 快照是可选的：失败只让这一份作废。类别表把它定为 NonFatal，未绑定
        // 执行器时记 ERROR、绑定执行器后由 drain 带步号上报，运行都继续。
        sink_.publish(io::staged_artifact_with(io::ArtifactClass::Checkpoint, step, {path},
                                               payload_bytes, std::move(payload),
                                               [path](const std::vector<char> &bytes)
                                               { return publish_staged_snapshot(path, bytes); }));
    }

} // namespace opencal::pipeline
