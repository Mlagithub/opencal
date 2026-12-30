#pragma once

#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/io/state_codec.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>

#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>

namespace opencal::io
{

    /**
     * @brief Serializes the double-buffered moment state of one block.
     *
     * Both layers are stored in physical order so a restore does not depend on
     * which layer was live.  The header carries the clock, parity and block
     * layout; the payload carries the layer layout and component bytes.  The
     * same field view is exposed for field snapshot export.
     */
    template <int D, class MacroT = core::real_t, class PiT = core::real_t>
    class MomentStateCodec final : public IStateCodec
    {
      public:
        using storage_t = opencal::representation::moment::MomentStorage<D, MacroT, PiT>;
        using view_t = opencal::representation::moment::MomentView<D, MacroT, PiT>;
        using layout = opencal::representation::moment::MomentLayout<D>;

        MomentStateCodec(storage_t &storage, core::Index step, int parity,
                         const StateGridInfo &grid, const StateBlockLayout &block,
                         core::real_t omega = core::real_t(0),
                         StateContainer container = StateContainer::Single)
            : storage_(&storage), step_(step), parity_(parity), omega_(omega), grid_(grid),
              block_(block), container_(container)
        {
        }

        /// Binds an already materialized layer for field snapshot export.
        explicit MomentStateCodec(view_t &view) : view_(&view), container_(StateContainer::Single)
        {
        }

        StateHeader header() const override
        {
            StateHeader result;
            result.version = kStateVersion;
            result.real_size = static_cast<std::uint32_t>(sizeof(core::real_t));
            result.container = container_;
            result.representation = RepresentationKind::Moment;
            result.lattice_tag = 0;
            result.dimension = static_cast<std::uint32_t>(D);
            result.grid = grid_;
            result.step = step_;
            result.parity =
                parity_ >= 0 ? parity_ : (storage_ != nullptr ? storage_->current_index() : 0);
            result.rank = static_cast<std::uint32_t>(communication::MpiGuard::instance().rank());
            result.rank_count =
                static_cast<std::uint32_t>(communication::MpiGuard::instance().size());
            result.blocks.push_back(block_);
            return result;
        }

        void validate_header(const StateHeader &file) const override
        {
            if (file.version != kStateVersion)
                throw std::runtime_error(state_version_error(file.version));
            if (file.container != container_)
                throw std::runtime_error("MomentStateCodec: container mismatch");
            if (file.parity != 0 && file.parity != 1)
                throw std::runtime_error("MomentStateCodec: bad parity");

            if (container_ == StateContainer::Single)
            {
                if (file.representation != RepresentationKind::Moment)
                    throw std::runtime_error("MomentStateCodec: representation mismatch");
                if (file.dimension != static_cast<std::uint32_t>(D))
                    throw std::runtime_error("MomentStateCodec: dimension mismatch");
                if (file.blocks.size() != 1)
                    throw std::runtime_error("MomentStateCodec: block layout mismatch");
                if (block_.nx != 0 || block_.ny != 0 || block_.nz != 0)
                {
                    if (!detail::same_block_layout(file.blocks.front(), block_))
                        throw std::runtime_error("MomentStateCodec: block layout mismatch");
                }
                if (storage_ != nullptr &&
                    (file.grid.nx > 0 || file.grid.ny > 0 || file.grid.nz > 0))
                {
                    const std::uint64_t extents = static_cast<std::uint64_t>(file.grid.nx) *
                                                  static_cast<std::uint64_t>(file.grid.ny) *
                                                  static_cast<std::uint64_t>(file.grid.nz);
                    if (file.grid.nx == 0 || file.grid.ny == 0 || file.grid.nz == 0 ||
                        extents != static_cast<std::uint64_t>(storage_->num_nodes()))
                        throw std::runtime_error("MomentStateCodec: grid extent mismatch");
                }
                return;
            }

            bool found = false;
            for (const auto &block : file.blocks)
            {
                if (block.block_id == block_.block_id)
                {
                    if (!detail::same_block_layout(block, block_))
                        throw std::runtime_error("MomentStateCodec: block layout mismatch");
                    found = true;
                    break;
                }
            }
            if (!found)
                throw std::runtime_error("MomentStateCodec: block is not present in the file");
        }

        void write_payload(StateSink &sink) const override
        {
            if (storage_ == nullptr)
                throw std::runtime_error("MomentStateCodec: no storage bound");
            const auto &layer0 = storage_->state(0);
            const auto &layer1 = storage_->state(1);
            const std::uint64_t macro_padded = layer0.macro.padded_nodes();
            const std::uint64_t pi_padded = layer0.pi.padded_nodes();
            if (layer1.macro.padded_nodes() != macro_padded ||
                layer1.pi.padded_nodes() != pi_padded)
                throw std::runtime_error("MomentStateCodec: layers have different strides");

            const std::uint64_t macro_bytes =
                macro_padded * static_cast<std::uint64_t>(layout::n_macro) * sizeof(MacroT);
            const std::uint64_t pi_bytes =
                pi_padded * static_cast<std::uint64_t>(layout::n_pi) * sizeof(PiT);
            const double omega_value = static_cast<double>(omega_);

            write_value<double>(sink, omega_value);
            write_value<std::uint64_t>(sink, static_cast<std::uint64_t>(storage_->num_nodes()));
            write_value<std::uint32_t>(sink, static_cast<std::uint32_t>(D));
            write_value<std::uint32_t>(sink, static_cast<std::uint32_t>(layout::n_macro));
            write_value<std::uint32_t>(sink, static_cast<std::uint32_t>(layout::n_pi));
            write_value<std::int32_t>(sink, static_cast<std::int32_t>(storage_->current_index()));
            write_value<std::uint64_t>(sink, macro_padded);
            write_value<std::uint64_t>(sink, pi_padded);
            write_value<std::uint32_t>(sink, static_cast<std::uint32_t>(sizeof(MacroT)));
            write_value<std::uint32_t>(sink, static_cast<std::uint32_t>(sizeof(PiT)));
            const std::uint16_t probe = 1;
            const std::uint8_t little =
                *reinterpret_cast<const std::uint8_t *>(&probe) == 1 ? 1u : 0u;
            write_value<std::uint8_t>(sink, little);

            sink.write(layer0.macro.data(), static_cast<std::size_t>(macro_bytes));
            sink.write(layer0.pi.data(), static_cast<std::size_t>(pi_bytes));
            sink.write(layer1.macro.data(), static_cast<std::size_t>(macro_bytes));
            sink.write(layer1.pi.data(), static_cast<std::size_t>(pi_bytes));
        }

        void read_payload(StateSource &source, const StateHeader &file, bool apply) override
        {
            if (storage_ == nullptr)
                throw std::runtime_error("MomentStateCodec: no storage bound");
            const double omega_value = read_value<double>(source);
            const auto num_nodes = static_cast<core::Index>(read_value<std::uint64_t>(source));
            const auto dimension = read_value<std::uint32_t>(source);
            const auto n_macro = read_value<std::uint32_t>(source);
            const auto n_pi = read_value<std::uint32_t>(source);
            const int current = static_cast<int>(read_value<std::int32_t>(source));
            const auto macro_padded = static_cast<core::Index>(read_value<std::uint64_t>(source));
            const auto pi_padded = static_cast<core::Index>(read_value<std::uint64_t>(source));
            const auto macro_size = read_value<std::uint32_t>(source);
            const auto pi_size = read_value<std::uint32_t>(source);
            const auto little = read_value<std::uint8_t>(source);

            if (num_nodes != storage_->num_nodes())
                throw std::runtime_error("MomentStateCodec: node count mismatch");
            if (dimension != static_cast<std::uint32_t>(D) ||
                n_macro != static_cast<std::uint32_t>(layout::n_macro) ||
                n_pi != static_cast<std::uint32_t>(layout::n_pi))
                throw std::runtime_error("MomentStateCodec: layout mismatch");
            if (current != 0 && current != 1)
                throw std::runtime_error("MomentStateCodec: invalid layer index");
            const int expected_parity =
                container_ == StateContainer::Assembly ? parity_ : file.parity;
            if (current != expected_parity)
                throw std::runtime_error(
                    "MomentStateCodec: moment state layer disagrees with the snapshot parity");

            auto &layer0 = storage_->state(0);
            auto &layer1 = storage_->state(1);
            if (macro_padded != layer0.macro.padded_nodes() ||
                pi_padded != layer0.pi.padded_nodes() ||
                layer1.macro.padded_nodes() != macro_padded ||
                layer1.pi.padded_nodes() != pi_padded)
                throw std::runtime_error("MomentStateCodec: stride mismatch");
            if (macro_size != sizeof(MacroT) || pi_size != sizeof(PiT))
                throw std::runtime_error("MomentStateCodec: element size mismatch");
            const std::uint16_t probe = 1;
            const bool host_little = *reinterpret_cast<const std::uint8_t *>(&probe) == 1;
            if ((little != 0) != host_little)
                throw std::runtime_error("MomentStateCodec: byte order mismatch");

            const std::size_t macro_bytes =
                static_cast<std::size_t>(macro_padded) * layout::n_macro * sizeof(MacroT);
            const std::size_t pi_bytes =
                static_cast<std::size_t>(pi_padded) * layout::n_pi * sizeof(PiT);

            if (apply)
            {
                source.read(layer0.macro.data(), macro_bytes);
                source.read(layer0.pi.data(), pi_bytes);
                source.read(layer1.macro.data(), macro_bytes);
                source.read(layer1.pi.data(), pi_bytes);
                storage_->set_current_index(current);
                omega_ = static_cast<core::real_t>(omega_value);
            }
            else
            {
                source.skip(macro_bytes);
                source.skip(pi_bytes);
                source.skip(macro_bytes);
                source.skip(pi_bytes);
            }
        }

        void apply_header(const StateHeader &file) override
        {
            step_ = file.step;
            parity_ = file.parity;
            if (container_ == StateContainer::Single)
            {
                grid_ = file.grid;
                if (!file.blocks.empty())
                    block_ = file.blocks.front();
            }
        }

        std::optional<domain::AnyFieldView> field_snapshot() const override
        {
            if (view_ != nullptr)
                return domain::AnyFieldView(*view_);
            if (storage_ == nullptr)
                return std::nullopt;
            owned_view_.emplace(storage_->current(), storage_->macro_params(),
                                storage_->pi_params());
            return domain::AnyFieldView(*owned_view_);
        }

        void read(std::istream &in) override
        {
            const std::streampos start = in.tellg();
            if (start < std::streampos(0))
                throw std::runtime_error("MomentStateCodec: input stream is not seekable");
            auto read_once = [&](bool apply)
            {
                IstreamStateSource raw(in);
                const std::uint64_t magic = read_value<std::uint64_t>(raw);
                const std::uint32_t version = read_value<std::uint32_t>(raw);
                if (magic == kStateMagic)
                {
                    if (version != kStateVersion)
                        throw std::runtime_error(state_version_error(version));
                    read_current_format(raw, magic, version, apply);
                    return;
                }
                if (magic == kLegacyMomentMagic)
                {
                    read_version_one(raw, version, apply);
                    return;
                }
                throw std::runtime_error("MomentStateCodec: bad magic");
            };
            read_once(false);
            in.clear();
            in.seekg(start);
            if (!in)
                throw std::runtime_error("MomentStateCodec: cannot rewind input stream");
            read_once(true);
        }

        core::Index step() const
        {
            return step_;
        }
        int parity() const
        {
            return parity_;
        }
        core::real_t omega() const
        {
            return omega_;
        }
        const StateGridInfo &grid() const
        {
            return grid_;
        }

      private:
        static constexpr std::uint64_t kLegacyMomentMagic = 0x004D4F4D4C41434FULL;

        void read_version_one(StateSource &raw, std::uint32_t version, bool apply)
        {
            if (version != 1)
                throw std::runtime_error(state_version_error(version));
            if (storage_ == nullptr)
                throw std::runtime_error("MomentStateCodec: no storage bound");
            ChecksumSource source(raw, ChecksumAlgorithm::Fnv1a);
            source.feed(&kLegacyMomentMagic, sizeof(kLegacyMomentMagic));
            source.feed(&version, sizeof(version));

            const auto dimension = read_value<std::uint32_t>(source);
            const auto n_macro = read_value<std::uint32_t>(source);
            const auto n_pi = read_value<std::uint32_t>(source);
            const auto num_nodes = static_cast<core::Index>(read_value<std::uint64_t>(source));
            const auto macro_padded = static_cast<core::Index>(read_value<std::uint64_t>(source));
            const auto pi_padded = static_cast<core::Index>(read_value<std::uint64_t>(source));
            const auto macro_size = read_value<std::uint32_t>(source);
            const auto pi_size = read_value<std::uint32_t>(source);
            const auto little = read_value<std::uint8_t>(source);
            const int current = static_cast<int>(read_value<std::int32_t>(source));
            const auto step = static_cast<core::Index>(read_value<std::uint64_t>(source));
            const double omega_value = read_value<double>(source);
            const auto grid_nx = static_cast<core::Index>(read_value<std::int32_t>(source));
            const auto grid_ny = static_cast<core::Index>(read_value<std::int32_t>(source));
            const auto grid_nz = static_cast<core::Index>(read_value<std::int32_t>(source));

            if (dimension != static_cast<std::uint32_t>(D) ||
                n_macro != static_cast<std::uint32_t>(layout::n_macro) ||
                n_pi != static_cast<std::uint32_t>(layout::n_pi))
                throw std::runtime_error("MomentStateCodec: layout mismatch");
            if (num_nodes != storage_->num_nodes())
                throw std::runtime_error("MomentStateCodec: node count mismatch");
            auto &layer0 = storage_->state(0);
            auto &layer1 = storage_->state(1);
            if (macro_padded != layer0.macro.padded_nodes() ||
                pi_padded != layer0.pi.padded_nodes())
                throw std::runtime_error("MomentStateCodec: stride mismatch");
            if (macro_size != sizeof(MacroT) || pi_size != sizeof(PiT))
                throw std::runtime_error("MomentStateCodec: element size mismatch");
            const std::uint16_t probe = 1;
            const bool host_little = *reinterpret_cast<const std::uint8_t *>(&probe) == 1;
            if ((little != 0) != host_little)
                throw std::runtime_error("MomentStateCodec: byte order mismatch");
            if (current != 0 && current != 1)
                throw std::runtime_error("MomentStateCodec: invalid layer index");
            if (grid_nx > 0 || grid_ny > 0 || grid_nz > 0)
            {
                const std::uint64_t extents = static_cast<std::uint64_t>(grid_nx) *
                                              static_cast<std::uint64_t>(grid_ny) *
                                              static_cast<std::uint64_t>(grid_nz);
                if (grid_nx <= 0 || grid_ny <= 0 || grid_nz <= 0 ||
                    extents != static_cast<std::uint64_t>(num_nodes))
                    throw std::runtime_error("MomentStateCodec: grid extent mismatch");
            }

            const std::size_t macro_bytes =
                static_cast<std::size_t>(macro_padded) * layout::n_macro * sizeof(MacroT);
            const std::size_t pi_bytes =
                static_cast<std::size_t>(pi_padded) * layout::n_pi * sizeof(PiT);
            if (apply)
            {
                source.read(layer0.macro.data(), macro_bytes);
                source.read(layer0.pi.data(), pi_bytes);
                source.read(layer1.macro.data(), macro_bytes);
                source.read(layer1.pi.data(), pi_bytes);
            }
            else
            {
                source.skip(macro_bytes);
                source.skip(pi_bytes);
                source.skip(macro_bytes);
                source.skip(pi_bytes);
            }

            const std::uint64_t stored = read_value<std::uint64_t>(raw);
            if (stored != source.checksum())
                throw std::runtime_error("MomentStateCodec: checksum mismatch");
            if (!apply)
                return;

            storage_->set_current_index(current);
            step_ = step;
            parity_ = current;
            omega_ = static_cast<core::real_t>(omega_value);
            grid_.nx = grid_nx;
            grid_.ny = grid_ny;
            grid_.nz = grid_nz;
            block_.nx = grid_nx;
            block_.ny = grid_ny;
            block_.nz = grid_nz;
        }

        storage_t *storage_ = nullptr;
        view_t *view_ = nullptr;
        mutable std::optional<view_t> owned_view_;
        core::Index step_ = 0;
        int parity_ = 0;
        core::real_t omega_ = core::real_t(0);
        StateGridInfo grid_;
        StateBlockLayout block_;
        StateContainer container_ = StateContainer::Single;
    };

} // namespace opencal::io
