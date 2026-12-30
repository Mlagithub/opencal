#pragma once

#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/io/state_codec.hpp>
#include <OpenCAL/pipeline/time_step_manager.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace opencal::io
{

    /**
     * @brief Serializes the single-buffer PDF state of one block.
     *
     * Logical directions are written through the parity-aware slot mapping, so
     * the payload always names directions in lattice order even though the
     * in-memory slots exchange opposite pairs with parity.  Optional scalar,
     * temperature, force and flag fields are part of the same payload; block
     * metadata stays in the shared StateHeader.
     */
    template <typename Lattice> class PdfStateCodec final : public IStateCodec
    {
      public:
        using scalar_map_t =
            std::unordered_map<std::string, opencal::representation::pdf::ScalarView>;

        /// Placement of a standalone block.  Zero extents inherit the view size.
        struct BlockInfo
        {
            core::Index off_x = 0, off_y = 0, off_z = 0;
            core::Index nx = 0, ny = 0, nz = 0;
        };

        PdfStateCodec(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                      opencal::representation::pdf::MacroView &macro, domain::FlagField &flag_field,
                      pipeline::TimeStepManager &time_step,
                      opencal::representation::pdf::ScalarView *temperature = nullptr,
                      domain::ForceView *force_field = nullptr, BlockInfo block = {})
            : pdfs_(&pdfs), macro_(&macro), flag_field_(&flag_field), time_step_(&time_step),
              temperature_(temperature), force_field_(force_field),
              container_(StateContainer::Single), check_grid_against_view_(true)
        {
            grid_.nx = pdfs.nx();
            grid_.ny = pdfs.ny();
            grid_.nz = pdfs.nz();
            grid_.periodic_x = pdfs.per_x();
            grid_.periodic_y = pdfs.per_y();
            grid_.periodic_z = pdfs.per_z();

            block_.block_id = 0;
            block_.offset_x = block.off_x;
            block_.offset_y = block.off_y;
            block_.offset_z = block.off_z;
            block_.nx = block.nx != 0 ? block.nx : pdfs.nx();
            block_.ny = block.ny != 0 ? block.ny : pdfs.ny();
            block_.nz = block.nz != 0 ? block.nz : pdfs.nz();
            block_.periodic_x = pdfs.per_x();
            block_.periodic_y = pdfs.per_y();
            block_.periodic_z = pdfs.per_z();
            step_ = time_step.step();
            parity_ = time_step.parity();
        }

        /// Binds only the macroscopic view so field snapshot export can use the
        /// same field enumeration as checkpoint serialization.
        explicit PdfStateCodec(opencal::representation::pdf::MacroView &macro)
            : macro_(&macro), container_(StateContainer::Single), check_grid_against_view_(false)
        {
            grid_.nx = macro.nx();
            grid_.ny = macro.ny();
            grid_.nz = macro.nz();
            grid_.periodic_x = macro.per_x();
            grid_.periodic_y = macro.per_y();
            grid_.periodic_z = macro.per_z();
            block_.nx = macro.nx();
            block_.ny = macro.ny();
            block_.nz = macro.nz();
            block_.periodic_x = macro.per_x();
            block_.periodic_y = macro.per_y();
            block_.periodic_z = macro.per_z();
        }

        /// Binds one distribution inside an assembly snapshot.  Optional fields
        /// may be absent; flags are stored at block level by the container.
        PdfStateCodec(opencal::representation::pdf::PdfView<Lattice> &pdfs,
                      opencal::representation::pdf::MacroView *macro, domain::FlagField *flag_field,
                      core::Index step, int parity, const StateGridInfo &grid,
                      const StateBlockLayout &block,
                      opencal::representation::pdf::ScalarView *temperature,
                      domain::ForceView *force_field, scalar_map_t *scalars)
            : pdfs_(&pdfs), macro_(macro), flag_field_(flag_field), time_step_(nullptr),
              temperature_(temperature), force_field_(force_field), scalars_(scalars), step_(step),
              parity_(parity), grid_(grid), block_(block), container_(StateContainer::Assembly),
              check_grid_against_view_(false)
        {
        }

        const pipeline::TimeStepManager &time_step() const
        {
            return *time_step_;
        }

        void read(std::istream &in) override
        {
            const std::streampos start = in.tellg();
            if (start < std::streampos(0))
                throw std::runtime_error("PdfStateCodec: input stream is not seekable");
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
                if (magic == kLegacyPdfMagic)
                {
                    read_version_three(raw, version, apply);
                    return;
                }
                throw std::runtime_error("PdfStateCodec: bad magic");
            };
            read_once(false);
            in.clear();
            in.seekg(start);
            if (!in)
                throw std::runtime_error("PdfStateCodec: cannot rewind input stream");
            read_once(true);
        }

        StateHeader header() const override
        {
            StateHeader result;
            result.version = kStateVersion;
            result.real_size = static_cast<std::uint32_t>(sizeof(core::real_t));
            result.container = container_;
            result.representation = RepresentationKind::Pdf;
            result.lattice_tag = static_cast<std::uint32_t>(lattice_tag_of<Lattice>);
            result.dimension = static_cast<std::uint32_t>(Lattice::D);
            result.grid = grid_;
            result.step = time_step_ != nullptr ? time_step_->step() : step_;
            result.parity = time_step_ != nullptr ? time_step_->parity() : parity_;
            result.rank = static_cast<std::uint32_t>(communication_rank());
            result.rank_count = static_cast<std::uint32_t>(communication_size());
            result.blocks.push_back(block_);
            return result;
        }

        void validate_header(const StateHeader &file) const override
        {
            if (file.version != kStateVersion)
                throw std::runtime_error(state_version_error(file.version));
            if (file.container != container_)
                throw std::runtime_error("PdfStateCodec: container mismatch");
            if (file.parity != 0 && file.parity != 1)
                throw std::runtime_error("PdfStateCodec: bad parity");

            if (container_ == StateContainer::Single)
            {
                if (file.representation != RepresentationKind::Pdf)
                    throw std::runtime_error("PdfStateCodec: representation mismatch");
                if (file.lattice_tag != static_cast<std::uint32_t>(lattice_tag_of<Lattice>))
                    throw std::runtime_error("PdfStateCodec: lattice mismatch");
                if (file.dimension != static_cast<std::uint32_t>(Lattice::D))
                    throw std::runtime_error("PdfStateCodec: dimension mismatch");
                if (file.blocks.size() != 1 ||
                    !detail::same_block_layout(file.blocks.front(), block_))
                    throw std::runtime_error("PdfStateCodec: block layout mismatch");
                if (check_grid_against_view_ && !detail::same_grid(file.grid, grid_))
                    throw std::runtime_error("PdfStateCodec: grid mismatch");
                return;
            }

            bool found = false;
            for (const auto &block : file.blocks)
            {
                if (block.block_id == block_.block_id)
                {
                    if (!detail::same_block_layout(block, block_))
                        throw std::runtime_error("PdfStateCodec: block layout mismatch");
                    found = true;
                    break;
                }
            }
            if (!found)
                throw std::runtime_error("PdfStateCodec: block is not present in the file");
        }

        void write_payload(StateSink &sink) const override
        {
            if (pdfs_ == nullptr)
                throw std::runtime_error("PdfStateCodec: no distribution bound");
            constexpr int Q = Lattice::Q;
            const core::Index nodes = pdfs_->num_nodes();
            const int parity = time_step_ != nullptr ? time_step_->parity() : parity_;

            const bool has_macro = macro_ != nullptr;
            const bool has_flags = flag_field_ != nullptr;
            const bool has_temp = temperature_ != nullptr;
            const bool has_force = force_field_ != nullptr && force_field_->fx_data() != nullptr;
            const std::uint32_t scalar_count =
                scalars_ != nullptr ? static_cast<std::uint32_t>(scalars_->size()) : 0u;

            write_value<std::uint64_t>(sink, static_cast<std::uint64_t>(nodes));
            write_value<std::uint32_t>(sink, static_cast<std::uint32_t>(Q));
            write_value<std::uint8_t>(sink, has_macro ? 1u : 0u);
            write_value<std::uint8_t>(sink, has_flags ? 1u : 0u);
            write_value<std::uint8_t>(sink, has_temp ? 1u : 0u);
            write_value<std::uint8_t>(sink, has_force ? 1u : 0u);
            write_value<std::uint32_t>(sink, scalar_count);

            for (int q = 0; q < Q; ++q)
                for (core::Index i = 0; i < nodes; ++i)
                    write_value<core::real_t>(sink, pdfs_->read(i, q, parity));

            if (has_macro)
            {
                if (macro_->num_nodes() != nodes)
                    throw std::runtime_error("PdfStateCodec: macro node count mismatch");
                for (int component = 0; component < 4; ++component)
                    write_real_array(sink, macro_->component_data(component),
                                     static_cast<std::size_t>(nodes));
            }

            if (has_flags)
            {
                if (flag_field_->num_nodes() != nodes)
                    throw std::runtime_error("PdfStateCodec: flag node count mismatch");
                sink.write(flag_field_->data(), static_cast<std::size_t>(nodes));
            }

            if (has_temp)
            {
                if (temperature_->num_nodes() != nodes)
                    throw std::runtime_error("PdfStateCodec: temperature node count mismatch");
                write_real_array(sink, temperature_->data(), static_cast<std::size_t>(nodes));
            }

            if (has_force)
            {
                if (force_field_->num_nodes() != nodes)
                    throw std::runtime_error("PdfStateCodec: force node count mismatch");
                for (core::Index i = 0; i < nodes; ++i)
                {
                    const auto force = force_field_->force(i);
                    write_value<core::real_t>(sink, force[0]);
                    write_value<core::real_t>(sink, force[1]);
                    write_value<core::real_t>(sink, force[2]);
                }
            }

            if (scalars_ != nullptr)
            {
                std::vector<std::string> names;
                names.reserve(scalars_->size());
                for (const auto &entry : *scalars_)
                    names.push_back(entry.first);
                std::sort(names.begin(), names.end());
                for (const auto &name : names)
                {
                    const auto &view = scalars_->at(name);
                    if (view.num_nodes() != nodes)
                        throw std::runtime_error("PdfStateCodec: scalar node count mismatch");
                    write_value<std::uint32_t>(sink, static_cast<std::uint32_t>(name.size()));
                    sink.write(name.data(), name.size());
                    write_real_array(sink, view.data(), static_cast<std::size_t>(nodes));
                }
            }
        }

        void read_payload(StateSource &source, const StateHeader &file, bool apply) override
        {
            if (pdfs_ == nullptr)
                throw std::runtime_error("PdfStateCodec: no distribution bound");
            constexpr int Q = Lattice::Q;
            const core::Index nodes = pdfs_->num_nodes();

            const auto file_nodes = static_cast<core::Index>(read_value<std::uint64_t>(source));
            const auto file_directions = read_value<std::uint32_t>(source);
            if (file_nodes != nodes)
                throw std::runtime_error(
                    "node count mismatch (checkpoint=" + std::to_string(file_nodes) +
                    " field=" + std::to_string(nodes) + ")");
            if (file_directions != static_cast<std::uint32_t>(Q))
                throw std::runtime_error(
                    "direction count mismatch (checkpoint=" + std::to_string(file_directions) +
                    " lattice=" + std::to_string(Q) + ")");

            const bool has_macro = read_value<std::uint8_t>(source) != 0;
            const bool has_flags = read_value<std::uint8_t>(source) != 0;
            const bool has_temp = read_value<std::uint8_t>(source) != 0;
            const bool has_force = read_value<std::uint8_t>(source) != 0;
            const auto scalar_count = read_value<std::uint32_t>(source);

            const int target_parity =
                container_ == StateContainer::Assembly ? parity_ : file.parity;
            if (apply)
            {
                for (int q = 0; q < Q; ++q)
                    for (core::Index i = 0; i < nodes; ++i)
                        pdfs_->write(i, q, target_parity) = read_value<core::real_t>(source);
            }
            else
            {
                source.skip(static_cast<std::size_t>(Q) * static_cast<std::size_t>(nodes) *
                            sizeof(core::real_t));
            }

            if (has_macro)
            {
                if (macro_ == nullptr)
                    throw std::runtime_error("PdfStateCodec: case has no macro field");
                if (macro_->num_nodes() != nodes)
                    throw std::runtime_error("PdfStateCodec: macro node count mismatch");
                for (int component = 0; component < 4; ++component)
                {
                    if (apply)
                        read_real_array(source, macro_->component_data(component),
                                        static_cast<std::size_t>(nodes));
                    else
                        source.skip(static_cast<std::size_t>(nodes) * sizeof(core::real_t));
                }
            }

            if (has_flags)
            {
                if (flag_field_ == nullptr)
                    throw std::runtime_error("PdfStateCodec: case has no flag field");
                if (flag_field_->num_nodes() != nodes)
                    throw std::runtime_error("PdfStateCodec: flag node count mismatch");
                if (apply)
                    source.read(flag_field_->data(), static_cast<std::size_t>(nodes));
                else
                    source.skip(static_cast<std::size_t>(nodes));
            }

            if (has_temp)
            {
                if (temperature_ != nullptr && temperature_->num_nodes() != nodes)
                    throw std::runtime_error("PdfStateCodec: temperature node count mismatch");
                if (apply && temperature_ != nullptr)
                    read_real_array(source, temperature_->data(), static_cast<std::size_t>(nodes));
                else
                    source.skip(static_cast<std::size_t>(nodes) * sizeof(core::real_t));
            }

            if (has_force)
            {
                if (force_field_ == nullptr || force_field_->fx_data() == nullptr)
                    throw std::runtime_error("PdfStateCodec: case has no force field");
                if (force_field_->num_nodes() != nodes)
                    throw std::runtime_error("PdfStateCodec: force node count mismatch");
                if (apply)
                {
                    for (core::Index i = 0; i < nodes; ++i)
                    {
                        const core::real_t first = read_value<core::real_t>(source);
                        const core::real_t second = read_value<core::real_t>(source);
                        const core::real_t third = read_value<core::real_t>(source);
                        force_field_->set_force(i, {first, second, third});
                    }
                }
                else
                {
                    source.skip(static_cast<std::size_t>(nodes) * 3 * sizeof(core::real_t));
                }
            }

            const std::uint32_t target_scalars =
                scalars_ != nullptr ? static_cast<std::uint32_t>(scalars_->size()) : 0u;
            if (scalar_count != target_scalars)
                throw std::runtime_error("PdfStateCodec: scalar field count mismatch");
            for (std::uint32_t index = 0; index < scalar_count; ++index)
            {
                const std::string name = read_state_name(source);
                auto it = scalars_->find(name);
                if (it == scalars_->end())
                    throw std::runtime_error("PdfStateCodec: unknown scalar field '" + name + "'");
                if (it->second.num_nodes() != nodes)
                    throw std::runtime_error("PdfStateCodec: scalar node count mismatch");
                if (apply)
                    read_real_array(source, it->second.data(), static_cast<std::size_t>(nodes));
                else
                    source.skip(static_cast<std::size_t>(nodes) * sizeof(core::real_t));
            }
        }

        void apply_header(const StateHeader &file) override
        {
            if (time_step_ != nullptr)
                time_step_->set_step(file.step, file.parity);
            else
            {
                step_ = file.step;
                parity_ = file.parity;
            }
            if (container_ == StateContainer::Single && !file.blocks.empty())
            {
                block_ = file.blocks.front();
                grid_ = file.grid;
            }
        }

        std::optional<domain::AnyFieldView> field_snapshot() const override
        {
            if (macro_ == nullptr)
                return std::nullopt;
            return domain::AnyFieldView(*macro_);
        }

      private:
        static constexpr std::uint64_t kLegacyPdfMagic = 0x004C41434E45504FULL;
        static constexpr std::uint64_t kLegacySentinel = 0xDEADBEEFCAFEBABEULL;

        void read_version_three(StateSource &source, std::uint32_t version, bool apply)
        {
            if (version != 3)
                throw std::runtime_error(state_version_error(version));
            if (pdfs_ == nullptr)
                throw std::runtime_error("PdfStateCodec: no distribution bound");
            constexpr int Q = Lattice::Q;
            const core::Index nodes = pdfs_->num_nodes();
            const auto file_nodes = static_cast<core::Index>(read_value<std::uint64_t>(source));
            const auto file_directions = read_value<std::uint32_t>(source);
            if (file_nodes != nodes)
                throw std::runtime_error(
                    "node count mismatch (checkpoint=" + std::to_string(file_nodes) +
                    " field=" + std::to_string(nodes) + ")");
            if (file_directions != static_cast<std::uint32_t>(Q))
                throw std::runtime_error(
                    "direction count mismatch (checkpoint=" + std::to_string(file_directions) +
                    " lattice=" + std::to_string(Q) + ")");
            const auto step = static_cast<core::Index>(read_value<std::uint64_t>(source));
            const int parity = static_cast<int>(read_value<std::int32_t>(source));
            if (parity != 0 && parity != 1)
                throw std::runtime_error("PdfStateCodec: bad parity");
            const bool has_temp = read_value<std::uint8_t>(source) != 0;
            const bool has_force = read_value<std::uint8_t>(source) != 0;
            source.skip(6);

            StateBlockLayout local_block = block_;
            local_block.offset_x = static_cast<core::Index>(read_value<std::uint64_t>(source));
            local_block.offset_y = static_cast<core::Index>(read_value<std::uint64_t>(source));
            local_block.offset_z = static_cast<core::Index>(read_value<std::uint64_t>(source));
            local_block.nx = static_cast<core::Index>(read_value<std::uint64_t>(source));
            local_block.ny = static_cast<core::Index>(read_value<std::uint64_t>(source));
            local_block.nz = static_cast<core::Index>(read_value<std::uint64_t>(source));
            const auto file_rank = read_value<std::uint32_t>(source);
            const auto file_size = read_value<std::uint32_t>(source);
            (void)file_rank;
            const auto &mpi = communication::MpiGuard::instance();
            if (apply && mpi.enabled() && file_size != static_cast<std::uint32_t>(mpi.size()))
                OPENCAL_WARN("PdfStateCodec: MPI size mismatch (checkpoint=", file_size,
                             " current=", mpi.size(), ") — restart may use wrong decomposition");

            if (apply)
            {
                for (int q = 0; q < Q; ++q)
                    for (core::Index i = 0; i < nodes; ++i)
                        pdfs_->write(i, q, parity) = read_value<core::real_t>(source);
            }
            else
            {
                source.skip(static_cast<std::size_t>(Q) * static_cast<std::size_t>(nodes) *
                            sizeof(core::real_t));
            }

            if (macro_ != nullptr)
            {
                if (macro_->num_nodes() != nodes)
                    throw std::runtime_error("PdfStateCodec: macro node count mismatch");
                for (int component = 0; component < 4; ++component)
                {
                    if (apply)
                        read_real_array(source, macro_->component_data(component),
                                        static_cast<std::size_t>(nodes));
                    else
                        source.skip(static_cast<std::size_t>(nodes) * sizeof(core::real_t));
                }
            }
            else
            {
                source.skip(static_cast<std::size_t>(nodes) * 4 * sizeof(core::real_t));
            }

            if (flag_field_ != nullptr)
            {
                if (flag_field_->num_nodes() != nodes)
                    throw std::runtime_error("PdfStateCodec: flag node count mismatch");
                if (apply)
                    source.read(flag_field_->data(), static_cast<std::size_t>(nodes));
                else
                    source.skip(static_cast<std::size_t>(nodes));
            }
            else
            {
                source.skip(static_cast<std::size_t>(nodes));
            }

            if (has_temp)
            {
                if (temperature_ != nullptr)
                {
                    if (temperature_->num_nodes() != nodes)
                        throw std::runtime_error("PdfStateCodec: temperature node count mismatch");
                    if (apply)
                        read_real_array(source, temperature_->data(),
                                        static_cast<std::size_t>(nodes));
                    else
                        source.skip(static_cast<std::size_t>(nodes) * sizeof(core::real_t));
                }
                else
                {
                    source.skip(static_cast<std::size_t>(nodes) * sizeof(core::real_t));
                }
            }
            if (has_force)
            {
                if (force_field_ == nullptr || force_field_->fx_data() == nullptr)
                {
                    source.skip(static_cast<std::size_t>(nodes) * 3 * sizeof(core::real_t));
                }
                else
                {
                    if (force_field_->num_nodes() != nodes)
                        throw std::runtime_error("PdfStateCodec: force node count mismatch");
                    if (apply)
                    {
                        for (core::Index i = 0; i < nodes; ++i)
                        {
                            const core::real_t first = read_value<core::real_t>(source);
                            const core::real_t second = read_value<core::real_t>(source);
                            const core::real_t third = read_value<core::real_t>(source);
                            force_field_->set_force(i, {first, second, third});
                        }
                    }
                    else
                    {
                        source.skip(static_cast<std::size_t>(nodes) * 3 * sizeof(core::real_t));
                    }
                }
            }
            const std::uint64_t sentinel = read_value<std::uint64_t>(source);
            if (sentinel != kLegacySentinel)
                throw std::runtime_error("PdfStateCodec: bad trailer sentinel");
            if (!apply)
                return;
            block_ = local_block;
            if (time_step_ != nullptr)
                time_step_->set_step(step, parity);
            else
            {
                step_ = step;
                parity_ = parity;
            }
        }

        static int communication_rank()
        {
            return communication::MpiGuard::instance().rank();
        }

        static int communication_size()
        {
            return communication::MpiGuard::instance().size();
        }

        opencal::representation::pdf::PdfView<Lattice> *pdfs_ = nullptr;
        opencal::representation::pdf::MacroView *macro_ = nullptr;
        domain::FlagField *flag_field_ = nullptr;
        pipeline::TimeStepManager *time_step_ = nullptr;
        opencal::representation::pdf::ScalarView *temperature_ = nullptr;
        domain::ForceView *force_field_ = nullptr;
        scalar_map_t *scalars_ = nullptr;
        core::Index step_ = 0;
        int parity_ = 0;
        StateGridInfo grid_;
        StateBlockLayout block_;
        StateContainer container_ = StateContainer::Single;
        bool check_grid_against_view_ = false;
    };

} // namespace opencal::io
