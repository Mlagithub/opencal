// ============================================================================
//  pdf_level_transfer.cpp — static two-level PDF interface synchronizer
// ============================================================================

#include <OpenCAL/pipeline/pdf/pdf_level_transfer.hpp>

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/communication/level_meta_codec.hpp>
#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/dynamics/equilibrium.hpp>
#include <OpenCAL/observers/observation_services.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#ifdef OPENCAL_ENABLE_CUDA
#include <OpenCAL/backend/gpu_assembly.hpp>

#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace opencal::pipeline
{
    namespace
    {
        int floor_half(int value)
        {
            return value >= 0 ? value / 2 : -((-value + 1) / 2);
        }

        int wrap_coordinate(int coordinate, int extent, bool periodic)
        {
            if (extent <= 0)
                return coordinate;
            if (periodic)
            {
                const int wrapped = coordinate % extent;
                return wrapped < 0 ? wrapped + extent : wrapped;
            }
            return coordinate;
        }

        core::real_t axis_offset_weight(int side, int offset)
        {
            if (offset == 0)
                return core::real_t(1);
            const core::real_t magnitude = core::real_t(1) / core::real_t(8);
            if (side == 0)
                return offset < 0 ? magnitude : -magnitude;
            return offset < 0 ? -magnitude : magnitude;
        }

        const SimulationAssembly::Distribution *fluid_distribution(
            const SimulationAssembly &assembly, std::size_t block_index)
        {
            if (block_index >= assembly.blocks.size())
                return nullptr;
            const auto &block = assembly.blocks[block_index];
            for (const auto &dist : block.distributions)
            {
                if (dist.has_macro_fields && dist.macro_view)
                    return &dist;
            }
            return nullptr;
        }

        SimulationAssembly::Distribution *fluid_distribution(SimulationAssembly &assembly,
                                                             std::size_t block_index)
        {
            return const_cast<SimulationAssembly::Distribution *>(
                fluid_distribution(static_cast<const SimulationAssembly &>(assembly), block_index));
        }

        /// Pull device-resident state into the host mirror before the
        /// synchronizer reads it.  No-op for CPU runs.
        void pull_assembly_host(SimulationAssembly &assembly)
        {
#ifdef OPENCAL_ENABLE_CUDA
            if (!assembly.device_assemblies.empty() && assembly.scheme)
                assembly.scheme->sync_host_state();
#else
            (void)assembly;
#endif
        }

        /// Upload host-written interface state back to the device mirror so the
        /// next GPU step sees the synchronised interface.  No-op for CPU runs.
        void push_assembly_device(SimulationAssembly &assembly)
        {
#ifdef OPENCAL_ENABLE_CUDA
            if (assembly.device_assemblies.empty())
                return;
            auto &dev = assembly.device_assemblies.front();
            std::size_t flat = 0;
            for (auto &block : assembly.blocks)
            {
                for (auto &dist : block.distributions)
                {
                    if (flat >= dev.distributions.size())
                        return;
                    auto &device_dist = dev.distributions[flat];
                    if (dist.state)
                        device_dist.pdf_storage.copy_from_host(*dist.pdf_storage());
                    if (dist.macro_storage &&
                        device_dist.macro_storage.num_nodes() == dist.macro_storage->padded_nodes())
                        device_dist.macro_storage.copy_from_host(*dist.macro_storage);
                    ++flat;
                }
            }
#else
            (void)assembly;
#endif
        }

        /// Exchange the prepared message buffers.  When the transport accepts
        /// device buffers the payloads travel device-to-device (staged through
        /// device buffers for the duration of the call); otherwise the host
        /// staging path posts the same buffers through MPI.
        template <typename SendVec, typename RecvVec>
        void exchange_messages(communication::IHaloTransport &transport, SendVec &sends,
                               RecvVec &recvs)
        {
            if (sends.empty() && recvs.empty())
                return;
#ifdef OPENCAL_ENABLE_CUDA
            if (transport.supports_device_buffers())
            {
                std::vector<void *> device_send(sends.size(), nullptr);
                std::vector<void *> device_recv(recvs.size(), nullptr);
                auto release = [&]()
                {
                    for (void *p : device_send)
                        if (p)
                            cudaFree(p);
                    for (void *p : device_recv)
                        if (p)
                            cudaFree(p);
                };
                bool ok = true;
                for (std::size_t i = 0; i < recvs.size() && ok; ++i)
                {
                    const std::size_t bytes = recvs[i].buffer.size() * sizeof(core::real_t);
                    if (bytes == 0)
                        continue;
                    ok = cudaMalloc(&device_recv[i], bytes) == cudaSuccess;
                }
                for (std::size_t i = 0; i < sends.size() && ok; ++i)
                {
                    const std::size_t bytes = sends[i].buffer.size() * sizeof(core::real_t);
                    if (bytes == 0)
                        continue;
                    ok = cudaMalloc(&device_send[i], bytes) == cudaSuccess &&
                         cudaMemcpy(device_send[i], sends[i].buffer.data(), bytes,
                                    cudaMemcpyHostToDevice) == cudaSuccess;
                }
                if (ok)
                {
                    for (std::size_t i = 0; i < recvs.size(); ++i)
                        if (device_recv[i] != nullptr)
                            transport.irecv_device(recvs[i].src_rank, device_recv[i],
                                                   recvs[i].buffer.size() * sizeof(core::real_t),
                                                   recvs[i].tag);
                    for (std::size_t i = 0; i < sends.size(); ++i)
                        if (device_send[i] != nullptr)
                            transport.isend_device(sends[i].dest_rank, device_send[i],
                                                   sends[i].buffer.size() * sizeof(core::real_t),
                                                   sends[i].tag);
                    transport.wait_all();
                    for (std::size_t i = 0; i < recvs.size() && ok; ++i)
                        if (device_recv[i] != nullptr)
                            ok = cudaMemcpy(recvs[i].buffer.data(), device_recv[i],
                                            recvs[i].buffer.size() * sizeof(core::real_t),
                                            cudaMemcpyDeviceToHost) == cudaSuccess;
                    release();
                    if (ok)
                        return;
                }
                else
                {
                    release();
                }
            }
#endif
            for (auto &message : recvs)
                transport.irecv(message.src_rank, message.buffer.data(),
                                message.buffer.size() * sizeof(core::real_t), message.tag);
            for (auto &message : sends)
                transport.isend(message.dest_rank, message.buffer.data(),
                                message.buffer.size() * sizeof(core::real_t), message.tag);
            transport.wait_all();
        }
    } // namespace

    PdfLevelSynchronizer::PdfLevelSynchronizer(SimulationAssembly &coarse, SimulationAssembly &fine,
                                               int coarse_level)
        : coarse_(&coarse), fine_(&fine), coarse_level_(coarse_level)
    {
        const GridSpec &fine_grid = fine.global_domain;
        dim_ = fine_grid.Nz > 1 ? 3 : 2;
        periodic_[0] = coarse.global_domain.per_x;
        periodic_[1] = coarse.global_domain.per_y;
        periodic_[2] = coarse.global_domain.Nz > 1 ? coarse.global_domain.per_z : false;
        coarse_dims_[0] = static_cast<int>(coarse.global_domain.Nx);
        coarse_dims_[1] = static_cast<int>(coarse.global_domain.Ny);
        coarse_dims_[2] = static_cast<int>(coarse.global_domain.Nz);
        fine_dims_[0] = static_cast<int>(fine_grid.Nx);
        fine_dims_[1] = static_cast<int>(fine_grid.Ny);
        fine_dims_[2] = static_cast<int>(fine_grid.Nz);
        if (const auto *dist = fluid_distribution(coarse, 0))
            q_ = dist->q();
        else if (const auto *fdist = fluid_distribution(fine, 0))
            q_ = fdist->q();
        tau_coarse_ = tau_of(coarse);
        tau_fine_ = tau_of(fine);
        build_layout();
    }

    int PdfLevelSynchronizer::current_rank() const
    {
        auto &mpi = communication::MpiGuard::instance();
        return mpi.enabled() ? mpi.rank() : 0;
    }

    std::vector<char> PdfLevelSynchronizer::serialize_local_meta() const
    {
        const int rank = current_rank();
        std::vector<communication::LevelBlockMeta> local;
        auto all_level_zero = [](const SimulationAssembly &assembly)
        {
            for (const auto &blk : assembly.blocks)
            {
                if (blk.domain().level() != 0)
                    return false;
            }
            return true;
        };
        const bool infer_two_levels = all_level_zero(*coarse_) && all_level_zero(*fine_);
        auto collect = [&](const SimulationAssembly &assembly, int fallback_level)
        {
            for (std::size_t index = 0; index < assembly.blocks.size(); ++index)
            {
                const auto &blk = assembly.blocks[index];
                communication::LevelBlockMeta block;
                block.level = infer_two_levels ? fallback_level : blk.domain().level();
                block.owner_rank = rank;
                block.local_index = index;
                block.domain = blk.domain();
                block.block_id = block.domain.block_id();
                block.solid = blk.solid;
                local.push_back(std::move(block));
            }
        };
        collect(*coarse_, coarse_level_);
        collect(*fine_, coarse_level_ + 1);
        return communication::serialize_level_meta_frame(std::move(local));
    }

    std::vector<PdfLevelSynchronizer::GlobalBlock> PdfLevelSynchronizer::parse_frames(
        const std::vector<char> &gathered) const
    {
        std::vector<communication::LevelBlockMeta> raw =
            communication::parse_level_meta_frames(gathered, "PdfLevelSynchronizer");
        std::vector<GlobalBlock> result;
        result.reserve(raw.size());
        for (communication::LevelBlockMeta &entry : raw)
        {
            GlobalBlock block;
            block.level = entry.level;
            block.owner_rank = entry.owner_rank;
            block.block_id = entry.block_id;
            block.local_index = entry.local_index;
            block.domain = entry.domain;
            block.solid = std::move(entry.solid);
            result.push_back(std::move(block));
        }
        return result;
    }

    void PdfLevelSynchronizer::build_layout()
    {
        const std::vector<char> local = serialize_local_meta();
        const std::vector<char> gathered = communication::global_allgather_framed_bytes(local);
        const std::vector<GlobalBlock> parsed = parse_frames(gathered);
        for (const GlobalBlock &block : parsed)
        {
            if (block.level == coarse_level_)
                coarse_blocks_.push_back(block);
            else if (block.level == coarse_level_ + 1)
                fine_blocks_.push_back(block);
            else
                throw std::runtime_error("PdfLevelSynchronizer: unsupported refinement level");
        }

        const int rank = current_rank();
        using CellMap = std::unordered_map<CoordKey, CellRef, CoordHash>;
        CellMap coarse_inner;
        CellMap fine_inner;
        CellMap fine_memory;

        auto add_cell = [&](CellMap &map, int x, int y, int z, const CellRef &ref, bool overwrite)
        {
            const CoordKey key{x, y, z};
            if (!overwrite && map.find(key) != map.end())
                return;
            map[key] = ref;
        };

        auto scan_blocks = [&](const std::vector<GlobalBlock> &blocks, int level)
        {
            for (std::size_t block_pos = 0; block_pos < blocks.size(); ++block_pos)
            {
                const GlobalBlock &block = blocks[block_pos];
                const domain::BlockDomain &domain = block.domain;
                const int origin_x = static_cast<int>(domain.off_x()) - domain.halo_x();
                const int origin_y = static_cast<int>(domain.off_y()) - domain.halo_y();
                const int origin_z = static_cast<int>(domain.off_z()) - domain.halo_z();
                const int nx = static_cast<int>(domain.nx());
                const int ny = static_cast<int>(domain.ny());
                const core::Index total = domain.total_nodes();
                for (core::Index node = 0; node < total; ++node)
                {
                    const int lx = static_cast<int>(node % static_cast<core::Index>(nx));
                    const int ly = static_cast<int>((node / static_cast<core::Index>(nx)) %
                                                    static_cast<core::Index>(ny));
                    const int lz = static_cast<int>(
                        node / (static_cast<core::Index>(nx) * static_cast<core::Index>(ny)));
                    const int global_x = origin_x + lx;
                    const int global_y = origin_y + ly;
                    const int global_z = origin_z + lz;
                    const bool inner = lx >= static_cast<int>(domain.inner_x_begin()) &&
                                       lx < static_cast<int>(domain.inner_x_end()) &&
                                       ly >= static_cast<int>(domain.inner_y_begin()) &&
                                       ly < static_cast<int>(domain.inner_y_end()) &&
                                       lz >= static_cast<int>(domain.inner_z_begin()) &&
                                       lz < static_cast<int>(domain.inner_z_end());
                    const CellRef ref{block.owner_rank, block.local_index, node};
                    if (level == coarse_level_)
                    {
                        if (inner)
                            add_cell(coarse_inner, global_x, global_y, global_z, ref, true);
                    }
                    else if (inner)
                    {
                        add_cell(fine_inner, global_x, global_y, global_z, ref, true);
                        add_cell(fine_memory, global_x, global_y, global_z, ref, true);
                    }
                    else
                    {
                        add_cell(fine_memory, global_x, global_y, global_z, ref, false);
                    }
                }
            }
        };
        scan_blocks(coarse_blocks_, coarse_level_);
        scan_blocks(fine_blocks_, coarse_level_ + 1);

        auto wrap_key = [&](std::array<int, 3> c, const int dims[3]) -> CoordKey
        {
            for (int axis = 0; axis < 3; ++axis)
                c[static_cast<std::size_t>(axis)] =
                    wrap_coordinate(c[static_cast<std::size_t>(axis)], dims[axis], periodic_[axis]);
            return CoordKey{c[0], c[1], c[2]};
        };
        auto solid_at = [&](const CellRef &ref, int level) -> bool
        {
            const auto &blocks = level == coarse_level_ ? coarse_blocks_ : fine_blocks_;
            for (const auto &block : blocks)
            {
                if (block.owner_rank == ref.owner_rank && block.local_index == ref.local_index)
                {
                    const std::size_t node = static_cast<std::size_t>(ref.node);
                    return node < block.solid.size() && block.solid[node] != 0;
                }
            }
            return false;
        };

        CellMap covered;
        const int child_count = 1 << dim_;
        for (const auto &[coord, ref] : coarse_inner)
        {
            (void)ref;
            bool all_present = true;
            for (int code = 0; code < child_count; ++code)
            {
                int remaining = code;
                std::array<int, 3> child{coord.x, coord.y, coord.z};
                for (int axis = 0; axis < dim_; ++axis)
                {
                    const int side = remaining % 2;
                    remaining /= 2;
                    child[static_cast<std::size_t>(axis)] =
                        2 * child[static_cast<std::size_t>(axis)] + side;
                }
                if (fine_inner.find(wrap_key(child, fine_dims_)) == fine_inner.end())
                {
                    all_present = false;
                    break;
                }
            }
            if (all_present)
                covered[coord] = CellRef{};
        }

        std::vector<CoordKey> interface_cells;
        const int stencil_count = dim_ == 3 ? 27 : 9;
        for (const auto &[coord, unused] : covered)
        {
            (void)unused;
            bool on_interface = false;
            for (int code = 0; code < stencil_count && !on_interface; ++code)
            {
                int remaining = code;
                std::array<int, 3> offset{0, 0, 0};
                bool all_zero = true;
                for (int axis = 0; axis < dim_; ++axis)
                {
                    const int step = remaining % 3 - 1;
                    remaining /= 3;
                    offset[static_cast<std::size_t>(axis)] = step;
                    if (step != 0)
                        all_zero = false;
                }
                if (all_zero)
                    continue;
                std::array<int, 3> neighbor{coord.x + offset[0], coord.y + offset[1],
                                            coord.z + offset[2]};
                bool valid = true;
                for (int axis = 0; axis < 3; ++axis)
                {
                    if (periodic_[axis])
                    {
                        neighbor[static_cast<std::size_t>(axis)] = wrap_coordinate(
                            neighbor[static_cast<std::size_t>(axis)], coarse_dims_[axis], true);
                    }
                    else if (neighbor[static_cast<std::size_t>(axis)] < 0 ||
                             neighbor[static_cast<std::size_t>(axis)] >= coarse_dims_[axis])
                    {
                        valid = false;
                        break;
                    }
                }
                if (!valid)
                    continue;
                const CoordKey key{neighbor[0], neighbor[1], neighbor[2]};
                if (covered.find(key) == covered.end() &&
                    coarse_inner.find(key) != coarse_inner.end())
                    on_interface = true;
            }
            if (on_interface)
                interface_cells.push_back(coord);
        }
        std::sort(
            interface_cells.begin(), interface_cells.end(),
            [](const CoordKey &left, const CoordKey &right)
            { return std::tie(left.x, left.y, left.z) < std::tie(right.x, right.y, right.z); });

        for (const CoordKey &coord : interface_cells)
        {
            RestrictTarget target;
            target.coarse_coord = coord;
            target.coarse_ref = coarse_inner.at(coord);
            if (solid_at(target.coarse_ref, 0))
                continue;
            for (int code = 0; code < child_count; ++code)
            {
                int remaining = code;
                std::array<int, 3> child{coord.x, coord.y, coord.z};
                for (int axis = 0; axis < dim_; ++axis)
                {
                    const int side = remaining % 2;
                    remaining /= 2;
                    child[static_cast<std::size_t>(axis)] =
                        2 * child[static_cast<std::size_t>(axis)] + side;
                }
                auto it = fine_inner.find(wrap_key(child, fine_dims_));
                if (it == fine_inner.end() || solid_at(it->second, 1))
                    continue;
                target.children.push_back(it->second);
            }
            if (!target.children.empty())
                restrict_targets_.push_back(std::move(target));
        }

        std::map<std::tuple<int, std::size_t, core::Index>, std::size_t> target_slot;
        std::vector<CellRef> raw_target_refs;
        auto add_ref = [&](const CellRef &ref)
        {
            if (solid_at(ref, 1))
                return;
            const auto key = std::make_tuple(ref.owner_rank, ref.local_index, ref.node);
            if (target_slot.find(key) != target_slot.end())
                return;
            target_slot.emplace(key, raw_target_refs.size());
            raw_target_refs.push_back(ref);
        };
        for (const CoordKey &coord : interface_cells)
        {
            for (int code = 0; code < child_count; ++code)
            {
                int remaining = code;
                std::array<int, 3> child{coord.x, coord.y, coord.z};
                for (int axis = 0; axis < dim_; ++axis)
                {
                    const int side = remaining % 2;
                    remaining /= 2;
                    child[static_cast<std::size_t>(axis)] =
                        2 * child[static_cast<std::size_t>(axis)] + side;
                }
                auto it = fine_inner.find(wrap_key(child, fine_dims_));
                if (it != fine_inner.end())
                    add_ref(it->second);
            }
        }
        for (const GlobalBlock &block : fine_blocks_)
        {
            const domain::BlockDomain &domain = block.domain;
            const int origin_x = static_cast<int>(domain.off_x()) - domain.halo_x();
            const int origin_y = static_cast<int>(domain.off_y()) - domain.halo_y();
            const int origin_z = static_cast<int>(domain.off_z()) - domain.halo_z();
            const int nx = static_cast<int>(domain.nx());
            const int ny = static_cast<int>(domain.ny());
            for (core::Index node = 0; node < domain.total_nodes(); ++node)
            {
                const int lx = static_cast<int>(node % static_cast<core::Index>(nx));
                const int ly = static_cast<int>((node / static_cast<core::Index>(nx)) %
                                                static_cast<core::Index>(ny));
                const int lz = static_cast<int>(
                    node / (static_cast<core::Index>(nx) * static_cast<core::Index>(ny)));
                const bool inner = lx >= static_cast<int>(domain.inner_x_begin()) &&
                                   lx < static_cast<int>(domain.inner_x_end()) &&
                                   ly >= static_cast<int>(domain.inner_y_begin()) &&
                                   ly < static_cast<int>(domain.inner_y_end()) &&
                                   lz >= static_cast<int>(domain.inner_z_begin()) &&
                                   lz < static_cast<int>(domain.inner_z_end());
                if (inner)
                    continue;
                std::array<int, 3> fine_global{origin_x + lx, origin_y + ly, origin_z + lz};
                const CoordKey wrapped = wrap_key(fine_global, fine_dims_);
                std::array<int, 3> parent{wrapped.x, wrapped.y, wrapped.z};
                for (int axis = 0; axis < dim_; ++axis)
                    parent[static_cast<std::size_t>(axis)] =
                        floor_half(parent[static_cast<std::size_t>(axis)]);
                const CoordKey parent_key{parent[0], parent[1], parent[2]};
                if (covered.find(parent_key) != covered.end())
                    continue;
                if (coarse_inner.find(parent_key) == coarse_inner.end())
                    continue;
                add_ref(CellRef{block.owner_rank, block.local_index, node});
            }
        }

        std::unordered_map<CoordKey, std::size_t, CoordHash> source_index;
        auto ensure_source = [&](const CellRef &ref, const CoordKey &coord) -> std::size_t
        {
            auto it = source_index.find(coord);
            if (it != source_index.end())
                return it->second;
            const std::size_t index = coarse_sources_.size();
            source_index.emplace(coord, index);
            coarse_sources_.push_back(ref);
            return index;
        };

        for (const CellRef &fine_ref : raw_target_refs)
        {
            // Recover the fine global coordinate from its block metadata.
            const GlobalBlock *block = nullptr;
            for (const GlobalBlock &candidate : fine_blocks_)
                if (candidate.owner_rank == fine_ref.owner_rank &&
                    candidate.local_index == fine_ref.local_index)
                {
                    block = &candidate;
                    break;
                }
            if (block == nullptr)
                continue;
            const domain::BlockDomain &domain = block->domain;
            const int nx = static_cast<int>(domain.nx());
            const int ny = static_cast<int>(domain.ny());
            const int lx = static_cast<int>(fine_ref.node % static_cast<core::Index>(nx));
            const int ly = static_cast<int>((fine_ref.node / static_cast<core::Index>(nx)) %
                                            static_cast<core::Index>(ny));
            const int lz = static_cast<int>(
                fine_ref.node / (static_cast<core::Index>(nx) * static_cast<core::Index>(ny)));
            std::array<int, 3> fine_global{static_cast<int>(domain.off_x()) - domain.halo_x() + lx,
                                           static_cast<int>(domain.off_y()) - domain.halo_y() + ly,
                                           static_cast<int>(domain.off_z()) - domain.halo_z() + lz};
            const CoordKey wrapped = wrap_key(fine_global, fine_dims_);
            std::array<int, 3> parent{wrapped.x, wrapped.y, wrapped.z};
            for (int axis = 0; axis < dim_; ++axis)
                parent[static_cast<std::size_t>(axis)] =
                    floor_half(parent[static_cast<std::size_t>(axis)]);
            const std::array<int, 3> wrapped_coords{wrapped.x, wrapped.y, wrapped.z};
            std::array<int, 3> side{0, 0, 0};
            for (int axis = 0; axis < dim_; ++axis)
                side[static_cast<std::size_t>(axis)] =
                    wrapped_coords[static_cast<std::size_t>(axis)] -
                    2 * parent[static_cast<std::size_t>(axis)];
            const CoordKey parent_key{parent[0], parent[1], parent[2]};
            auto center_it = coarse_inner.find(parent_key);
            if (center_it == coarse_inner.end() || solid_at(center_it->second, 0))
                continue;
            ProlongTarget target;
            target.fine_ref = fine_ref;
            core::real_t center_weight = core::real_t(1);
            for (int code = 0; code < stencil_count; ++code)
            {
                int remaining = code;
                std::array<int, 3> offset{0, 0, 0};
                core::real_t weight = core::real_t(1);
                bool all_zero = true;
                for (int axis = 0; axis < dim_; ++axis)
                {
                    const int step = remaining % 3 - 1;
                    remaining /= 3;
                    offset[static_cast<std::size_t>(axis)] = step;
                    if (step != 0)
                        all_zero = false;
                    weight *= axis_offset_weight(side[static_cast<std::size_t>(axis)], step);
                }
                if (all_zero)
                    continue;
                std::array<int, 3> neighbor{parent[0] + offset[0], parent[1] + offset[1],
                                            parent[2] + offset[2]};
                bool valid = true;
                for (int axis = 0; axis < 3; ++axis)
                {
                    if (periodic_[axis])
                    {
                        neighbor[static_cast<std::size_t>(axis)] = wrap_coordinate(
                            neighbor[static_cast<std::size_t>(axis)], coarse_dims_[axis], true);
                    }
                    else if (neighbor[static_cast<std::size_t>(axis)] < 0 ||
                             neighbor[static_cast<std::size_t>(axis)] >= coarse_dims_[axis])
                    {
                        valid = false;
                        break;
                    }
                }
                if (!valid)
                    continue;
                const CoordKey neighbor_key{neighbor[0], neighbor[1], neighbor[2]};
                auto it = coarse_inner.find(neighbor_key);
                if (it == coarse_inner.end() || solid_at(it->second, 0))
                    continue;
                target.terms.push_back(
                    ProlongTerm{ensure_source(it->second, neighbor_key), weight});
                center_weight -= weight;
            }
            if (std::abs(static_cast<double>(center_weight)) > 1e-15)
            {
                target.terms.push_back(
                    ProlongTerm{ensure_source(center_it->second, parent_key), center_weight});
            }
            if (!target.terms.empty())
                prolong_targets_.push_back(std::move(target));
        }

        interface_entry_count_ = restrict_targets_.size() + prolong_targets_.size();
        interface_empty_ = restrict_targets_.empty() && prolong_targets_.empty();
        if (!interface_empty_)
        {
            const std::size_t source_values =
                coarse_sources_.size() * static_cast<std::size_t>(components());
            coarse_snapshot_.assign(source_values, core::real_t(0));
            coarse_current_.assign(source_values, core::real_t(0));
            coarse_blended_.assign(source_values, core::real_t(0));
            restrict_values_.assign(
                restrict_targets_.size() * static_cast<std::size_t>(components()), core::real_t(0));
            build_p2p_plans();
        }
        (void)rank;
    }

    core::real_t PdfLevelSynchronizer::tau_of(const SimulationAssembly &assembly) const
    {
        if (const auto *dist = fluid_distribution(assembly, 0))
            return dist->tau;
        return core::real_t(1);
    }

    void PdfLevelSynchronizer::build_p2p_plans()
    {
        const int rank = current_rank();
        const int comps = components();
        restrict_sends_.clear();
        restrict_recvs_.clear();
        prolong_sends_.clear();
        prolong_recvs_.clear();

        // Restrict: fine child owner -> coarse target owner.
        std::map<int, RestrictSendMsg> rsend_map;
        std::map<int, RestrictRecvMsg> rrecv_map;
        for (std::size_t target_index = 0; target_index < restrict_targets_.size(); ++target_index)
        {
            const RestrictTarget &target = restrict_targets_[target_index];
            for (const CellRef &child : target.children)
            {
                if (child.owner_rank == target.coarse_ref.owner_rank)
                    continue;
                if (child.owner_rank == rank)
                    rsend_map[target.coarse_ref.owner_rank].items.push_back(
                        RestrictSendItem{target_index, child});
                else if (target.coarse_ref.owner_rank == rank)
                    rrecv_map[child.owner_rank].target_indices.push_back(target_index);
            }
        }
        int next_tag = 41000;
        for (auto &[dest, msg] : rsend_map)
        {
            msg.dest_rank = dest;
            msg.tag = next_tag;
            msg.buffer.assign(msg.items.size() * static_cast<std::size_t>(comps), core::real_t(0));
            restrict_sends_.push_back(std::move(msg));
        }
        for (auto &[src, msg] : rrecv_map)
        {
            msg.src_rank = src;
            msg.tag = next_tag;
            msg.buffer.assign(msg.target_indices.size() * static_cast<std::size_t>(comps),
                              core::real_t(0));
            restrict_recvs_.push_back(std::move(msg));
        }

        // Prolong: coarse source owner -> fine target owner (deduplicated per
        // (source_index, target_rank)).
        std::map<int, std::vector<std::size_t>> psend_indices;
        std::map<int, std::vector<std::size_t>> precv_indices;
        std::map<std::pair<int, int>, std::unordered_map<std::size_t, bool>> seen;
        for (const ProlongTarget &target : prolong_targets_)
        {
            const int dst = target.fine_ref.owner_rank;
            for (const ProlongTerm &term : target.terms)
            {
                const int src = coarse_sources_[term.source_index].owner_rank;
                if (src == dst)
                    continue;
                if (src == rank && seen[{src, dst}].emplace(term.source_index, true).second)
                    psend_indices[dst].push_back(term.source_index);
                else if (dst == rank && seen[{src, dst}].emplace(term.source_index, true).second)
                    precv_indices[src].push_back(term.source_index);
            }
        }
        const int prolong_tag = 42000;
        for (auto &[dest, idxs] : psend_indices)
        {
            std::sort(idxs.begin(), idxs.end());
            ProlongSendMsg msg;
            msg.dest_rank = dest;
            msg.tag = prolong_tag;
            msg.buffer.assign(idxs.size() * static_cast<std::size_t>(comps), core::real_t(0));
            msg.source_indices = std::move(idxs);
            prolong_sends_.push_back(std::move(msg));
        }
        for (auto &[src, idxs] : precv_indices)
        {
            std::sort(idxs.begin(), idxs.end());
            ProlongRecvMsg msg;
            msg.src_rank = src;
            msg.tag = prolong_tag;
            msg.buffer.assign(idxs.size() * static_cast<std::size_t>(comps), core::real_t(0));
            msg.source_indices = std::move(idxs);
            prolong_recvs_.push_back(std::move(msg));
        }

        if (!restrict_sends_.empty() || !restrict_recvs_.empty() || !prolong_sends_.empty() ||
            !prolong_recvs_.empty())
        {
            std::vector<communication::MpiBlockInfo> infos;
            transport_ = communication::create_transport(infos);
        }
    }

    void PdfLevelSynchronizer::read_state(const SimulationAssembly &assembly, const CellRef &ref,
                                          int parity, core::real_t *out) const
    {
        const int comps = components();
        for (int c = 0; c < comps; ++c)
            out[c] = core::real_t(0);

        const auto *dist = fluid_distribution(assembly, ref.local_index);
        if (dist == nullptr || !dist->macro_view)
            return;

        const auto &macro = *dist->macro_view;
        const core::real_t rho = macro.rho(ref.node);
        const core::real_t ux = macro.ux(ref.node);
        const core::real_t uy = dim_ >= 2 ? macro.uy(ref.node) : core::real_t(0);
        const core::real_t uz = dim_ >= 3 ? macro.uz(ref.node) : core::real_t(0);

        out[0] = rho;
        out[1] = rho * ux;
        if (dim_ >= 2)
            out[2] = rho * uy;
        if (dim_ >= 3)
            out[3] = rho * uz;

        const int neq_offset = 1 + dim_;
        dispatch_by_lattice(
            dist->lattice_tag,
            [&](auto lat)
            {
                using Lattice = typename decltype(lat)::type;
                const auto &pdfs =
                    const_cast<SimulationAssembly::Distribution *>(dist)->pdf_view<Lattice>();
                core::Vector<core::real_t, Lattice::D> velocity{};
                velocity[0] = ux;
                if constexpr (Lattice::D >= 2)
                    velocity[1] = uy;
                if constexpr (Lattice::D >= 3)
                    velocity[2] = uz;
                for (int q = 0; q < Lattice::Q && q < q_; ++q)
                {
                    const core::real_t feq = dynamics::compute_feq<Lattice>(q, rho, velocity);
                    out[neq_offset + q] = pdfs.read(ref.node, q, parity) - feq;
                }
            });
    }

    void PdfLevelSynchronizer::write_state(SimulationAssembly &assembly, const CellRef &ref,
                                           const core::real_t *values, core::real_t neq_scale,
                                           int parity) const
    {
        auto *dist = fluid_distribution(assembly, ref.local_index);
        if (dist == nullptr || !dist->macro_view)
            return;
        const core::real_t rho = values[0];
        const core::real_t inv_rho =
            rho > core::real_t(0) ? core::real_t(1) / rho : core::real_t(0);
        core::real_t u[3] = {values[1] * inv_rho, core::real_t(0), core::real_t(0)};
        if (dim_ >= 2)
            u[1] = values[2] * inv_rho;
        if (dim_ >= 3)
            u[2] = values[3] * inv_rho;
        auto &macro = *dist->macro_view;
        macro.rho(ref.node) = rho;
        macro.ux(ref.node) = u[0];
        macro.uy(ref.node) = u[1];
        macro.uz(ref.node) = u[2];
        const int neq_offset = 1 + dim_;
        dispatch_by_lattice(dist->lattice_tag,
                            [&](auto lat)
                            {
                                using Lattice = typename decltype(lat)::type;
                                auto &pdfs = dist->pdf_view<Lattice>();
                                core::Vector<core::real_t, Lattice::D> velocity{};
                                velocity[0] = u[0];
                                if constexpr (Lattice::D >= 2)
                                    velocity[1] = u[1];
                                if constexpr (Lattice::D >= 3)
                                    velocity[2] = u[2];
                                for (int q = 0; q < Lattice::Q; ++q)
                                {
                                    const core::real_t f_neq =
                                        (q < q_) ? values[neq_offset + q] * neq_scale
                                                 : core::real_t(0);
                                    pdfs.write(ref.node, q, parity) =
                                        dynamics::compute_feq<Lattice>(q, rho, velocity) + f_neq;
                                }
                            });
    }

    void PdfLevelSynchronizer::gather_coarse_sources(std::vector<core::real_t> &values)
    {
        pull_assembly_host(*coarse_);
        const int rank = current_rank();
        const int comps = components();
        const int parity = coarse_->scheme ? coarse_->scheme->current_parity() : 0;
        values.assign(coarse_sources_.size() * static_cast<std::size_t>(comps), core::real_t(0));
        for (std::size_t index = 0; index < coarse_sources_.size(); ++index)
        {
            if (coarse_sources_[index].owner_rank != rank)
                continue;
            read_state(*coarse_, coarse_sources_[index], parity,
                       values.data() + index * static_cast<std::size_t>(comps));
        }

        if (!transport_ || (prolong_sends_.empty() && prolong_recvs_.empty()))
            return;

        for (auto &msg : prolong_sends_)
        {
            for (std::size_t k = 0; k < msg.source_indices.size(); ++k)
            {
                const std::size_t src = msg.source_indices[k];
                std::memcpy(msg.buffer.data() + k * static_cast<std::size_t>(comps),
                            values.data() + src * static_cast<std::size_t>(comps),
                            static_cast<std::size_t>(comps) * sizeof(core::real_t));
            }
        }
        exchange_messages(*transport_, prolong_sends_, prolong_recvs_);
        for (const auto &msg : prolong_recvs_)
        {
            for (std::size_t k = 0; k < msg.source_indices.size(); ++k)
            {
                const std::size_t src = msg.source_indices[k];
                std::memcpy(values.data() + src * static_cast<std::size_t>(comps),
                            msg.buffer.data() + k * static_cast<std::size_t>(comps),
                            static_cast<std::size_t>(comps) * sizeof(core::real_t));
            }
        }
    }

    void PdfLevelSynchronizer::restore_coarse_interface(const std::vector<core::real_t> &restricted)
    {
        const int rank = current_rank();
        const int comps = components();
        const int parity = coarse_->scheme ? coarse_->scheme->current_parity() : 0;
        const core::real_t neq_scale =
            (tau_fine_ > core::real_t(0) && tau_coarse_ > core::real_t(0))
                ? (tau_coarse_ / tau_fine_)
                : core::real_t(1);
        std::vector<core::real_t> values(static_cast<std::size_t>(comps), core::real_t(0));
        for (std::size_t index = 0; index < restrict_targets_.size(); ++index)
        {
            const RestrictTarget &target = restrict_targets_[index];
            if (target.coarse_ref.owner_rank != rank)
                continue;
            const core::real_t inv =
                core::real_t(1) / static_cast<core::real_t>(target.children.size());
            const core::real_t *source =
                restricted.data() + index * static_cast<std::size_t>(comps);
            for (int c = 0; c < comps; ++c)
                values[static_cast<std::size_t>(c)] = source[c] * inv;
            write_state(*coarse_, target.coarse_ref, values.data(), neq_scale, parity);
        }
    }

    void PdfLevelSynchronizer::prolongate_fine(const std::vector<core::real_t> &coarse_values)
    {
        const int rank = current_rank();
        const int comps = components();
        const int parity = fine_->scheme ? fine_->scheme->current_parity() : 0;
        const core::real_t neq_scale =
            (tau_fine_ > core::real_t(0) && tau_coarse_ > core::real_t(0))
                ? (tau_fine_ / tau_coarse_)
                : core::real_t(1);
        std::vector<core::real_t> values(static_cast<std::size_t>(comps), core::real_t(0));
        for (const ProlongTarget &target : prolong_targets_)
        {
            if (target.fine_ref.owner_rank != rank)
                continue;
            std::fill(values.begin(), values.end(), core::real_t(0));
            for (const ProlongTerm &term : target.terms)
            {
                const core::real_t *source =
                    coarse_values.data() + term.source_index * static_cast<std::size_t>(comps);
                for (int c = 0; c < comps; ++c)
                    values[static_cast<std::size_t>(c)] += term.weight * source[c];
            }
            write_state(*fine_, target.fine_ref, values.data(), neq_scale, parity);
        }
    }

    void PdfLevelSynchronizer::restrict_only()
    {
        if (interface_empty_)
            return;
        pull_assembly_host(*coarse_);
        pull_assembly_host(*fine_);
        const int rank = current_rank();
        const int comps = components();
        const int fine_parity = fine_->scheme ? fine_->scheme->current_parity() : 0;
        restrict_values_.assign(restrict_targets_.size() * static_cast<std::size_t>(comps),
                                core::real_t(0));
        std::vector<core::real_t> scratch(static_cast<std::size_t>(comps), core::real_t(0));

        for (std::size_t index = 0; index < restrict_targets_.size(); ++index)
        {
            const RestrictTarget &target = restrict_targets_[index];
            if (target.coarse_ref.owner_rank != rank)
                continue;
            core::real_t *destination =
                restrict_values_.data() + index * static_cast<std::size_t>(comps);
            for (const CellRef &child : target.children)
            {
                if (child.owner_rank != rank)
                    continue;
                read_state(*fine_, child, fine_parity, scratch.data());
                for (int c = 0; c < comps; ++c)
                    destination[c] += scratch[static_cast<std::size_t>(c)];
            }
        }

        if (transport_ && (!restrict_sends_.empty() || !restrict_recvs_.empty()))
        {
            for (auto &msg : restrict_sends_)
            {
                for (std::size_t k = 0; k < msg.items.size(); ++k)
                {
                    read_state(*fine_, msg.items[k].child, fine_parity,
                               msg.buffer.data() + k * static_cast<std::size_t>(comps));
                }
            }
            exchange_messages(*transport_, restrict_sends_, restrict_recvs_);
            for (const auto &msg : restrict_recvs_)
            {
                for (std::size_t k = 0; k < msg.target_indices.size(); ++k)
                {
                    core::real_t *destination =
                        restrict_values_.data() +
                        msg.target_indices[k] * static_cast<std::size_t>(comps);
                    const core::real_t *incoming =
                        msg.buffer.data() + k * static_cast<std::size_t>(comps);
                    for (int c = 0; c < comps; ++c)
                        destination[c] += incoming[c];
                }
            }
        }

        restore_coarse_interface(restrict_values_);
        push_assembly_device(*coarse_);
        if (coarse_->observation_services)
            coarse_->observation_services->state_restored();
    }

    void PdfLevelSynchronizer::prolongate_only()
    {
        if (interface_empty_)
            return;
        pull_assembly_host(*coarse_);
        gather_coarse_sources(coarse_current_);
        prolongate_fine(coarse_current_);
        push_assembly_device(*fine_);
        if (fine_->observation_services)
            fine_->observation_services->state_restored();
    }

    void PdfLevelSynchronizer::synchronize()
    {
        if (interface_empty_)
            return;
        restrict_only();
        prolongate_only();
    }

    void PdfLevelSynchronizer::begin_coarse_step()
    {
        if (interface_empty_)
            return;
        gather_coarse_sources(coarse_snapshot_);
        snapshot_valid_ = true;
    }

    void PdfLevelSynchronizer::interpolate_fine(int substep, int substeps)
    {
        if (interface_empty_ || substeps <= 0)
            return;
        gather_coarse_sources(coarse_current_);
        const core::real_t alpha =
            static_cast<core::real_t>(substep) / static_cast<core::real_t>(substeps);
        if (!snapshot_valid_ || coarse_snapshot_.size() != coarse_current_.size())
        {
            prolongate_fine(coarse_current_);
            push_assembly_device(*fine_);
            return;
        }
        for (std::size_t i = 0; i < coarse_current_.size(); ++i)
            coarse_blended_[i] =
                (core::real_t(1) - alpha) * coarse_snapshot_[i] + alpha * coarse_current_[i];
        prolongate_fine(coarse_blended_);
        push_assembly_device(*fine_);
    }

} // namespace opencal::pipeline
