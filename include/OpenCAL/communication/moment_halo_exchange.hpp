#pragma once
// ============================================================================
//  moment_halo_exchange.hpp — MPI halo strategy for the moment scheme
// ============================================================================
//
//  The moment scheme runs the collision pass before exchanging data and the
//  gather pass afterwards.  A ghost node therefore needs the same post-collision
//  quantities the neighbour produced locally: density, momentum velocity, the
//  relaxed Pi cached by the collision pass and the effective relaxation rate.
//  The exchange overwrites those fields in the destination block's current
//  layer and kernel cache so the gather sees a consistent ghost state.
//
//  Directions are deduplicated per block by (neighbor_block, send_nodes,
//  recv_nodes).  A block with a halo on one axis only receives topology entries
//  for all lattice directions that share that face; without deduplication the
//  same ghost nodes would be packed, sent and unpacked several times.  Self
//  loops (a single block that wraps onto itself on a periodic axis) are skipped
//  because the kernel already resolves that wrap inside the block storage.

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/halo_direction_utils.hpp>
#include <OpenCAL/communication/halo_pack_moment.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/force_accumulator.hpp>
#include <OpenCAL/pipeline/moment_block.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace opencal::communication {

template <typename Lattice = core::lattice::D2Q9,
          class MacroT = core::real_t, class PiT = core::real_t,
          class SgsModel = opencal::dynamics::relaxation::NoSgs>
class MomentMpiHalo final
    : public scheme::IMomentHalo<Lattice, MacroT, PiT, SgsModel>
{
public:
    using base_t = scheme::IMomentHalo<Lattice, MacroT, PiT, SgsModel>;
    using block_t = typename base_t::block_t;
    using pack_t = MomentHaloPack<Lattice, MacroT, PiT, SgsModel>;
    using index_t = core::Index;

    static constexpr int dim = Lattice::D;
    static constexpr std::size_t payload_size = pack_t::payload_size;

    /// Build the exchange plan from the local blocks and their topology.
    ///
    /// Node indices are validated against each block's memory so a mismatched
    /// decomposition fails during assembly instead of corrupting memory in the
    /// step loop.  The transport is kept for cross-rank messages; same-rank
    /// halos are copied inside this class and never touch the transport.
    void init(std::vector<block_t *> blocks,
              const std::vector<MpiBlockInfo> &infos,
              std::unique_ptr<IHaloTransport> transport)
    {
        if (blocks.size() != infos.size())
            throw std::invalid_argument(
                "MomentMpiHalo: local block count (" +
                std::to_string(blocks.size()) +
                ") disagrees with halo metadata count (" +
                std::to_string(infos.size()) + ")");
        if (!transport)
            throw std::invalid_argument(
                "MomentMpiHalo: a transport is required for cross-rank halos");

        blocks_.clear();
        block_ids_.clear();
        messages_.clear();
        local_copies_.clear();
        local_buf_.clear();
        deduplicated_directions_ = 0;
        skipped_self_halos_ = 0;
        block_ids_.reserve(blocks.size());
        std::unordered_map<index_t, std::size_t> id_to_local;

        for (std::size_t bi = 0; bi < blocks.size(); ++bi)
        {
            const block_t *block = blocks[bi];
            if (block == nullptr)
                throw std::invalid_argument(
                    "MomentMpiHalo: null local block");
            const index_t block_id = block->bd.block_id();
            if (block_id != infos[bi].block.block_id())
                throw std::invalid_argument(
                    "MomentMpiHalo: block " + std::to_string(block_id) +
                    " does not match halo metadata block " +
                    std::to_string(infos[bi].block.block_id()));
            if (id_to_local.count(block_id) != 0)
                throw std::invalid_argument(
                    "MomentMpiHalo: duplicate local block id " +
                    std::to_string(block_id));
            id_to_local.emplace(block_id, bi);
            block_ids_.push_back(block_id);
        }
        blocks_ = std::move(blocks);
        transport_ = std::move(transport);

        std::set<std::pair<int, int>> used_tags;
        std::size_t max_local_chunk = 0;

        for (std::size_t bi = 0; bi < blocks_.size(); ++bi)
        {
            const block_t &block = *blocks_[bi];
            const MpiBlockInfo &info = infos[bi];

            for (const auto &entry : sorted_halos(info.communication_halos))
            {
                const int dir = entry.first;
                const MpiBlockInfo::DirectionalHalo &halo = *entry.second;
                if (halo.neighbor_rank < 0)
                    continue;
                if (halo.neighbor_block == block.bd.block_id())
                {
                    ++skipped_self_halos_;
                    continue;
                }
                validate_halo_nodes(block.bd, block.bd, halo.send_nodes,
                                    halo.recv_nodes, block.bd.block_id(),
                                    block.bd.block_id(), halo.neighbor_block,
                                    dir);
                if (halo.send_nodes.empty())
                    continue;
                if (duplicate_message(messages_, bi, halo))
                {
                    ++deduplicated_directions_;
                    continue;
                }

                const int tag = halo_message_tag(
                    block.bd, info.lattice_tag, halo.neighbor_block, dir, true);
                if (!used_tags.emplace(halo.neighbor_rank, tag).second)
                    throw std::invalid_argument(
                        "MomentMpiHalo: two halo messages of block " +
                        std::to_string(block.bd.block_id()) +
                        " to rank " + std::to_string(halo.neighbor_rank) +
                        " collide on tag " + std::to_string(tag));

                Message msg;
                msg.block = bi;
                msg.neighbor_rank = halo.neighbor_rank;
                msg.neighbor_block = halo.neighbor_block;
                msg.tag = tag;
                msg.send_nodes = halo.send_nodes;
                msg.recv_nodes = halo.recv_nodes;
                const std::size_t chunk =
                    halo.send_nodes.size() * payload_size;
                msg.send_buf.assign(chunk, core::real_t(0));
                msg.recv_buf.assign(chunk, core::real_t(0));
                messages_.push_back(std::move(msg));
            }

            for (const auto &entry : sorted_halos(info.local_halos))
            {
                const int dir = entry.first;
                const MpiBlockInfo::DirectionalHalo &halo = *entry.second;
                if (halo.neighbor_block == block.bd.block_id())
                {
                    ++skipped_self_halos_;
                    continue;
                }
                const auto src_it = id_to_local.find(halo.neighbor_block);
                if (src_it == id_to_local.end())
                    throw std::invalid_argument(
                        "MomentMpiHalo: local halo of block " +
                        std::to_string(block.bd.block_id()) +
                        " points at block " +
                        std::to_string(halo.neighbor_block) +
                        " which this rank does not own");
                const std::size_t src_bi = src_it->second;
                const MpiBlockInfo &src_info = infos[src_bi];
                const auto *rev = find_reverse_local_halo(
                    src_info, info.lattice_tag, block.bd.block_id(), dir);
                if (rev == nullptr)
                    throw std::invalid_argument(
                        "MomentMpiHalo: local halo of block " +
                        std::to_string(block.bd.block_id()) +
                        " direction " + std::to_string(dir) +
                        " has no mirrored direction on block " +
                        std::to_string(halo.neighbor_block));
                // The send list addresses the source block's memory while the
                // receive list addresses this block's ghost layer.  A
                // decomposition that does not divide evenly gives adjacent
                // blocks different local sizes, so each list must be checked
                // against the block that owns those indices.
                validate_halo_nodes(blocks_[src_bi]->bd, block.bd,
                                    rev->send_nodes, halo.recv_nodes,
                                    blocks_[src_bi]->bd.block_id(),
                                    block.bd.block_id(), halo.neighbor_block,
                                    dir);
                if (halo.recv_nodes.empty())
                    continue;
                if (duplicate_local_copy(local_copies_, src_bi, bi,
                                         rev->send_nodes, halo.recv_nodes))
                {
                    ++deduplicated_directions_;
                    continue;
                }

                LocalCopy copy;
                copy.src_block = src_bi;
                copy.dst_block = bi;
                copy.send_nodes = rev->send_nodes;
                copy.recv_nodes = halo.recv_nodes;
                max_local_chunk =
                    std::max(max_local_chunk,
                             copy.send_nodes.size() * payload_size);
                local_copies_.push_back(std::move(copy));
            }
        }

        local_buf_.assign(max_local_chunk, core::real_t(0));
        /// One packed allreduce keeps the collective count independent of how
        /// many zones the force table reports on a rank.
        allreduce_ = [](core::real_t *data, std::size_t count) {
            global_sum_array(core::span<core::real_t>(data, count));
        };
        initialized_ = true;
    }

    void exchange(std::vector<std::unique_ptr<block_t>> &blocks,
                  scheme::IMomentDeviceHalo *device = nullptr) override
    {
        if (!initialized_)
            throw std::logic_error("MomentMpiHalo: exchange before init");
        if (blocks.size() != block_ids_.size())
            throw std::invalid_argument(
                "MomentMpiHalo: engine block count changed after init");
        for (std::size_t bi = 0; bi < blocks.size(); ++bi)
        {
            if (blocks[bi] == nullptr ||
                blocks[bi]->bd.block_id() != block_ids_[bi])
                throw std::invalid_argument(
                    "MomentMpiHalo: engine blocks disagree with the halo plan");
        }

        for (auto &msg : messages_)
        {
            if (device != nullptr)
            {
                device->pack_block_halo(
                    static_cast<int>(msg.block), msg.send_nodes.data(),
                    static_cast<index_t>(msg.send_nodes.size()),
                    msg.send_buf.data());
            }
            else
            {
                block_t &block = *blocks[msg.block];
                auto current = block.current_view();
                pack_t::pack(
                    current, *block.kernel,
                    core::span<const index_t>(msg.send_nodes.data(),
                                              msg.send_nodes.size()),
                    msg.send_buf);
            }
            transport_->isend(
                msg.neighbor_rank, msg.send_buf.data(),
                msg.send_buf.size() * sizeof(core::real_t), msg.tag);
            transport_->irecv(
                msg.neighbor_rank, msg.recv_buf.data(),
                msg.recv_buf.size() * sizeof(core::real_t), msg.tag);
        }
        transport_->wait_all();

        for (auto &msg : messages_)
        {
            if (device != nullptr)
            {
                device->unpack_block_halo(
                    static_cast<int>(msg.block), msg.recv_nodes.data(),
                    static_cast<index_t>(msg.recv_nodes.size()),
                    msg.recv_buf.data());
            }
            else
            {
                block_t &block = *blocks[msg.block];
                auto current = block.current_view();
                pack_t::unpack(
                    current, *block.kernel,
                    core::span<const index_t>(msg.recv_nodes.data(),
                                              msg.recv_nodes.size()),
                    msg.recv_buf);
            }
        }

        for (const auto &copy : local_copies_)
        {
            if (device != nullptr)
            {
                device->pack_block_halo(
                    static_cast<int>(copy.src_block),
                    copy.send_nodes.data(),
                    static_cast<index_t>(copy.send_nodes.size()),
                    local_buf_.data());
                device->unpack_block_halo(
                    static_cast<int>(copy.dst_block),
                    copy.recv_nodes.data(),
                    static_cast<index_t>(copy.recv_nodes.size()),
                    local_buf_.data());
            }
            else
            {
                block_t &src = *blocks[copy.src_block];
                block_t &dst = *blocks[copy.dst_block];
                auto src_view = src.current_view();
                pack_t::pack(
                    src_view, *src.kernel,
                    core::span<const index_t>(copy.send_nodes.data(),
                                              copy.send_nodes.size()),
                    local_buf_);
                auto dst_view = dst.current_view();
                pack_t::unpack(
                    dst_view, *dst.kernel,
                    core::span<const index_t>(copy.recv_nodes.data(),
                                              copy.recv_nodes.size()),
                    local_buf_);
            }
        }
    }

    void reduce_force(domain::ForceAccumulator<dim> &force) override
    {
        if (!allreduce_)
            throw std::logic_error(
                "MomentMpiHalo: force reduction before init");
        force.reduce_packed(allreduce_);
    }

    std::size_t message_count() const { return messages_.size(); }
    std::size_t local_copy_count() const { return local_copies_.size(); }
    std::size_t deduplicated_directions() const
    {
        return deduplicated_directions_;
    }
    std::size_t skipped_self_halos() const { return skipped_self_halos_; }
    std::vector<int> message_tags() const
    {
        std::vector<int> tags;
        tags.reserve(messages_.size());
        for (const auto &msg : messages_)
            tags.push_back(msg.tag);
        return tags;
    }

private:
    struct Message
    {
        std::size_t block = 0;
        int neighbor_rank = -1;
        index_t neighbor_block = static_cast<index_t>(-1);
        int tag = 0;
        std::vector<index_t> send_nodes;
        std::vector<index_t> recv_nodes;
        std::vector<core::real_t> send_buf;
        std::vector<core::real_t> recv_buf;
    };

    struct LocalCopy
    {
        std::size_t src_block = 0;
        std::size_t dst_block = 0;
        std::vector<index_t> send_nodes;
        std::vector<index_t> recv_nodes;
    };

    using HaloTable = std::unordered_map<int, MpiBlockInfo::DirectionalHalo>;

    static std::vector<std::pair<int, const MpiBlockInfo::DirectionalHalo *>>
    sorted_halos(const HaloTable &halos)
    {
        std::vector<std::pair<int, const MpiBlockInfo::DirectionalHalo *>>
            ordered;
        ordered.reserve(halos.size());
        for (const auto &[dir, halo] : halos)
            ordered.emplace_back(dir, &halo);
        std::sort(ordered.begin(), ordered.end(),
                  [](const auto &a, const auto &b) {
                      return a.first < b.first;
                  });
        return ordered;
    }

    static void validate_halo_nodes(
        const domain::BlockDomain &send_block,
        const domain::BlockDomain &recv_block,
        const std::vector<index_t> &send_nodes,
        const std::vector<index_t> &recv_nodes, index_t send_block_id,
        index_t recv_block_id, index_t neighbor_block, int dir)
    {
        if (send_nodes.size() != recv_nodes.size())
            throw std::invalid_argument(
                "MomentMpiHalo: block " + std::to_string(recv_block_id) +
                " direction " + std::to_string(dir) + " to block " +
                std::to_string(neighbor_block) + " has " +
                std::to_string(send_nodes.size()) + " send nodes but " +
                std::to_string(recv_nodes.size()) + " receive nodes");
        for (const index_t n : send_nodes)
            if (n >= send_block.total_nodes())
                throw std::invalid_argument(
                    "MomentMpiHalo: send node " + std::to_string(n) +
                    " is outside block " + std::to_string(send_block_id));
        for (const index_t n : recv_nodes)
            if (n >= recv_block.total_nodes())
                throw std::invalid_argument(
                    "MomentMpiHalo: receive node " + std::to_string(n) +
                    " is outside block " + std::to_string(recv_block_id));
    }

    static bool duplicate_message(const std::vector<Message> &messages,
                                  std::size_t block,
                                  const MpiBlockInfo::DirectionalHalo &halo)
    {
        for (const auto &msg : messages)
            if (msg.block == block &&
                msg.neighbor_block == halo.neighbor_block &&
                msg.neighbor_rank == halo.neighbor_rank &&
                msg.send_nodes == halo.send_nodes &&
                msg.recv_nodes == halo.recv_nodes)
                return true;
        return false;
    }

    static bool duplicate_local_copy(const std::vector<LocalCopy> &copies,
                                     std::size_t src_block,
                                     std::size_t dst_block,
                                     const std::vector<index_t> &send_nodes,
                                     const std::vector<index_t> &recv_nodes)
    {
        for (const auto &copy : copies)
            if (copy.src_block == src_block && copy.dst_block == dst_block &&
                copy.send_nodes == send_nodes && copy.recv_nodes == recv_nodes)
                return true;
        return false;
    }

    bool initialized_ = false;
    std::vector<block_t *> blocks_;
    std::vector<index_t> block_ids_;
    std::vector<Message> messages_;
    std::vector<LocalCopy> local_copies_;
    std::vector<core::real_t> local_buf_;
    std::unique_ptr<IHaloTransport> transport_;
    std::function<void(core::real_t *, std::size_t)> allreduce_;
    std::size_t deduplicated_directions_ = 0;
    std::size_t skipped_self_halos_ = 0;
};

} // namespace opencal::communication
