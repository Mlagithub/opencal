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
//
//  Every cross-rank message is preceded on the wire by a fixed-size header.
//  The sender stamps its own block as the source and the peer as the
//  destination; the receiver therefore expects the reverse direction before
//  decoding any payload word.

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/halo_pack_moment.hpp>
#include <OpenCAL/communication/halo_tag_codec.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block_id.hpp>
#include <OpenCAL/domain/force_accumulator.hpp>
#include <OpenCAL/pipeline/moment_block.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace opencal::communication
{

    template <typename Lattice = core::lattice::D2Q9, class MacroT = core::real_t,
              class PiT = core::real_t, class SgsModel = opencal::dynamics::relaxation::NoSgs>
    class MomentMpiHalo final : public scheme::IMomentHalo<Lattice, MacroT, PiT, SgsModel>
    {
      public:
        using base_t = scheme::IMomentHalo<Lattice, MacroT, PiT, SgsModel>;
        using block_t = typename base_t::block_t;
        using pack_t = MomentHaloPack<Lattice, MacroT, PiT, SgsModel>;
        using index_t = core::Index;
        using block_id_t = domain::BlockId;

        static constexpr int dim = Lattice::D;
        static constexpr std::size_t payload_size = pack_t::payload_size;

        /// Build the exchange plan from the local blocks and their topology.
        ///
        /// Node indices are validated against each block's memory so a mismatched
        /// decomposition fails during assembly instead of corrupting memory in the
        /// step loop.  The transport is kept for cross-rank messages; same-rank
        /// halos are copied inside this class and never touch the transport.
        void init(std::vector<block_t *> blocks, const std::vector<MpiBlockInfo> &infos,
                  std::unique_ptr<IHaloTransport> transport)
        {
            initialized_ = false;
            blocks_.clear();
            block_ids_.clear();
            messages_.clear();
            local_copies_.clear();
            local_buf_.clear();
            transport_.reset();
            allreduce_ = nullptr;
            deduplicated_directions_ = 0;
            skipped_self_halos_ = 0;

            std::vector<HaloKeySetDigest> digests;
            std::string local_error;
            try
            {
                ASSERT_ENSURE(transport != nullptr, ConfigValidationFailed, "MomentMpiHalo",
                              "a transport is required for cross-rank halos");
                const auto id_to_local = validate_blocks(blocks, infos);
                blocks_ = std::move(blocks);
                transport_ = std::move(transport);

                std::size_t max_local_chunk = 0;
                plan_cross_rank_messages(infos);
                plan_local_copies(infos, id_to_local, max_local_chunk);
                digests = plan_message_tags();
                local_buf_.assign(max_local_chunk, core::real_t(0));
                /// One packed allreduce keeps the collective count independent of how
                /// many zones the force table reports on a rank.
                allreduce_ = [](core::real_t *data, std::size_t count)
                { global_sum_array(core::span<core::real_t>(data, count)); };
            }
            catch (const std::exception &error)
            {
                local_error = error.what();
            }

            // Every rank must agree on whether its local plan succeeded before any
            // key-symmetry collective runs; otherwise one rank exits early while
            // the others block inside the collective.
            if (MpiGuard::instance().enabled())
            {
                const bool all_ok = global_land(local_error.empty());
                if (!all_ok)
                    throw ConfigValidationFailed(
                        "MomentMpiHalo",
                        local_error.empty() ? "halo plan rejected on another rank" : local_error);
            }
            else if (!local_error.empty())
            {
                throw ConfigValidationFailed("MomentMpiHalo", local_error);
            }

            verify_halo_key_symmetry(digests);
            initialized_ = true;
        }

        void exchange(std::vector<std::unique_ptr<block_t>> &blocks,
                      scheme::IMomentDeviceHalo *device = nullptr) override
        {
            if (!initialized_)
                throw std::logic_error("MomentMpiHalo: exchange before init");
            if (blocks.size() != block_ids_.size())
                ASSERT_ENSURE(false, ConfigValidationFailed, "MomentMpiHalo",
                              "engine block count changed after init");
            for (std::size_t local_index = 0; local_index < blocks.size(); ++local_index)
            {
                const block_id_t current_id =
                    blocks[local_index] != nullptr
                        ? block_id_t::from_index(blocks[local_index]->domain().block_id())
                        : block_id_t{};
                if (blocks[local_index] == nullptr || current_id != block_ids_[local_index])
                    ASSERT_ENSURE(false, ConfigValidationFailed, "MomentMpiHalo",
                                  "engine blocks disagree with the halo plan");
            }

            const std::size_t header_words = HaloTagCodec::wire_header_words();
            for (auto &message : messages_)
            {
                const std::size_t payload_words = message.send_buf.size() - header_words;
                const HaloMessageHeader expected =
                    HaloTagCodec::make_header(message.tag_key, block_ids_[message.local_block],
                                              message.neighbor_block, payload_words);
                HaloTagCodec::validate_header(expected, message.header, "MomentMpiHalo");
                HaloTagCodec::validate_payload(message.header, payload_words, "MomentMpiHalo");
                HaloTagCodec::validate_payload(
                    message.header, message.recv_buf.size() - header_words, "MomentMpiHalo");

                HaloTagCodec::write_wire_header(message.send_buf.data(), message.send_buf.size(),
                                                expected);
                core::real_t *payload = message.send_buf.data() + header_words;
                if (device != nullptr)
                {
                    device->pack_block_halo(
                        static_cast<int>(message.local_block), message.send_nodes.data(),
                        static_cast<index_t>(message.send_nodes.size()), payload);
                }
                else
                {
                    block_t &block = *blocks[message.local_block];
                    auto current = block.current_view();
                    pack_t::pack(current, *block.kernel,
                                 core::span<const index_t>(message.send_nodes.data(),
                                                           message.send_nodes.size()),
                                 core::span<core::real_t>(payload, payload_words));
                }
                transport_->isend(message.neighbor_rank, message.send_buf.data(),
                                  message.send_buf.size() * sizeof(core::real_t), message.tag);
                transport_->irecv(message.neighbor_rank, message.recv_buf.data(),
                                  message.recv_buf.size() * sizeof(core::real_t), message.tag);
            }
            transport_->wait_all();

            for (auto &message : messages_)
            {
                const std::size_t payload_words = message.recv_buf.size() - header_words;
                const HaloMessageHeader expected =
                    HaloTagCodec::make_header(message.tag_key, message.neighbor_block,
                                              block_ids_[message.local_block], payload_words);
                const HaloMessageHeader received = HaloTagCodec::read_wire_header(
                    message.recv_buf.data(), message.recv_buf.size(), "MomentMpiHalo");
                HaloTagCodec::validate_wire_payload(expected, received, message.recv_buf.size(),
                                                    "MomentMpiHalo");

                const core::real_t *payload = message.recv_buf.data() + header_words;
                if (device != nullptr)
                {
                    device->unpack_block_halo(
                        static_cast<int>(message.local_block), message.recv_nodes.data(),
                        static_cast<index_t>(message.recv_nodes.size()), payload);
                }
                else
                {
                    block_t &block = *blocks[message.local_block];
                    auto current = block.current_view();
                    pack_t::unpack(current, *block.kernel,
                                   core::span<const index_t>(message.recv_nodes.data(),
                                                             message.recv_nodes.size()),
                                   core::span<const core::real_t>(payload, payload_words));
                }
            }

            for (const auto &copy : local_copies_)
            {
                if (device != nullptr)
                {
                    device->pack_block_halo(
                        static_cast<int>(copy.source_block), copy.send_nodes.data(),
                        static_cast<index_t>(copy.send_nodes.size()), local_buf_.data());
                    device->unpack_block_halo(
                        static_cast<int>(copy.destination_block), copy.recv_nodes.data(),
                        static_cast<index_t>(copy.recv_nodes.size()), local_buf_.data());
                }
                else
                {
                    block_t &source = *blocks[copy.source_block];
                    block_t &destination = *blocks[copy.destination_block];
                    auto source_view = source.current_view();
                    pack_t::pack(
                        source_view, *source.kernel,
                        core::span<const index_t>(copy.send_nodes.data(), copy.send_nodes.size()),
                        core::span<core::real_t>(local_buf_.data(),
                                                 copy.send_nodes.size() * payload_size));
                    auto destination_view = destination.current_view();
                    pack_t::unpack(
                        destination_view, *destination.kernel,
                        core::span<const index_t>(copy.recv_nodes.data(), copy.recv_nodes.size()),
                        core::span<const core::real_t>(local_buf_.data(),
                                                       copy.recv_nodes.size() * payload_size));
                }
            }
        }

        void reduce_force(domain::ForceAccumulator<dim> &force) override
        {
            if (!allreduce_)
                throw std::logic_error("MomentMpiHalo: force reduction before init");
            force.reduce_packed(allreduce_);
        }

        std::size_t message_count() const
        {
            return messages_.size();
        }
        std::size_t local_copy_count() const
        {
            return local_copies_.size();
        }
        std::size_t deduplicated_directions() const
        {
            return deduplicated_directions_;
        }
        std::size_t skipped_self_halos() const
        {
            return skipped_self_halos_;
        }
        std::vector<int> message_tags() const
        {
            std::vector<int> tags;
            tags.reserve(messages_.size());
            for (const auto &message : messages_)
                tags.push_back(message.tag);
            return tags;
        }

      private:
        struct Message
        {
            std::size_t local_block = 0;
            int neighbor_rank = -1;
            block_id_t neighbor_block;
            int tag = 0;
            HaloTagKey tag_key;
            HaloMessageHeader header;
            std::vector<index_t> send_nodes;
            std::vector<index_t> recv_nodes;
            std::vector<core::real_t> send_buf;
            std::vector<core::real_t> recv_buf;
        };

        std::unordered_map<block_id_t, std::size_t> validate_blocks(
            const std::vector<block_t *> &blocks, const std::vector<MpiBlockInfo> &infos)
        {
            if (blocks.size() != infos.size())
                ASSERT_ENSURE(false, ConfigValidationFailed, "MomentMpiHalo",
                              "local block count (" + std::to_string(blocks.size()) +
                                  ") disagrees with halo metadata count (" +
                                  std::to_string(infos.size()) + ")");
            std::unordered_map<block_id_t, std::size_t> id_to_local;
            block_ids_.reserve(blocks.size());
            for (std::size_t local_index = 0; local_index < blocks.size(); ++local_index)
            {
                const block_t *block = blocks[local_index];
                if (block == nullptr)
                    ASSERT_ENSURE(false, ConfigValidationFailed, "MomentMpiHalo",
                                  "null local block");
                const block_id_t block_identity =
                    block_id_t::from_index(block->domain().block_id());
                if (block->domain().block_id() != infos[local_index].block.block_id())
                    ASSERT_ENSURE(false, ConfigValidationFailed, "MomentMpiHalo",
                                  "block " + std::to_string(block_identity.value()) +
                                      " does not match halo metadata block " +
                                      std::to_string(infos[local_index].block.block_id()));
                if (id_to_local.count(block_identity) != 0)
                    ASSERT_ENSURE(false, ConfigValidationFailed, "MomentMpiHalo",
                                  "duplicate local block id " +
                                      std::to_string(block_identity.value()));
                validate_uniform_resolution(infos[local_index]);
                id_to_local.emplace(block_identity, local_index);
                block_ids_.push_back(block_identity);
            }
            return id_to_local;
        }

        static void validate_uniform_resolution(const MpiBlockInfo &info)
        {
            auto check_halo = [&](const auto &entry)
            {
                const MpiBlockInfo::DirectionalHalo &halo = entry.second;
                ASSERT_ENSURE(halo.resolution_ratio == 1 && halo.resolution_denom == 1,
                              ConfigValidationFailed, "MomentMpiHalo",
                              "block " + std::to_string(info.block.block_id()) + " direction " +
                                  std::to_string(entry.first) + " declares resolution ratio " +
                                  std::to_string(halo.resolution_ratio) + ":" +
                                  std::to_string(halo.resolution_denom) +
                                  "; only 1:1 uniform refinement is supported");
            };
            for (const auto &entry : info.communication_halos)
                check_halo(entry);
            for (const auto &entry : info.local_halos)
                check_halo(entry);
        }

        void plan_cross_rank_messages(const std::vector<MpiBlockInfo> &infos)
        {
            const std::size_t header_words = HaloTagCodec::wire_header_words();
            for (std::size_t local_index = 0; local_index < blocks_.size(); ++local_index)
            {
                const block_t &block = *blocks_[local_index];
                const MpiBlockInfo &info = infos[local_index];
                for (const auto &entry : sorted_halos(info.communication_halos))
                {
                    const int direction = entry.first;
                    const MpiBlockInfo::DirectionalHalo &halo = *entry.second;
                    if (halo.neighbor_rank < 0)
                        continue;
                    const block_id_t local_identity = block_ids_[local_index];
                    if (halo.neighbor_block == local_identity)
                    {
                        ++skipped_self_halos_;
                        continue;
                    }
                    validate_halo_nodes(block.domain(), block.domain(), halo.send_nodes,
                                        halo.recv_nodes, local_identity, local_identity,
                                        halo.neighbor_block, direction);
                    if (halo.send_nodes.empty())
                        continue;
                    if (duplicate_message(messages_, local_index, halo))
                    {
                        ++deduplicated_directions_;
                        continue;
                    }

                    core::LatticeIndex flow = lattice_offset(info.lattice_tag, direction);
                    if (block.domain().halo_x() <= 0)
                        flow.x = 0;
                    if (block.domain().halo_y() <= 0)
                        flow.y = 0;
                    if (block.domain().halo_z() <= 0)
                        flow.z = 0;

                    Message message;
                    message.local_block = local_index;
                    message.neighbor_rank = halo.neighbor_rank;
                    message.neighbor_block = halo.neighbor_block;
                    message.tag_key =
                        HaloTagCodec::make_key(block_ids_[local_index], message.neighbor_block,
                                               flow, HaloAxisMask::ActiveOnly);
                    message.send_nodes = halo.send_nodes;
                    message.recv_nodes = halo.recv_nodes;
                    const std::size_t payload_words = halo.send_nodes.size() * payload_size;
                    message.send_buf.assign(header_words + payload_words, core::real_t(0));
                    message.recv_buf.assign(header_words + payload_words, core::real_t(0));
                    message.header =
                        HaloTagCodec::make_header(message.tag_key, block_ids_[local_index],
                                                  message.neighbor_block, payload_words);
                    HaloTagCodec::validate_payload(message.header, payload_words, "MomentMpiHalo");
                    HaloTagCodec::validate_payload(
                        message.header, message.recv_buf.size() - header_words, "MomentMpiHalo");
                    messages_.push_back(std::move(message));
                }
            }
        }

        void plan_local_copies(const std::vector<MpiBlockInfo> &infos,
                               const std::unordered_map<block_id_t, std::size_t> &id_to_local,
                               std::size_t &max_local_chunk)
        {
            for (std::size_t local_index = 0; local_index < blocks_.size(); ++local_index)
            {
                const block_t &block = *blocks_[local_index];
                const MpiBlockInfo &info = infos[local_index];
                for (const auto &entry : sorted_halos(info.local_halos))
                {
                    const int direction = entry.first;
                    const MpiBlockInfo::DirectionalHalo &halo = *entry.second;
                    if (halo.neighbor_block == block_ids_[local_index])
                    {
                        ++skipped_self_halos_;
                        continue;
                    }
                    const auto source_it = id_to_local.find(halo.neighbor_block);
                    if (source_it == id_to_local.end())
                        ASSERT_ENSURE(
                            false, ConfigValidationFailed, "MomentMpiHalo",
                            "local halo of block " + std::to_string(block.domain().block_id()) +
                                " points at block " + std::to_string(halo.neighbor_block.value()) +
                                " which this rank does not own");
                    const std::size_t source_index = source_it->second;
                    const MpiBlockInfo &source_info = infos[source_index];
                    const auto *reverse = source_info.find_reverse_local_halo(
                        info.lattice_tag, block_ids_[local_index], direction);
                    if (reverse == nullptr)
                        ASSERT_ENSURE(false, ConfigValidationFailed, "MomentMpiHalo",
                                      "local halo of block " +
                                          std::to_string(block.domain().block_id()) +
                                          " direction " + std::to_string(direction) +
                                          " has no mirrored direction on block " +
                                          std::to_string(halo.neighbor_block.value()));
                    validate_halo_nodes(blocks_[source_index]->domain(), block.domain(),
                                        reverse->send_nodes, halo.recv_nodes,
                                        block_ids_[source_index], block_ids_[local_index],
                                        halo.neighbor_block, direction);
                    if (halo.recv_nodes.empty())
                        continue;
                    if (duplicate_local_copy(local_copies_, source_index, local_index,
                                             reverse->send_nodes, halo.recv_nodes))
                    {
                        ++deduplicated_directions_;
                        continue;
                    }
                    LocalCopy copy;
                    copy.source_block = source_index;
                    copy.destination_block = local_index;
                    copy.send_nodes = reverse->send_nodes;
                    copy.recv_nodes = halo.recv_nodes;
                    max_local_chunk =
                        std::max(max_local_chunk, copy.send_nodes.size() * payload_size);
                    local_copies_.push_back(std::move(copy));
                }
            }
        }

        std::vector<HaloKeySetDigest> plan_message_tags()
        {
            std::map<int, std::vector<std::size_t>> by_rank;
            for (std::size_t index = 0; index < messages_.size(); ++index)
                by_rank[messages_[index].neighbor_rank].push_back(index);

            std::vector<HaloKeySetDigest> digests;
            digests.reserve(by_rank.size());
            for (const auto &[rank, indices] : by_rank)
            {
                std::vector<HaloTagKey> keys;
                keys.reserve(indices.size());
                for (const std::size_t index : indices)
                    keys.push_back(messages_[index].tag_key);
                const std::uint64_t digest = HaloTagCodec::key_set_digest(keys);
                digests.push_back(HaloKeySetDigest{rank, keys.size(), digest});
                std::vector<int> tags;
                try
                {
                    tags = HaloTagCodec::assign_tags(keys, transport_->tag_upper_bound());
                }
                catch (const ConfigValidationFailed &error)
                {
                    throw ConfigValidationFailed(
                        "MomentMpiHalo", "peer rank " + std::to_string(rank) + ": " + error.what());
                }
                for (std::size_t i = 0; i < indices.size(); ++i)
                    messages_[indices[i]].tag = tags[i];
            }
            return digests;
        }

        struct LocalCopy
        {
            std::size_t source_block = 0;
            std::size_t destination_block = 0;
            std::vector<index_t> send_nodes;
            std::vector<index_t> recv_nodes;
        };

        using HaloTable = std::unordered_map<int, MpiBlockInfo::DirectionalHalo>;

        static std::vector<std::pair<int, const MpiBlockInfo::DirectionalHalo *>> sorted_halos(
            const HaloTable &halos)
        {
            std::vector<std::pair<int, const MpiBlockInfo::DirectionalHalo *>> ordered;
            ordered.reserve(halos.size());
            for (const auto &[direction, halo] : halos)
                ordered.emplace_back(direction, &halo);
            std::sort(ordered.begin(), ordered.end(),
                      [](const auto &lhs, const auto &rhs) { return lhs.first < rhs.first; });
            return ordered;
        }

        static void validate_halo_nodes(const domain::BlockDomain &send_block,
                                        const domain::BlockDomain &recv_block,
                                        const std::vector<index_t> &send_nodes,
                                        const std::vector<index_t> &recv_nodes,
                                        block_id_t send_block_id, block_id_t recv_block_id,
                                        block_id_t neighbor_block, int direction)
        {
            if (send_nodes.size() != recv_nodes.size())
                ASSERT_ENSURE(false, ConfigValidationFailed, "MomentMpiHalo",
                              "block " + std::to_string(recv_block_id.value()) + " direction " +
                                  std::to_string(direction) + " to block " +
                                  std::to_string(neighbor_block.value()) + " has " +
                                  std::to_string(send_nodes.size()) + " send nodes but " +
                                  std::to_string(recv_nodes.size()) + " receive nodes");
            for (const index_t node : send_nodes)
                if (node >= send_block.total_nodes())
                    ASSERT_ENSURE(false, ConfigValidationFailed, "MomentMpiHalo",
                                  "send node " + std::to_string(node) + " is outside block " +
                                      std::to_string(send_block_id.value()));
            for (const index_t node : recv_nodes)
                if (node >= recv_block.total_nodes())
                    ASSERT_ENSURE(false, ConfigValidationFailed, "MomentMpiHalo",
                                  "receive node " + std::to_string(node) + " is outside block " +
                                      std::to_string(recv_block_id.value()));
        }

        static bool duplicate_message(const std::vector<Message> &messages, std::size_t local_block,
                                      const MpiBlockInfo::DirectionalHalo &halo)
        {
            for (const auto &message : messages)
                if (message.local_block == local_block &&
                    message.neighbor_block == halo.neighbor_block &&
                    message.neighbor_rank == halo.neighbor_rank &&
                    message.send_nodes == halo.send_nodes && message.recv_nodes == halo.recv_nodes)
                    return true;
            return false;
        }

        static bool duplicate_local_copy(const std::vector<LocalCopy> &copies,
                                         std::size_t source_block, std::size_t destination_block,
                                         const std::vector<index_t> &send_nodes,
                                         const std::vector<index_t> &recv_nodes)
        {
            for (const auto &copy : copies)
                if (copy.source_block == source_block &&
                    copy.destination_block == destination_block && copy.send_nodes == send_nodes &&
                    copy.recv_nodes == recv_nodes)
                    return true;
            return false;
        }

        bool initialized_ = false;
        std::vector<block_t *> blocks_;
        std::vector<block_id_t> block_ids_;
        std::vector<Message> messages_;
        std::vector<LocalCopy> local_copies_;
        std::vector<core::real_t> local_buf_;
        std::unique_ptr<IHaloTransport> transport_;
        std::function<void(core::real_t *, std::size_t)> allreduce_;
        std::size_t deduplicated_directions_ = 0;
        std::size_t skipped_self_halos_ = 0;
    };

} // namespace opencal::communication
