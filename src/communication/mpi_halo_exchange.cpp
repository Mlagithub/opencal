// ============================================================================
//  mpi_halo_exchange.cpp — CPU halo exchange implementation
// ============================================================================

#include <OpenCAL/communication/mpi_halo_exchange.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/halo_tag_codec.hpp>
#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/domain/block_id.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/io/logger.hpp>

#include <algorithm>
#include <cstring>
#include <map>
#include <unordered_map>

namespace opencal::communication
{
    namespace
    {
        void validate_uniform_resolution(const std::vector<MpiBlockInfo> &blocks)
        {
            for (const auto &block_domain : blocks)
            {
                auto validate_ratio = [&](const auto &entry)
                {
                    const auto &halo = entry.second;
                    ASSERT_ENSURE(halo.resolution_ratio == 1 && halo.resolution_denom == 1,
                                  ConfigValidationFailed, "HaloExchange",
                                  "block " + std::to_string(block_domain.block_id()) +
                                      " direction " + std::to_string(entry.first) +
                                      " declares resolution ratio " +
                                      std::to_string(halo.resolution_ratio) + ":" +
                                      std::to_string(halo.resolution_denom) +
                                      "; only 1:1 uniform refinement is supported");
                };
                for (const auto &entry : block_domain.communication_halos)
                    validate_ratio(entry);
                for (const auto &entry : block_domain.local_halos)
                    validate_ratio(entry);
            }
        }
    } // namespace

    // ============================================================================
    //  init
    // ============================================================================

    // NOLINTBEGIN(readability-function-size)
    void MpiHaloExchange::init(pipeline::LocalDomain domain, SimulationAssembly &sim,
                               std::unique_ptr<IHaloTransport> transport,
                               std::unique_ptr<IHaloPackStrategy> pack_strategy)
    {
        initialized_ = false;
        current_parity_ = 0;
        domain_ = std::move(domain);
        sim_ = &sim;
        transport_ = std::move(transport);

        buffers_.clear();
        local_halos_.clear();
        local_buf_.clear();
        block_codecs_.clear();

        std::vector<HaloKeySetDigest> digests;
        std::string local_error;
        try
        {
            ASSERT_ENSURE(pack_strategy != nullptr, ConfigValidationFailed, "HaloExchange",
                          "a halo pack strategy is required");
            ASSERT_ENSURE(transport_ != nullptr, ConfigValidationFailed, "HaloExchange",
                          "a halo transport is required");

            // 每块一组 codec。codec 持有分布视图的引用，视图的存储在整个装配生命周期
            // 内稳定，所以只在装配期建一次。
            block_codecs_.reserve(sim_->blocks.size());
            for (auto &block_domain : sim_->blocks)
            {
                std::vector<std::unique_ptr<IHaloCodec>> codecs;
                codecs.reserve(block_domain.distributions.size());
                for (auto &dist : block_domain.distributions)
                    codecs.push_back(pack_strategy->make_codec(dist));
                block_codecs_.push_back(std::move(codecs));
            }

            // 块的顺序必须与分解元数据一致，否则 codec 会被绑到错误的块上。
            ASSERT_ENSURE(domain_.blocks.size() == sim_->blocks.size(), InvalidArgument,
                          "HaloExchange", "local block count and assembly block count disagree");
            std::unordered_map<domain::BlockId, std::size_t, domain::BlockIdHash> id_to_local;
            for (std::size_t i = 0; i < sim_->blocks.size(); ++i)
            {
                ASSERT_ENSURE(domain_.blocks[i].block_id() == sim_->blocks[i].block_id(),
                              InvalidArgument, "HaloExchange",
                              "local block order disagrees with the decomposition");
                id_to_local.emplace(domain::BlockId::from_index(sim_->blocks[i].block_id()), i);
            }

            // 当前只支持等尺度块分解；任何非 1:1 的 AMR 分辨率比例在装配期显式拒绝。
            validate_uniform_resolution(domain_.blocks);

            // 跨 rank 方向：一个 HaloBuffer 一条消息，打包/解包都用本块的 codec。
            //
            // Tag scheme: must be symmetric — both sides of the exchange compute
            // the same tag.  Keys identify the unordered block pair and full face
            // signature; tags are assigned per peer rank from the complete sorted key
            // set so local map iteration order cannot change the mapping.
            for (std::size_t local_block_index = 0; local_block_index < domain_.blocks.size();
                 ++local_block_index)
            {
                auto &block_domain = domain_.blocks[local_block_index];
                core::Index total_epn = 0;
                for (auto &codec : block_codecs_[local_block_index])
                    total_epn += codec->payload_size();

                for (auto &[dir, halo] : block_domain.communication_halos)
                {
                    if (halo.neighbor_rank < 0)
                        continue; // domain boundary
                    if (halo.neighbor_block.value() == block_domain.block_id())
                        continue; // self-wrapping periodic halo

                    core::Index n_send = static_cast<core::Index>(halo.send_nodes.size());
                    core::Index n_recv = static_cast<core::Index>(halo.recv_nodes.size());

                    // Distribution halos exchange one message per direction entry, so
                    // the full signed flow separates mirrored or diagonal directions
                    // that share a block pair.
                    ASSERT_ENSURE(n_send == n_recv, ConfigValidationFailed, "HaloExchange",
                                  "halo send and receive node counts disagree for direction " +
                                      std::to_string(dir) + " of block " +
                                      std::to_string(block_domain.block_id()));
                    for (const core::Index node : halo.send_nodes)
                        ASSERT_ENSURE(node < block_domain.block.total_nodes(),
                                      ConfigValidationFailed, "HaloExchange",
                                      "send node " + std::to_string(node) + " is outside block " +
                                          std::to_string(block_domain.block_id()));
                    for (const core::Index node : halo.recv_nodes)
                        ASSERT_ENSURE(node < block_domain.block.total_nodes(),
                                      ConfigValidationFailed, "HaloExchange",
                                      "receive node " + std::to_string(node) +
                                          " is outside block " +
                                          std::to_string(block_domain.block_id()));
                    const std::size_t header_words = HaloTagCodec::wire_header_words();
                    const std::size_t payload_words = n_send * total_epn;
                    HaloBuffer buf;
                    buf.neighbor_rank = halo.neighbor_rank;
                    buf.direction = dir;
                    buf.block = local_block_index;
                    buf.block_info = &block_domain; // stable pointer into domain_
                    buf.halo = &halo; // stable pointer into block_domain.communication_halos
                    const core::LatticeIndex flow = lattice_offset(block_domain.lattice_tag, dir);
                    buf.tag_key =
                        HaloTagCodec::make_key(domain::BlockId::from_index(block_domain.block_id()),
                                               halo.neighbor_block, flow, HaloAxisMask::All);
                    buf.send_buf.assign(header_words + payload_words, core::real_t(0));
                    buf.recv_buf.assign(header_words + payload_words, core::real_t(0));
                    buf.header = HaloTagCodec::make_header(
                        buf.tag_key, domain::BlockId::from_index(block_domain.block_id()),
                        halo.neighbor_block, payload_words);
                    HaloTagCodec::validate_payload(buf.header, payload_words, "HaloExchange");

                    buffers_.push_back(std::move(buf));
                }
            }

            std::map<int, std::vector<std::size_t>> by_rank;
            for (std::size_t i = 0; i < buffers_.size(); ++i)
                by_rank[buffers_[i].neighbor_rank].push_back(i);
            digests.reserve(by_rank.size());
            for (const auto &[rank, indices] : by_rank)
            {
                std::vector<HaloTagKey> keys;
                keys.reserve(indices.size());
                for (const std::size_t index : indices)
                    keys.push_back(buffers_[index].tag_key);
                digests.push_back(
                    HaloKeySetDigest{rank, keys.size(), HaloTagCodec::key_set_digest(keys)});
                std::vector<int> tags;
                try
                {
                    tags = HaloTagCodec::assign_tags(keys, transport_->tag_upper_bound());
                }
                catch (const ConfigValidationFailed &error)
                {
                    ASSERT_ENSURE(false, ConfigValidationFailed, "HaloExchange",
                                  "peer rank " + std::to_string(rank) + ": " + error.what());
                }
                for (std::size_t i = 0; i < indices.size(); ++i)
                    buffers_[indices[i]].tag = tags[i];
            }

            // 同 rank 邻居：没有消息要发，等 MPI 收完之后在内存里直接搬。
            for (std::size_t local_block_index = 0; local_block_index < domain_.blocks.size();
                 ++local_block_index)
            {
                const auto &block_domain = domain_.blocks[local_block_index];
                for (const auto &[dir, halo] : block_domain.local_halos)
                {
                    if (halo.neighbor_block.value() == block_domain.block_id())
                        continue; // self-wrapping periodic halo
                    auto destination_it = id_to_local.find(halo.neighbor_block);
                    ASSERT_ENSURE(destination_it != id_to_local.end(), InvalidArgument,
                                  "HaloExchange",
                                  "local halo points at a block this rank does not own");
                    const std::size_t source_index = destination_it->second;
                    const auto &source_block = domain_.blocks[source_index];
                    const auto *reverse_halo = source_block.find_reverse_local_halo(
                        block_domain.lattice_tag,
                        domain::BlockId::from_index(block_domain.block_id()), dir);
                    ASSERT_ENSURE(reverse_halo != nullptr, InvalidArgument, "HaloExchange",
                                  "local halo has no mirrored direction on the neighbour");
                    ASSERT_ENSURE(
                        reverse_halo->send_nodes.size() == halo.recv_nodes.size(),
                        ConfigValidationFailed, "HaloExchange",
                        "local halo send and receive node counts disagree for direction " +
                            std::to_string(dir) + " of block " +
                            std::to_string(block_domain.block_id()));
                    const auto &source_codecs = block_codecs_[source_index];
                    const auto &destination_codecs = block_codecs_[local_block_index];
                    ASSERT_ENSURE(source_codecs.size() == destination_codecs.size(),
                                  ConfigValidationFailed, "HaloExchange",
                                  "neighbouring blocks " + std::to_string(source_block.block_id()) +
                                      " and " + std::to_string(block_domain.block_id()) +
                                      " have different distribution counts");
                    for (std::size_t codec_index = 0; codec_index < source_codecs.size();
                         ++codec_index)
                        ASSERT_ENSURE(source_codecs[codec_index]->payload_size() ==
                                          destination_codecs[codec_index]->payload_size(),
                                      ConfigValidationFailed, "HaloExchange",
                                      "neighbouring blocks disagree on the halo payload size");
                    for (const core::Index node : reverse_halo->send_nodes)
                        ASSERT_ENSURE(node < source_block.block.total_nodes(),
                                      ConfigValidationFailed, "HaloExchange",
                                      "local send node " + std::to_string(node) +
                                          " is outside block " +
                                          std::to_string(source_block.block_id()));
                    for (const core::Index node : halo.recv_nodes)
                        ASSERT_ENSURE(node < block_domain.block.total_nodes(),
                                      ConfigValidationFailed, "HaloExchange",
                                      "local receive node " + std::to_string(node) +
                                          " is outside block " +
                                          std::to_string(block_domain.block_id()));

                    LocalHalo lh;
                    lh.source_block = source_index;
                    lh.destination_block = local_block_index;
                    lh.send_nodes = &reverse_halo->send_nodes;
                    lh.recv_nodes = &halo.recv_nodes;
                    local_halos_.push_back(lh);
                }
            }
        }
        catch (const std::exception &error)
        {
            local_error = error.what();
        }

        if (MpiGuard::instance().enabled())
        {
            const bool all_ok = global_land(local_error.empty());
            if (!all_ok)
                throw ConfigValidationFailed(
                    "HaloExchange",
                    local_error.empty() ? "halo plan rejected on another rank" : local_error);
        }
        else if (!local_error.empty())
        {
            throw ConfigValidationFailed("HaloExchange", local_error);
        }

        verify_halo_key_symmetry(digests);
        initialized_ = true;
        OPENCAL_DEBUG("MpiHaloExchange: ", buffers_.size(), " cross-rank halo buffer(s), ",
                      local_halos_.size(), " same-rank copy pair(s), ", block_codecs_.size(),
                      " block(s)");
    }
    // NOLINTEND(readability-function-size)

    // ============================================================================
    //  begin — pack + initiate async transfers
    // ============================================================================

    void MpiHaloExchange::begin(int parity)
    {
        if (!initialized_)
            return;
        current_parity_ = parity;

        const std::size_t header_words = HaloTagCodec::wire_header_words();
        for (auto &buf : buffers_)
        {
            // Direct pointer access — no O(N^2) search.
            ASSERT_ENSURE(buf.halo && buf.block_info, InvalidArgument, "HaloBuffer",
                          "HaloBuffer not fully initialised");
            ASSERT_ENSURE(buf.block < block_codecs_.size(), InvalidArgument, "HaloBuffer",
                          "halo buffer points at an unknown local block");
            auto &codecs = block_codecs_[buf.block];
            if (codecs.empty())
                continue;

            const std::size_t payload_words = buf.send_buf.size() - header_words;
            const HaloMessageHeader expected = HaloTagCodec::make_header(
                buf.tag_key, domain::BlockId::from_index(buf.block_info->block.block_id()),
                buf.halo->neighbor_block, payload_words);
            HaloTagCodec::validate_header(expected, buf.header, "HaloExchange");
            HaloTagCodec::validate_payload(buf.header, payload_words, "HaloExchange");
            HaloTagCodec::validate_payload(buf.header, buf.recv_buf.size() - header_words,
                                           "HaloExchange");
            HaloTagCodec::write_wire_header(buf.send_buf.data(), buf.send_buf.size(), expected);

            // Pack all distributions sequentially into the payload region after the
            // wire header.  Pointer arithmetic is guarded by send_buf size.
            core::real_t *ptr = buf.send_buf.data() + header_words;
            core::real_t *const buf_end = buf.send_buf.data() + buf.send_buf.size();
            for (auto &codec : codecs)
            {
                core::Index epn = codec->payload_size();
                core::Index chunk = buf.halo->send_nodes.size() * epn;
                // Safety: guard against distribution-list changes since init()
                ASSERT_ENSURE(ptr + chunk <= buf_end, Overflow,
                              "HaloExchange: send buffer overflow — distributions changed?");
                codec->pack(core::span<const core::Index>(buf.halo->send_nodes.data(),
                                                          buf.halo->send_nodes.size()),
                            ptr, parity);
                ptr += chunk;
            }

            // Initiate MPI transfers
            std::size_t send_bytes = buf.send_buf.size() * sizeof(core::real_t);
            std::size_t recv_bytes = buf.recv_buf.size() * sizeof(core::real_t);
            transport_->isend(buf.neighbor_rank, buf.send_buf.data(), send_bytes, buf.tag);
            transport_->irecv(buf.neighbor_rank, buf.recv_buf.data(), recv_bytes, buf.tag);
        }
    }

    // ============================================================================
    //  end — wait + unpack
    // ============================================================================

    void MpiHaloExchange::end()
    {
        if (!initialized_)
            return;

        // 1. Wait for all transfers to complete
        transport_->wait_all();

        // 2. Unpack all distributions from each buffer into ghost layers
        const std::size_t header_words = HaloTagCodec::wire_header_words();
        for (auto &buf : buffers_)
        {
            ASSERT_ENSURE(buf.halo && buf.block_info, InvalidArgument, "HaloBuffer",
                          "HaloBuffer not fully initialised");
            ASSERT_ENSURE(buf.block < block_codecs_.size(), InvalidArgument, "HaloBuffer",
                          "halo buffer points at an unknown local block");
            auto &codecs = block_codecs_[buf.block];
            if (codecs.empty())
                continue;

            const std::size_t payload_words = buf.recv_buf.size() - header_words;
            const HaloMessageHeader expected = HaloTagCodec::make_header(
                buf.tag_key, buf.halo->neighbor_block,
                domain::BlockId::from_index(buf.block_info->block.block_id()), payload_words);
            const HaloMessageHeader received = HaloTagCodec::read_wire_header(
                buf.recv_buf.data(), buf.recv_buf.size(), "HaloExchange");
            HaloTagCodec::validate_wire_payload(expected, received, buf.recv_buf.size(),
                                                "HaloExchange");

            const core::real_t *ptr = buf.recv_buf.data() + header_words;
            const core::real_t *const buf_end = buf.recv_buf.data() + buf.recv_buf.size();
            for (auto &codec : codecs)
            {
                core::Index epn = codec->payload_size();
                core::Index chunk = buf.halo->recv_nodes.size() * epn;
                ASSERT_ENSURE(ptr + chunk <= buf_end, Overflow,
                              "HaloExchange: recv buffer overflow — distributions changed?");
                codec->unpack(core::span<const core::Index>(buf.halo->recv_nodes.data(),
                                                            buf.halo->recv_nodes.size()),
                              ptr, current_parity_);
                ptr += chunk;
            }
        }

        // 3. 同 rank 的邻居没有消息可等：从源块内侧面直接搬进目标块 ghost 层，
        //    与跨 rank 路径用同一组 codec，两条路径的语义逐字一致。
        for (const auto &lh : local_halos_)
        {
            auto &source_codecs = block_codecs_[lh.source_block];
            auto &destination_codecs = block_codecs_[lh.destination_block];
            ASSERT_ENSURE(source_codecs.size() == destination_codecs.size(), InvalidArgument,
                          "HaloExchange", "neighbouring blocks have different distribution counts");
            for (std::size_t di = 0; di < destination_codecs.size(); ++di)
            {
                auto &source_codec = source_codecs[di];
                auto &destination_codec = destination_codecs[di];
                core::Index payload_nodes = destination_codec->payload_size();
                ASSERT_ENSURE(source_codec->payload_size() == payload_nodes, InvalidArgument,
                              "HaloExchange",
                              "neighbouring blocks disagree on the halo payload size");
                const std::size_t chunk =
                    lh.send_nodes->size() * static_cast<std::size_t>(payload_nodes);
                if (local_buf_.size() < chunk)
                    local_buf_.resize(chunk);
                source_codec->pack(
                    core::span<const core::Index>(lh.send_nodes->data(), lh.send_nodes->size()),
                    local_buf_.data(), current_parity_);
                destination_codec->unpack(
                    core::span<const core::Index>(lh.recv_nodes->data(), lh.recv_nodes->size()),
                    local_buf_.data(), current_parity_);
            }
        }
    }

} // namespace opencal::communication
