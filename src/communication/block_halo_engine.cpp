// ============================================================================
//  block_halo_engine.cpp — shared halo exchange engine implementation
// ============================================================================

#include <OpenCAL/communication/block_halo_engine.hpp>

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/domain/block_id.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace opencal::communication
{
    BlockHaloEngine::~BlockHaloEngine()
    {
        reset();
    }

    void BlockHaloEngine::reset()
    {
        release_device_buffers();
        messages_.clear();
        local_buffers_.clear();
        plan_ = BlockHaloPlan{};
        codecs_.clear();
        transport_.reset();
        digests_.clear();
        context_.clear();
        current_parity_ = 0;
        initialized_ = false;
        device_transfer_used_ = false;
        message_bytes_ = 0;
        payload_bytes_ = 0;
    }

    void BlockHaloEngine::init(BlockHaloPlan plan, std::unique_ptr<IHaloTransport> transport,
                               std::vector<std::vector<std::unique_ptr<IHaloCodec>>> codecs,
                               const char *context)
    {
        reset();
        context_ = context != nullptr ? context : "BlockHaloEngine";
        plan_ = std::move(plan);
        transport_ = std::move(transport);
        codecs_ = std::move(codecs);

        ASSERT_ENSURE(transport_ != nullptr, ConfigValidationFailed, context_.c_str(),
                      "a halo transport is required");
        ASSERT_ENSURE(codecs_.size() == plan_.local_block_count(), ConfigValidationFailed,
                      context_.c_str(), "codec count does not match the halo plan block count");

        for (const BlockHaloPatch &patch : plan_.local_copy_patches())
        {
            ASSERT_ENSURE(patch.source_block < codecs_.size() &&
                              patch.destination_block < codecs_.size(),
                          ConfigValidationFailed, context_.c_str(),
                          "local copy patch references an unknown local block");
            const auto &source_codecs = codecs_[patch.source_block];
            const auto &destination_codecs = codecs_[patch.destination_block];
            ASSERT_ENSURE(source_codecs.size() == destination_codecs.size(), ConfigValidationFailed,
                          context_.c_str(),
                          "neighbouring blocks have different distribution counts");
            for (std::size_t codec_index = 0; codec_index < source_codecs.size(); ++codec_index)
                ASSERT_ENSURE(source_codecs[codec_index]->payload_size() ==
                                  destination_codecs[codec_index]->payload_size(),
                              ConfigValidationFailed, context_.c_str(),
                              "neighbouring blocks disagree on the halo payload size");
        }

        const std::size_t header_words = HaloTagCodec::wire_header_words();
        for (const BlockHaloPatch &patch : plan_.cross_rank_patches())
        {
            ASSERT_ENSURE(patch.destination_block < codecs_.size(), ConfigValidationFailed,
                          context_.c_str(), "cross-rank patch references an unknown local block");
            Message message;
            message.local_block = patch.destination_block;
            message.neighbor_rank = patch.neighbor_rank;
            message.neighbor_block = patch.neighbor_block;
            message.send_nodes = patch.source_nodes;
            message.recv_nodes = patch.destination_nodes;
            ASSERT_ENSURE(message.send_nodes.size() == message.recv_nodes.size(),
                          ConfigValidationFailed, context_.c_str(),
                          "halo patch send and receive node counts disagree");

            core::Index total_elements_per_node = 0;
            for (const auto &codec : codecs_[message.local_block])
                total_elements_per_node += codec->payload_size();
            ASSERT_ENSURE(
                message.send_nodes.size() <=
                    static_cast<std::size_t>(std::numeric_limits<core::Index>::max()) /
                        static_cast<std::size_t>(std::max<core::Index>(total_elements_per_node, 1)),
                Overflow, "halo payload size overflows the index type");
            const std::size_t payload_words =
                message.send_nodes.size() * static_cast<std::size_t>(total_elements_per_node);
            const domain::BlockId local_id = plan_.local_block_ids()[message.local_block];
            message.tag_key = HaloTagCodec::make_key(local_id, message.neighbor_block, patch.flow,
                                                     HaloAxisMask::ActiveOnly);
            message.send_buf.assign(header_words + payload_words, core::real_t(0));
            message.recv_buf.assign(header_words + payload_words, core::real_t(0));
            message.header = HaloTagCodec::make_header(message.tag_key, local_id,
                                                       message.neighbor_block, payload_words);
            HaloTagCodec::validate_payload(message.header, payload_words, context_.c_str());
            HaloTagCodec::validate_payload(message.header, message.recv_buf.size() - header_words,
                                           context_.c_str());
            message_bytes_ += message.send_buf.size() * sizeof(core::real_t);
            payload_bytes_ += payload_words * sizeof(core::real_t);
            messages_.push_back(std::move(message));
        }

        std::map<int, std::vector<std::size_t>> by_rank;
        for (std::size_t index = 0; index < messages_.size(); ++index)
            by_rank[messages_[index].neighbor_rank].push_back(index);
        digests_.reserve(by_rank.size());
        for (const auto &[rank, indices] : by_rank)
        {
            std::vector<HaloTagKey> keys;
            keys.reserve(indices.size());
            for (const std::size_t index : indices)
                keys.push_back(messages_[index].tag_key);
            digests_.push_back(
                HaloKeySetDigest{rank, keys.size(), HaloTagCodec::key_set_digest(keys)});
            std::vector<int> tags;
            try
            {
                tags = HaloTagCodec::assign_tags(keys, transport_->tag_upper_bound());
            }
            catch (const ConfigValidationFailed &error)
            {
                throw ConfigValidationFailed(context_.c_str(), "peer rank " + std::to_string(rank) +
                                                                   ": " + error.what());
            }
            for (std::size_t offset = 0; offset < indices.size(); ++offset)
                messages_[indices[offset]].tag = tags[offset];
        }

        local_buffers_.resize(plan_.local_copy_patches().size());
        for (std::size_t patch_index = 0; patch_index < plan_.local_copy_patches().size();
             ++patch_index)
        {
            const BlockHaloPatch &patch = plan_.local_copy_patches()[patch_index];
            std::size_t max_chunk = 0;
            for (const auto &codec : codecs_[patch.destination_block])
            {
                const std::size_t chunk =
                    patch.source_nodes.size() * static_cast<std::size_t>(codec->payload_size());
                max_chunk = std::max(max_chunk, chunk);
            }
            local_buffers_[patch_index].assign(max_chunk, core::real_t(0));
        }
        initialized_ = true;
    }

    void BlockHaloEngine::verify_symmetry()
    {
        verify_halo_key_symmetry(digests_);
    }

    void BlockHaloEngine::release_device_buffers()
    {
        for (Message &message : messages_)
        {
            if (message.device_send == nullptr && message.device_recv == nullptr)
                continue;
            if (message.local_block >= codecs_.size() || codecs_[message.local_block].empty())
            {
                message.device_send = nullptr;
                message.device_recv = nullptr;
                continue;
            }
            auto &codec = *codecs_[message.local_block].front();
            if (message.device_send != nullptr)
                codec.free_device_buffer(message.device_send);
            if (message.device_recv != nullptr)
                codec.free_device_buffer(message.device_recv);
            message.device_send = nullptr;
            message.device_recv = nullptr;
        }
        device_buffers_allocated_ = false;
        device_transfer_active_ = false;
    }

    bool BlockHaloEngine::codecs_support_device_transfer() const
    {
        for (const auto &block_codecs : codecs_)
        {
            if (block_codecs.empty())
                return false;
            for (const auto &codec : block_codecs)
                if (!codec->supports_device_buffers())
                    return false;
        }
        return true;
    }

    void BlockHaloEngine::prepare_device(bool fallback_on_error)
    {
        release_device_buffers();
        if (messages_.empty() || transport_ == nullptr || !transport_->supports_device_buffers() ||
            !codecs_support_device_transfer())
            return;
        try
        {
            for (Message &message : messages_)
            {
                const std::size_t bytes = message.send_buf.size() * sizeof(core::real_t);
                auto &allocator = *codecs_[message.local_block].front();
                message.device_send = allocator.allocate_device_buffer(bytes);
                if (message.device_send == nullptr)
                {
                    release_device_buffers();
                    return;
                }
                message.device_recv = allocator.allocate_device_buffer(bytes);
                if (message.device_recv == nullptr)
                {
                    release_device_buffers();
                    return;
                }
            }
            device_buffers_allocated_ = true;
        }
        catch (const std::exception &)
        {
            release_device_buffers();
            if (!fallback_on_error)
                throw;
        }
    }

    void BlockHaloEngine::begin(int parity, bool allow_device_transfer)
    {
        if (!initialized_)
            throw std::logic_error("BlockHaloEngine: begin before init");
        current_parity_ = parity;
        device_transfer_active_ = false;

        const std::size_t header_words = HaloTagCodec::wire_header_words();
        const bool device_ready = allow_device_transfer && device_buffers_allocated_ &&
                                  !messages_.empty() && transport_->supports_device_buffers() &&
                                  codecs_support_device_transfer();
        IHaloCodec *sync_codec = nullptr;

        for (Message &message : messages_)
        {
            auto &block_codecs = codecs_[message.local_block];
            if (block_codecs.empty())
                continue;

            const std::size_t payload_words = message.send_buf.size() - header_words;
            const HaloMessageHeader expected = HaloTagCodec::make_header(
                message.tag_key, plan_.local_block_ids()[message.local_block],
                message.neighbor_block, payload_words);
            HaloTagCodec::validate_header(expected, message.header, context_.c_str());
            HaloTagCodec::validate_payload(message.header, payload_words, context_.c_str());
            HaloTagCodec::validate_payload(message.header, message.recv_buf.size() - header_words,
                                           context_.c_str());
            HaloTagCodec::write_wire_header(message.send_buf.data(), message.send_buf.size(),
                                            expected);

            if (device_ready)
            {
                auto &allocator = *block_codecs.front();
                if (sync_codec == nullptr)
                    sync_codec = &allocator;
                allocator.upload_device_bytes(message.device_send, message.send_buf.data(),
                                              header_words * sizeof(core::real_t));
                core::real_t *payload =
                    static_cast<core::real_t *>(message.device_send) + header_words;
                const core::real_t *payload_end =
                    static_cast<const core::real_t *>(message.device_send) + header_words +
                    payload_words;
                for (auto &codec : block_codecs)
                {
                    const std::size_t chunk_words =
                        message.send_nodes.size() * static_cast<std::size_t>(codec->payload_size());
                    ASSERT_ENSURE(payload + chunk_words <= payload_end, Overflow,
                                  "device send buffer overflow");
                    codec->pack_device(core::span<const core::Index>(message.send_nodes.data(),
                                                                     message.send_nodes.size()),
                                       payload, parity);
                    payload += chunk_words;
                }
                continue;
            }

            core::real_t *payload = message.send_buf.data() + header_words;
            core::real_t *const payload_end = message.send_buf.data() + message.send_buf.size();
            for (auto &codec : block_codecs)
            {
                const std::size_t chunk_words =
                    message.send_nodes.size() * static_cast<std::size_t>(codec->payload_size());
                ASSERT_ENSURE(payload + chunk_words <= payload_end, Overflow,
                              "send buffer overflow");
                codec->pack(core::span<const core::Index>(message.send_nodes.data(),
                                                          message.send_nodes.size()),
                            payload, parity);
                payload += chunk_words;
            }
        }

        if (device_ready && sync_codec != nullptr)
            sync_codec->synchronize_device();

        for (Message &message : messages_)
        {
            if (codecs_[message.local_block].empty())
                continue;
            const std::size_t send_bytes = message.send_buf.size() * sizeof(core::real_t);
            const std::size_t recv_bytes = message.recv_buf.size() * sizeof(core::real_t);
            if (device_ready)
            {
                transport_->isend_device(message.neighbor_rank, message.device_send, send_bytes,
                                         message.tag);
                transport_->irecv_device(message.neighbor_rank, message.device_recv, recv_bytes,
                                         message.tag);
            }
            else
            {
                transport_->isend(message.neighbor_rank, message.send_buf.data(), send_bytes,
                                  message.tag);
                transport_->irecv(message.neighbor_rank, message.recv_buf.data(), recv_bytes,
                                  message.tag);
            }
        }
        if (device_ready)
        {
            device_transfer_active_ = true;
            device_transfer_used_ = true;
        }
    }

    void BlockHaloEngine::end(bool synchronize_local_copies)
    {
        if (!initialized_)
            throw std::logic_error("BlockHaloEngine: end before init");
        transport_->wait_all();

        const std::size_t header_words = HaloTagCodec::wire_header_words();
#ifndef NDEBUG
        // Debug builds download and re-validate the wire header on every GPU
        // exchange; release builds rely on MPI tag matching to avoid a
        // blocking D2H round-trip between wait_all() and unpack_device().
        if (device_transfer_active_)
        {
            IHaloCodec *sync_codec = nullptr;
            for (Message &message : messages_)
            {
                auto &block_codecs = codecs_[message.local_block];
                if (block_codecs.empty())
                    continue;
                auto &allocator = *block_codecs.front();
                if (sync_codec == nullptr)
                    sync_codec = &allocator;
                allocator.download_device_bytes(message.recv_buf.data(), message.device_recv,
                                                header_words * sizeof(core::real_t));
            }
            if (sync_codec != nullptr)
                sync_codec->synchronize_device();
        }
#endif

        for (Message &message : messages_)
        {
            auto &block_codecs = codecs_[message.local_block];
            if (block_codecs.empty())
                continue;

            const std::size_t payload_words = message.recv_buf.size() - header_words;
#if defined(NDEBUG)
            if (!device_transfer_active_)
            {
                const HaloMessageHeader expected = HaloTagCodec::make_header(
                    message.tag_key, message.neighbor_block,
                    plan_.local_block_ids()[message.local_block], payload_words);
                const HaloMessageHeader received = HaloTagCodec::read_wire_header(
                    message.recv_buf.data(), message.recv_buf.size(), context_.c_str());
                HaloTagCodec::validate_wire_payload(expected, received, message.recv_buf.size(),
                                                    context_.c_str());
            }
#else
            const HaloMessageHeader expected = HaloTagCodec::make_header(
                message.tag_key, message.neighbor_block,
                plan_.local_block_ids()[message.local_block], payload_words);
            const HaloMessageHeader received = HaloTagCodec::read_wire_header(
                message.recv_buf.data(), message.recv_buf.size(), context_.c_str());
            HaloTagCodec::validate_wire_payload(expected, received, message.recv_buf.size(),
                                                context_.c_str());
#endif

            if (device_transfer_active_)
            {
                const core::real_t *payload =
                    static_cast<const core::real_t *>(message.device_recv) + header_words;
                const core::real_t *payload_end =
                    static_cast<const core::real_t *>(message.device_recv) + header_words +
                    payload_words;
                for (auto &codec : block_codecs)
                {
                    const std::size_t chunk_words =
                        message.recv_nodes.size() * static_cast<std::size_t>(codec->payload_size());
                    ASSERT_ENSURE(payload + chunk_words <= payload_end, Overflow,
                                  "device recv buffer overflow");
                    codec->unpack_device(core::span<const core::Index>(message.recv_nodes.data(),
                                                                       message.recv_nodes.size()),
                                         payload, current_parity_);
                    payload += chunk_words;
                }
                continue;
            }

            const core::real_t *payload = message.recv_buf.data() + header_words;
            const core::real_t *const payload_end =
                message.recv_buf.data() + message.recv_buf.size();
            for (auto &codec : block_codecs)
            {
                const std::size_t chunk_words =
                    message.recv_nodes.size() * static_cast<std::size_t>(codec->payload_size());
                ASSERT_ENSURE(payload + chunk_words <= payload_end, Overflow,
                              "recv buffer overflow");
                codec->unpack(core::span<const core::Index>(message.recv_nodes.data(),
                                                            message.recv_nodes.size()),
                              payload, current_parity_);
                payload += chunk_words;
            }
        }
        device_transfer_active_ = false;

        const auto &local_patches = plan_.local_copy_patches();
        for (std::size_t patch_index = 0; patch_index < local_patches.size(); ++patch_index)
        {
            const BlockHaloPatch &patch = local_patches[patch_index];
            auto &source_codecs = codecs_[patch.source_block];
            auto &destination_codecs = codecs_[patch.destination_block];
            auto &buffer = local_buffers_[patch_index];
            ASSERT_ENSURE(source_codecs.size() == destination_codecs.size(), ConfigValidationFailed,
                          context_.c_str(),
                          "neighbouring blocks have different distribution counts");
            for (std::size_t codec_index = 0; codec_index < destination_codecs.size();
                 ++codec_index)
            {
                auto &source_codec = *source_codecs[codec_index];
                auto &destination_codec = *destination_codecs[codec_index];
                const std::size_t payload_nodes =
                    static_cast<std::size_t>(destination_codec.payload_size());
                ASSERT_ENSURE(static_cast<std::size_t>(source_codec.payload_size()) ==
                                  payload_nodes,
                              ConfigValidationFailed, context_.c_str(),
                              "neighbouring blocks disagree on the halo payload size");
                const std::size_t chunk = patch.source_nodes.size() * payload_nodes;
                ASSERT_ENSURE(chunk <= buffer.size(), Overflow,
                              "local copy buffer is smaller than the requested chunk");
                const core::span<const core::Index> src_span(patch.source_nodes.data(),
                                                             patch.source_nodes.size());
                const core::span<const core::Index> dst_span(patch.destination_nodes.data(),
                                                             patch.destination_nodes.size());
                if (source_codec.copy_to_peer_device(src_span, dst_span, destination_codec,
                                                     current_parity_))
                    continue;
                source_codec.pack(src_span, buffer.data(), current_parity_);
                destination_codec.unpack(dst_span, buffer.data(), current_parity_);
            }
        }

        if (synchronize_local_copies && !local_patches.empty())
        {
            IHaloCodec *sync_codec = nullptr;
            for (auto &block_codecs : codecs_)
            {
                for (auto &codec : block_codecs)
                {
                    if (codec->supports_device_buffers())
                    {
                        sync_codec = codec.get();
                        break;
                    }
                }
                if (sync_codec != nullptr)
                    break;
            }
            if (sync_codec != nullptr)
                sync_codec->synchronize_device();
        }
    }

    std::vector<int> BlockHaloEngine::message_tags() const
    {
        std::vector<int> tags;
        tags.reserve(messages_.size());
        for (const Message &message : messages_)
            tags.push_back(message.tag);
        return tags;
    }

} // namespace opencal::communication
