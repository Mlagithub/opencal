#pragma once
// ============================================================================
//  block_halo_engine.hpp — shared halo exchange engine
// ============================================================================
//
//  One engine drives every halo exchange regardless of the exchanged
//  representation.  It owns the single asynchronous communication loop, the
//  wire header validation, symmetric tag assignment and the same-rank copy
//  path.  Representations only supply per-block codecs bound to their state.

#include <OpenCAL/communication/block_halo_plan.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/halo_codec.hpp>
#include <OpenCAL/communication/halo_tag_codec.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block_id.hpp>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace opencal::communication
{
    class BlockHaloEngine
    {
      public:
        BlockHaloEngine() = default;
        ~BlockHaloEngine();

        BlockHaloEngine(const BlockHaloEngine &) = delete;
        BlockHaloEngine &operator=(const BlockHaloEngine &) = delete;

        /// Build the per-step message and local copy layout from the plan.
        /// The caller performs the symmetric failure barrier around this call
        /// and then invokes verify_symmetry() on every rank.
        void init(BlockHaloPlan plan, std::unique_ptr<IHaloTransport> transport,
                  std::vector<std::vector<std::unique_ptr<IHaloCodec>>> codecs,
                  const char *context);

        /// Release all owned state so a failed initialisation leaves no
        /// partially built plan or device buffer behind.
        void reset();

        /// Run the collective check that both ends of every peer pair planned
        /// the same tag key sets.  Must be called by every rank after init.
        void verify_symmetry();

        /// Allocate per-message device buffers when the transport and every
        /// codec support direct device transfers.  fallback_on_error keeps the
        /// host staging path on allocation failures; otherwise the failure is
        /// propagated to the caller.
        void prepare_device(bool fallback_on_error);

        void release_device_buffers();

        void begin(int parity, bool allow_device_transfer = true);
        void end(bool synchronize_local_copies = false);

        bool initialized() const noexcept
        {
            return initialized_;
        }

        bool device_buffers_allocated() const noexcept
        {
            return device_buffers_allocated_;
        }

        bool device_transfer_used() const noexcept
        {
            return device_transfer_used_;
        }

        std::size_t message_count() const noexcept
        {
            return messages_.size();
        }

        std::size_t local_copy_count() const noexcept
        {
            return plan_.local_copy_count();
        }

        std::size_t deduplicated_directions() const noexcept
        {
            return plan_.deduplicated_directions();
        }

        std::size_t skipped_self_halos() const noexcept
        {
            return plan_.skipped_self_halos();
        }

        /// Wire bytes posted per step on this rank, including every wire
        /// header.
        std::size_t message_bytes() const noexcept
        {
            return message_bytes_;
        }

        /// Payload bytes posted per step on this rank, excluding headers.
        std::size_t payload_bytes() const noexcept
        {
            return payload_bytes_;
        }

        std::vector<int> message_tags() const;

      private:
        struct Message
        {
            std::size_t local_block = 0;
            int neighbor_rank = -1;
            domain::BlockId neighbor_block{};
            int tag = 0;
            HaloTagKey tag_key{};
            HaloMessageHeader header{};
            std::vector<core::Index> send_nodes;
            std::vector<core::Index> recv_nodes;
            std::vector<core::real_t> send_buf;
            std::vector<core::real_t> recv_buf;
            void *device_send = nullptr;
            void *device_recv = nullptr;
        };

        bool codecs_support_device_transfer() const;

        std::string context_;
        BlockHaloPlan plan_;
        std::unique_ptr<IHaloTransport> transport_;
        std::vector<std::vector<std::unique_ptr<IHaloCodec>>> codecs_;
        std::vector<Message> messages_;
        std::vector<std::vector<core::real_t>> local_buffers_;
        std::vector<HaloKeySetDigest> digests_;
        int current_parity_ = 0;
        bool initialized_ = false;
        bool device_buffers_allocated_ = false;
        bool device_transfer_active_ = false;
        bool device_transfer_used_ = false;
        std::size_t message_bytes_ = 0;
        std::size_t payload_bytes_ = 0;
    };

} // namespace opencal::communication
