#pragma once
// ============================================================================
//  moment_halo_exchange.hpp — moment halo exchange adapter
// ============================================================================
//
//  A moment ghost node needs the post-collision density, velocity, relaxed Pi
//  and effective relaxation rate produced by the neighbour.  This adapter
//  binds one codec per local moment block and delegates the exchange plan,
//  tags, wire headers, transfers and same-rank copies to the shared engine.

#include <OpenCAL/communication/block_halo_engine.hpp>
#include <OpenCAL/communication/block_halo_plan.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/halo_codec.hpp>
#include <OpenCAL/communication/halo_tag_codec.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block_id.hpp>
#include <OpenCAL/domain/force_accumulator.hpp>
#include <OpenCAL/pipeline/moment/halo_pack_moment.hpp>
#include <OpenCAL/pipeline/moment_block.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace opencal::pipeline::moment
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

        ~MomentMpiHalo() override = default;

        /// Build the exchange plan from the local blocks and their topology.
        ///
        /// Node indices are validated against each block's memory so a
        /// mismatched decomposition fails during assembly instead of corrupting
        /// memory in the step loop.  Same-rank halos are copied inside the
        /// shared engine and never touch the transport.
        void init(
            std::vector<block_t *> blocks, const std::vector<communication::MpiBlockInfo> &infos,
            std::unique_ptr<communication::IHaloTransport> transport,
            std::vector<std::vector<std::unique_ptr<communication::IHaloCodec>>> extra_codecs = {})
        {
            initialized_ = false;
            prepared_device_ = nullptr;
            engine_.reset();
            blocks_.clear();
            block_ids_.clear();
            codec_ptrs_.clear();
            allreduce_ = nullptr;

            std::string local_error;
            try
            {
                ASSERT_ENSURE(transport != nullptr, ConfigValidationFailed, "MomentMpiHalo",
                              "a transport is required for cross-rank halos");
                const auto id_to_local = validate_blocks(blocks, infos);
                blocks_ = std::move(blocks);

                // The plan validates every neighbor direction's node list and
                // resolution ratio before message tags are assigned.
                communication::BlockHaloPlan plan = plan_cross_rank_messages(infos);
                plan_local_copies(plan, infos, id_to_local);

                if (!extra_codecs.empty())
                    ASSERT_ENSURE(extra_codecs.size() == blocks_.size(), ConfigValidationFailed,
                                  "MomentMpiHalo",
                                  "extra halo codec lists must match the local block count");
                std::vector<std::vector<std::unique_ptr<communication::IHaloCodec>>> codecs;
                codecs.reserve(blocks_.size());
                codec_ptrs_.reserve(blocks_.size());
                for (std::size_t local_index = 0; local_index < blocks_.size(); ++local_index)
                {
                    auto codec =
                        std::make_unique<MomentHaloCodec>(local_index, blocks_[local_index]);
                    codec_ptrs_.push_back(codec.get());
                    std::vector<std::unique_ptr<communication::IHaloCodec>> block_codecs;
                    block_codecs.push_back(std::move(codec));
                    if (!extra_codecs.empty())
                        for (auto &extra : extra_codecs[local_index])
                            block_codecs.push_back(std::move(extra));
                    codecs.push_back(std::move(block_codecs));
                }
                engine_.init(std::move(plan), std::move(transport), std::move(codecs),
                             "MomentMpiHalo");
                /// One packed allreduce keeps the collective count independent of
                /// how many zones the force table reports on a rank.
                allreduce_ = [](core::real_t *data, std::size_t count)
                { communication::global_sum_array(core::span<core::real_t>(data, count)); };
            }
            catch (const std::exception &error)
            {
                local_error = error.what();
            }

            // Every rank must agree on whether its local plan succeeded before any
            // key-symmetry collective runs; otherwise one rank exits early while
            // the others block inside the collective.
            if (communication::MpiGuard::instance().enabled())
            {
                const bool all_ok = communication::global_land(local_error.empty());
                if (!all_ok)
                    throw ConfigValidationFailed(
                        "MomentMpiHalo",
                        local_error.empty() ? "halo plan rejected on another rank" : local_error);
            }
            else if (!local_error.empty())
            {
                throw ConfigValidationFailed("MomentMpiHalo", local_error);
            }

            engine_.verify_symmetry();
            initialized_ = true;
        }

        /// Preallocate device transfer buffers on the cold path.  When the
        /// device backend or transport does not support direct device buffers,
        /// or allocation fails, the host staging path stays active without
        /// throwing from the hot loop.
        void prepare_device(scheme::IMomentDeviceHalo *device) override
        {
            prepared_device_ = nullptr;
            for (auto *codec : codec_ptrs_)
                codec->set_device(device);
            engine_.prepare_device(/*fallback_on_error=*/true);
            if (engine_.device_buffers_allocated())
                prepared_device_ = device;
        }

        void begin(std::vector<std::unique_ptr<block_t>> &blocks,
                   scheme::IMomentDeviceHalo *device = nullptr, int parity = 0) override
        {
            validate_exchange_blocks(blocks);
            for (auto *codec : codec_ptrs_)
                codec->set_device(device);
            const bool allow_device_transfer = device != nullptr && device == prepared_device_;
            engine_.begin(parity, allow_device_transfer);
        }

        void end(std::vector<std::unique_ptr<block_t>> &blocks,
                 scheme::IMomentDeviceHalo *device = nullptr) override
        {
            validate_exchange_blocks(blocks);
            for (auto *codec : codec_ptrs_)
                codec->set_device(device);
            engine_.end(/*synchronize_local_copies=*/true);
        }

        void reduce_force(domain::ForceAccumulator<dim> &force) override
        {
            if (!allreduce_)
                throw std::logic_error("MomentMpiHalo: force reduction before init");
            force.reduce_packed(allreduce_);
        }

        std::size_t message_count() const
        {
            return engine_.message_count();
        }

        std::size_t message_bytes() const
        {
            return engine_.message_bytes();
        }

        std::size_t local_copy_count() const
        {
            return engine_.local_copy_count();
        }

        std::size_t deduplicated_directions() const
        {
            return engine_.deduplicated_directions();
        }

        std::size_t skipped_self_halos() const
        {
            return engine_.skipped_self_halos();
        }

        std::vector<int> message_tags() const
        {
            return engine_.message_tags();
        }

        bool uses_device_transfer() const
        {
            return engine_.device_transfer_used();
        }

      private:
        class MomentHaloCodec final : public communication::IHaloCodec
        {
          public:
            MomentHaloCodec(std::size_t block_index, block_t *block)
                : block_index_(block_index), block_(block)
            {
            }

            ~MomentHaloCodec() override
            {
                if (peer_scratch_ != nullptr)
                {
                    free_device_buffer(peer_scratch_);
                    peer_scratch_ = nullptr;
                    peer_scratch_bytes_ = 0;
                }
            }

            void set_device(scheme::IMomentDeviceHalo *device) const
            {
                device_ = device;
            }

            core::Index payload_size() const override
            {
                return static_cast<core::Index>(pack_t::payload_size);
            }

            void pack(core::span<const core::Index> nodes, core::real_t *out,
                      int /*parity*/) const override
            {
                if (device_ != nullptr)
                {
                    device_->pack_block_halo(static_cast<int>(block_index_), nodes.data(),
                                             static_cast<index_t>(nodes.size()), out);
                    return;
                }
                auto current = block_->current_view();
                pack_t::pack(current, *block_->kernel, nodes,
                             core::span<core::real_t>(out, nodes.size() * pack_t::payload_size));
            }

            void unpack(core::span<const core::Index> nodes, const core::real_t *in,
                        int /*parity*/) override
            {
                if (device_ != nullptr)
                {
                    device_->unpack_block_halo(static_cast<int>(block_index_), nodes.data(),
                                               static_cast<index_t>(nodes.size()), in);
                    return;
                }
                auto current = block_->current_view();
                pack_t::unpack(
                    current, *block_->kernel, nodes,
                    core::span<const core::real_t>(in, nodes.size() * pack_t::payload_size));
            }

            bool supports_device_buffers() const override
            {
                return device_ != nullptr && device_->supports_device_buffers();
            }

            void *allocate_device_buffer(std::size_t bytes) const override
            {
                if (device_ == nullptr)
                    return nullptr;
                allocation_device_ = device_;
                return device_->allocate_device_buffer(bytes);
            }

            void free_device_buffer(void *buffer) const override
            {
                if (buffer == nullptr)
                    return;
                scheme::IMomentDeviceHalo *owner =
                    allocation_device_ != nullptr ? allocation_device_ : device_;
                if (owner == nullptr)
                    throw std::logic_error("MomentHaloCodec: device buffers are not supported");
                owner->free_device_buffer(buffer);
            }

            void upload_device_bytes(void *device_destination, const void *host_source,
                                     std::size_t bytes) const override
            {
                if (device_ == nullptr)
                    throw std::logic_error("MomentHaloCodec: device buffers are not supported");
                device_->upload_device_bytes(device_destination, host_source, bytes);
            }

            void download_device_bytes(void *host_destination, const void *device_source,
                                       std::size_t bytes) const override
            {
                if (device_ == nullptr)
                    throw std::logic_error("MomentHaloCodec: device buffers are not supported");
                device_->download_device_bytes(host_destination, device_source, bytes);
            }

            void synchronize_device() const override
            {
                if (device_ == nullptr)
                    throw std::logic_error("MomentHaloCodec: device buffers are not supported");
                device_->synchronize_halo_streams();
            }

            void pack_device(core::span<const core::Index> nodes, core::real_t *device_out,
                             int /*parity*/) const override
            {
                if (device_ == nullptr)
                    throw std::logic_error("MomentHaloCodec: device buffers are not supported");
                device_->pack_block_halo_device(static_cast<int>(block_index_), nodes.data(),
                                                static_cast<index_t>(nodes.size()), device_out);
            }

            void unpack_device(core::span<const core::Index> nodes, const core::real_t *device_in,
                               int /*parity*/) override
            {
                if (device_ == nullptr)
                    throw std::logic_error("MomentHaloCodec: device buffers are not supported");
                device_->unpack_block_halo_device(static_cast<int>(block_index_), nodes.data(),
                                                  static_cast<index_t>(nodes.size()), device_in);
            }

            bool copy_to_peer_device(core::span<const core::Index> source_nodes,
                                     core::span<const core::Index> destination_nodes,
                                     communication::IHaloCodec &destination_codec,
                                     int parity) const override
            {
                auto *peer = dynamic_cast<MomentHaloCodec *>(&destination_codec);
                if (peer == nullptr || device_ == nullptr || peer->device_ != device_ ||
                    !device_->supports_device_buffers())
                    return false;
                if (source_nodes.empty())
                    return true;
                const std::size_t bytes =
                    source_nodes.size() * pack_t::payload_size * sizeof(core::real_t);
                if (bytes > peer_scratch_bytes_)
                {
                    if (peer_scratch_ != nullptr)
                        free_device_buffer(peer_scratch_);
                    peer_scratch_ = allocate_device_buffer(bytes);
                    if (peer_scratch_ == nullptr)
                    {
                        peer_scratch_bytes_ = 0;
                        return false;
                    }
                    peer_scratch_bytes_ = bytes;
                }
                pack_device(source_nodes, static_cast<core::real_t *>(peer_scratch_), parity);
                // Each Moment block uses its own halo stream; sync so destination
                // reads completed pack data and peer_scratch_ is safe to reuse.
                device_->synchronize_halo_streams();
                peer->unpack_device(destination_nodes,
                                    static_cast<const core::real_t *>(peer_scratch_), parity);
                device_->synchronize_halo_streams();
                return true;
            }

          private:
            std::size_t block_index_ = 0;
            block_t *block_ = nullptr;
            mutable scheme::IMomentDeviceHalo *device_ = nullptr;
            mutable scheme::IMomentDeviceHalo *allocation_device_ = nullptr;
            mutable void *peer_scratch_ = nullptr;
            mutable std::size_t peer_scratch_bytes_ = 0;
        };

        void validate_exchange_blocks(const std::vector<std::unique_ptr<block_t>> &blocks) const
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
        }

        std::unordered_map<block_id_t, std::size_t, domain::BlockIdHash> validate_blocks(
            const std::vector<block_t *> &blocks,
            const std::vector<communication::MpiBlockInfo> &infos)
        {
            if (blocks.size() != infos.size())
                ASSERT_ENSURE(false, ConfigValidationFailed, "MomentMpiHalo",
                              "local block count (" + std::to_string(blocks.size()) +
                                  ") disagrees with halo metadata count (" +
                                  std::to_string(infos.size()) + ")");
            std::unordered_map<block_id_t, std::size_t, domain::BlockIdHash> id_to_local;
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
                id_to_local.emplace(block_identity, local_index);
                block_ids_.push_back(block_identity);
            }
            return id_to_local;
        }

        communication::BlockHaloPlan plan_cross_rank_messages(
            const std::vector<communication::MpiBlockInfo> &infos) const
        {
            return communication::BlockHaloPlan::from_block_infos(infos);
        }

        void plan_local_copies(communication::BlockHaloPlan &plan,
                               const std::vector<communication::MpiBlockInfo> &infos,
                               const std::unordered_map<block_id_t, std::size_t,
                                                        domain::BlockIdHash> &id_to_local) const
        {
            plan.validate_local_ownership(infos, id_to_local);
        }

        bool initialized_ = false;
        std::vector<block_t *> blocks_;
        std::vector<block_id_t> block_ids_;
        std::vector<MomentHaloCodec *> codec_ptrs_;
        communication::BlockHaloEngine engine_;
        scheme::IMomentDeviceHalo *prepared_device_ = nullptr;
        std::function<void(core::real_t *, std::size_t)> allreduce_;
    };

} // namespace opencal::pipeline::moment
