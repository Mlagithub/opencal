// ============================================================================
//  mpi_transport.cpp — MPI-based and same-rank halo transports via compi
// ============================================================================

#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/io/logger.hpp>

#ifdef OPENCAL_ENABLE_MPI
#include <compi/compi.h>
#endif

#include <OpenCAL/core/assert_policy.hpp>

#include <algorithm>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace opencal::communication
{

    // ============================================================================
    //  IntraRankTransport  —  memcpy-based, no MPI dependency
    // ============================================================================

    void IntraRankTransport::isend(int /*target_rank*/, const void *buf, std::size_t bytes,
                                   int /*tag*/)
    {
        // Record the send-side buffer pointer — actual copy happens in wait_all().
        xfers_.push_back({buf, nullptr, bytes});
    }

    void IntraRankTransport::irecv(int /*source_rank*/, void *buf, std::size_t bytes, int /*tag*/)
    {
        // The last-pushed xfer was a send; pair its dst with this recv buffer.
        ASSERT_ENSURE(!xfers_.empty(), ProtocolError, "IntraRankTransport",
                      "irecv without matching isend");
        xfers_.back().dst = buf;
        // Verify size match
        ASSERT_ENSURE(xfers_.back().bytes == bytes, SizeMismatch, xfers_.back().bytes, bytes);
    }

    void IntraRankTransport::wait_all()
    {
        for (auto &x : xfers_)
        {
            ASSERT_ENSURE(x.src && x.dst, InvalidArgument, "IntraRankTransport", "null src or dst");
            std::memcpy(x.dst, x.src, x.bytes);
        }
        xfers_.clear();
    }

    // ============================================================================
    //  IntraNodeTransport  —  未实现的 MPI-3 共享内存传输桩
    // ============================================================================

    void IntraNodeTransport::isend(int, const void *, std::size_t, int)
    {
        ASSERT_ENSURE(
            false, FeatureUnavailable,
            "IntraNodeTransport::isend: MPI-3 shared-memory transport is not implemented; "
            "use MpiTransport instead.");
    }

    void IntraNodeTransport::irecv(int, void *, std::size_t, int)
    {
        ASSERT_ENSURE(
            false, FeatureUnavailable,
            "IntraNodeTransport::irecv: MPI-3 shared-memory transport is not implemented; "
            "use MpiTransport instead.");
    }

    void IntraNodeTransport::wait_all()
    {
        ASSERT_ENSURE(
            false, FeatureUnavailable,
            "IntraNodeTransport::wait_all: MPI-3 shared-memory transport is not implemented; "
            "use MpiTransport instead.");
    }

    // ============================================================================
    //  MpiTransport  —  uses compi's raw MPI_Comm for byte-level halo exchange.
    // ============================================================================

#ifdef OPENCAL_ENABLE_MPI

    namespace
    {
        /// 宿主与设备缓冲共用同一对投递入口：是否接受设备指针由传输能力决定，
        /// 不在这里复制 MPI 调用。
        void post_halo_send(compi::Context &ctx, compi::RequestGroup &requests, int target_rank,
                            const void *buf, std::size_t bytes, int tag)
        {
            auto req = compi::isend_bytes(ctx, target_rank, buf, bytes, tag);
            requests.add(std::move(req));
        }

        void post_halo_recv(compi::Context &ctx, compi::RequestGroup &requests, int source_rank,
                            void *buf, std::size_t bytes, int tag)
        {
            auto req = compi::irecv_bytes(ctx, source_rank, buf, bytes, tag);
            requests.add(std::move(req));
        }
    } // namespace

    class MpiTransport final : public IHaloTransport
    {
      public:
        MpiTransport()
        {
            ctx_ = &compi::Context::for_comm(MPI_COMM_WORLD);
        }

        void isend(int target_rank, const void *buf, std::size_t bytes, int tag) override
        {
            post_halo_send(*ctx_, requests_, target_rank, buf, bytes, tag);
        }

        void irecv(int source_rank, void *buf, std::size_t bytes, int tag) override
        {
            post_halo_recv(*ctx_, requests_, source_rank, buf, bytes, tag);
        }

        bool supports_device_buffers() const override
        {
#if defined(OPENCAL_GPU_AWARE_MPI) && OPENCAL_GPU_AWARE_MPI
            return true;
#else
            return false;
#endif
        }

        void isend_device(int target_rank, const void *device_buffer, std::size_t bytes,
                          int tag) override
        {
            // 设备指针与宿主指针走同一条 MPI 调用路径：是否支持设备内存由
            // 传输能力决定，调用方已经检查 supports_device_buffers()。
            post_halo_send(*ctx_, requests_, target_rank, device_buffer, bytes, tag);
        }

        void irecv_device(int source_rank, void *device_buffer, std::size_t bytes, int tag) override
        {
            post_halo_recv(*ctx_, requests_, source_rank, device_buffer, bytes, tag);
        }

        void wait_all() override
        {
            requests_.wait_all();
            requests_ = compi::RequestGroup{};
        }

        int tag_upper_bound() const override
        {
            if (ctx_ == nullptr)
                return HaloTagCodec::kDefaultTagUpperBound;
            const int bound = ctx_->tag_allocator().tag_ub();
            return bound > 0 ? bound : HaloTagCodec::kDefaultTagUpperBound;
        }

      private:
        compi::Context *ctx_ = nullptr;
        compi::RequestGroup requests_;
    };

#else // !OPENCAL_ENABLE_MPI

    /// Stub transport — raises an assertion failure if any send/recv is attempted
    /// while MPI is disabled.  MpiGuard prevents this code path from being reached.
    class MpiTransport final : public IHaloTransport
    {
      public:
        void isend(int, const void *, std::size_t, int) override
        {
            ASSERT_ENSURE(false, FeatureUnavailable,
                          "MpiTransport::isend called but OPENCAL_ENABLE_MPI is OFF");
        }
        void irecv(int, void *, std::size_t, int) override
        {
            ASSERT_ENSURE(false, FeatureUnavailable,
                          "MpiTransport::irecv called but OPENCAL_ENABLE_MPI is OFF");
        }
        void wait_all() override
        {
            ASSERT_ENSURE(false, FeatureUnavailable,
                          "MpiTransport::wait_all called but OPENCAL_ENABLE_MPI is OFF");
        }
    };

#endif

    // ============================================================================
    //  Component registration
    // ============================================================================

    using HaloTransportRegistry = core::Registry<std::string, std::unique_ptr<IHaloTransport>>;

    static const core::Registrar<HaloTransportRegistry, MpiTransport> _reg_mpi_transport{
        HaloTransportRegistry::instance(), "Mpi"};

    static const core::Registrar<HaloTransportRegistry, IntraRankTransport> _reg_intra_rank{
        HaloTransportRegistry::instance(), "IntraRank"};

    static const core::Registrar<HaloTransportRegistry, IntraNodeTransport> _reg_intra_node{
        HaloTransportRegistry::instance(), "IntraNode"};

    // ============================================================================
    //  Transport factory
    // ============================================================================

    std::unique_ptr<IHaloTransport> create_transport(const std::vector<MpiBlockInfo> &blocks)
    {
        // When MPI is active, we MUST use real MPI transport regardless of
        // what blocks are on this rank.  IntraRankTransport is only for
        // single-process multi-block scenarios (future AMR without MPI).
        auto &mpi = MpiGuard::instance();
        if (mpi.enabled())
            return HaloTransportRegistry::instance().create("Mpi");

        // Single-process: check if all blocks are truly on the same rank
        // (they always are without MPI) and use zero-overhead memcpy.
        bool all_same_rank = true;
        int first_rank = blocks.empty() ? 0 : blocks[0].owner_rank;
        for (auto &b : blocks)
            if (b.owner_rank != first_rank)
            {
                all_same_rank = false;
                break;
            }

        if (all_same_rank && !blocks.empty())
            return std::make_unique<IntraRankTransport>();

        return HaloTransportRegistry::instance().create("Mpi");
    }

} // namespace opencal::communication
