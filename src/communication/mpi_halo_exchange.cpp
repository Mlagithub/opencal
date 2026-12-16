// ============================================================================
//  mpi_halo_exchange.cpp — CPU halo exchange implementation
// ============================================================================

#include <OpenCAL/communication/mpi_halo_exchange.hpp>
#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/io/logger.hpp>

#include <algorithm>
#include <cstring>

namespace opencal::communication {

// ============================================================================
//  init
// ============================================================================

void MpiHaloExchange::init(
    pipeline::LocalDomain domain,
    SimulationAssembly& sim,
    std::unique_ptr<IHaloTransport> transport,
    std::unique_ptr<IHaloPackStrategy> pack_strategy)
{
    domain_    = std::move(domain);
    sim_       = &sim;
    transport_ = std::move(transport);

    // Build one codec per distribution.  Codecs hold references into the
    // distribution's views, whose storage is stable for the assembly
    // lifetime, so they are built once and reused every step.
    codecs_.clear();
    codecs_.reserve(sim_->block().distributions.size());
    for (auto& dist : sim_->block().distributions) {
        codecs_.push_back(pack_strategy->make_codec(dist));
    }

    // Pre-allocate one HaloBuffer per cross-rank halo direction.
    // Each buffer stores direct pointers back to its DirectionalHalo,
    // eliminating the O(N^2) search in begin()/end().
    //
    // Tag scheme: must be symmetric — both sides of the exchange compute
    // the same tag.  We derive it from the unordered block pair and the
    // Cartesian axis category so that even when a rank has multiple halos
    // the tags match deterministically.  Without this, the local tag_base++
    // (which iterates an unordered_map) produces different tag↔halo mappings
    // on different ranks.
    for (auto& blk : domain_.blocks) {
        for (auto& [dir, halo] : blk.communication_halos) {
            if (halo.neighbor_rank < 0) continue;  // domain boundary

            core::Index n_send = static_cast<core::Index>(halo.send_nodes.size());
            core::Index n_recv = static_cast<core::Index>(halo.recv_nodes.size());

            // Total elements per node across all distributions.
            core::Index total_epn = 0;
            for (auto& codec : codecs_)
                total_epn += codec->payload_size();

            // Symmetric tag: both sides agree on (lo, hi) block pair and on the
            // shared face, so that a rank's send and its neighbour's recv land on
            // the same tag.
            auto lo = std::min(blk.block_id(), halo.neighbor_block);
            auto hi = std::max(blk.block_id(), halo.neighbor_block);
            // 方向要按“从低号块指向高号块”规范化：本块是 +x 时这条消息流向 +x，
            // 对端是 -x 时同一条消息也流向 +x，于是两侧算出的标识相同。只按
            // |dx|,|dy|,|dz| 分类不够——两个块互相环绕时 ±x 是同一个对、同一类，
            // 两条内容不同的消息会拿到同一个 tag，接收端只能按投递顺序匹配，
            // 结果把对侧的同侧面塞进本侧 ghost。
            auto off = get_lattice_offset(blk.lattice_tag, dir);
            int flow[3] = {off.dx, off.dy, off.dz};
            if (blk.block_id() > halo.neighbor_block) {
                flow[0] = -flow[0];
                flow[1] = -flow[1];
                flow[2] = -flow[2];
            }
            int face_bits = 0;
            for (int axis = 0; axis < 3; ++axis) {
                if (flow[axis] == 0) continue;
                face_bits |= (flow[axis] > 0 ? 1 : 2) << (2 * axis);
            }
            // Tag = pair_id * 64 + face_bits   (6 bits per signed face pattern)
            int tag = static_cast<int>(static_cast<core::Index>(lo * 1000 + hi) * 64
                                       + face_bits);

            HaloBuffer buf;
            buf.neighbor_rank = halo.neighbor_rank;
            buf.tag           = tag;
            buf.direction     = dir;
            buf.block_info    = &blk;   // stable pointer into domain_
            buf.halo          = &halo;  // stable pointer into blk.communication_halos
            buf.send_buf.resize(n_send * total_epn);
            buf.recv_buf.resize(n_recv * total_epn);

            buffers_.push_back(std::move(buf));
        }
    }

    initialized_ = true;
    OPENCAL_DEBUG("MpiHaloExchange: ", buffers_.size(), " halo buffers allocated "
                  "(", codecs_.size(), " distribution codec(s))");
}

// ============================================================================
//  begin — pack + initiate async transfers
// ============================================================================

void MpiHaloExchange::begin(int parity)
{
    if (!initialized_) return;
    current_parity_ = parity;
    if (sim_->block().distributions.empty()) return;

    for (auto& buf : buffers_) {
        // Direct pointer access — no O(N^2) search.
        ASSERT_ENSURE(buf.halo && buf.block_info, InvalidArgument, "HaloBuffer", "HaloBuffer not fully initialised");

        // Pack all distributions sequentially into the buffer.
        // Pointer arithmetic is guarded by send_buf size (checked in init).
        core::real_t* ptr = buf.send_buf.data();
        core::real_t* const buf_end = buf.send_buf.data() + buf.send_buf.size();
        for (auto& codec : codecs_) {
            core::Index epn = codec->payload_size();
            core::Index chunk = buf.halo->send_nodes.size() * epn;
            // Safety: guard against distribution-list changes since init()
            ASSERT_ENSURE(ptr + chunk <= buf_end, Overflow, "HaloExchange: send buffer overflow — distributions changed?");
            codec->pack(core::span<const core::Index>(
                            buf.halo->send_nodes.data(),
                            buf.halo->send_nodes.size()),
                        ptr, parity);
            ptr += chunk;
        }

        // Initiate MPI transfers
        std::size_t send_bytes = buf.send_buf.size() * sizeof(core::real_t);
        std::size_t recv_bytes = buf.recv_buf.size() * sizeof(core::real_t);
        transport_->isend(buf.neighbor_rank,
                          buf.send_buf.data(), send_bytes, buf.tag);
        transport_->irecv(buf.neighbor_rank,
                          buf.recv_buf.data(), recv_bytes, buf.tag);
    }
}

// ============================================================================
//  end — wait + unpack
// ============================================================================

void MpiHaloExchange::end()
{
    if (!initialized_) return;

    // 1. Wait for all transfers to complete
    transport_->wait_all();
    if (sim_->block().distributions.empty()) return;

    // 2. Unpack all distributions from each buffer into ghost layers
    for (auto& buf : buffers_) {
        ASSERT_ENSURE(buf.halo && buf.block_info, InvalidArgument, "HaloBuffer", "HaloBuffer not fully initialised");

        const core::real_t* ptr = buf.recv_buf.data();
        const core::real_t* const buf_end = buf.recv_buf.data() + buf.recv_buf.size();
        for (auto& codec : codecs_) {
            core::Index epn = codec->payload_size();
            core::Index chunk = buf.halo->recv_nodes.size() * epn;
            ASSERT_ENSURE(ptr + chunk <= buf_end, Overflow, "HaloExchange: recv buffer overflow — distributions changed?");
            codec->unpack(core::span<const core::Index>(
                              buf.halo->recv_nodes.data(),
                              buf.halo->recv_nodes.size()),
                          ptr, current_parity_);
            ptr += chunk;
        }
    }
}

} // namespace opencal::communication
