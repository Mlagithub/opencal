// ============================================================================
//  mpi_halo_exchange.cpp — CPU halo exchange implementation
// ============================================================================

#include <OpenCAL/communication/mpi_halo_exchange.hpp>
#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/io/logger.hpp>

#include <algorithm>
#include <cstring>
#include <unordered_map>

namespace opencal::communication {

namespace {

/// 同一对块的两个方向互为镜像：目标块 ghost 层要的值就是源块反方向那侧的
/// 内侧节点。这里在源块自己的 halo 里找反方向（且邻居正是目标块）的那条。
const MpiBlockInfo::DirectionalHalo* reverse_halo(
    const MpiBlockInfo& src, LatticeTag tag, core::Index dst_block, int dir)
{
    const auto off = get_lattice_offset(tag, dir);
    for (const auto& [d2, halo] : src.local_halos) {
        if (halo.neighbor_block != dst_block)
            continue;
        const auto o2 = get_lattice_offset(tag, d2);
        if (o2.dx == -off.dx && o2.dy == -off.dy && o2.dz == -off.dz)
            return &halo;
    }
    return nullptr;
}

} // namespace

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

    // 每块一组 codec。codec 持有分布视图的引用，视图的存储在整个装配生命周期
    // 内稳定，所以只在装配期建一次。
    block_codecs_.clear();
    block_codecs_.reserve(sim_->blocks.size());
    for (auto& blk : sim_->blocks) {
        std::vector<std::unique_ptr<IHaloCodec>> codecs;
        codecs.reserve(blk.distributions.size());
        for (auto& dist : blk.distributions)
            codecs.push_back(pack_strategy->make_codec(dist));
        block_codecs_.push_back(std::move(codecs));
    }

    // 块的顺序必须与分解元数据一致，否则 codec 会被绑到错误的块上。
    ASSERT_ENSURE(domain_.blocks.size() == sim_->blocks.size(),
                  InvalidArgument, "HaloExchange",
                  "local block count and assembly block count disagree");
    std::unordered_map<core::Index, std::size_t> id_to_local;
    for (std::size_t i = 0; i < sim_->blocks.size(); ++i) {
        ASSERT_ENSURE(domain_.blocks[i].block_id() == sim_->blocks[i].block_id(),
                      InvalidArgument, "HaloExchange",
                      "local block order disagrees with the decomposition");
        id_to_local[sim_->blocks[i].block_id()] = i;
    }

    // 跨 rank 方向：一个 HaloBuffer 一条消息，打包/解包都用本块的 codec。
    //
    // Tag scheme: must be symmetric — both sides of the exchange compute
    // the same tag.  We derive it from the unordered block pair and the
    // Cartesian axis category so that even when a rank has multiple halos
    // the tags match deterministically.  Without this, the local tag_base++
    // (which iterates an unordered_map) produces different tag↔halo mappings
    // on different ranks.
    for (std::size_t bi = 0; bi < domain_.blocks.size(); ++bi) {
        auto& blk = domain_.blocks[bi];
        core::Index total_epn = 0;
        for (auto& codec : block_codecs_[bi])
            total_epn += codec->payload_size();

        for (auto& [dir, halo] : blk.communication_halos) {
            if (halo.neighbor_rank < 0) continue;  // domain boundary

            core::Index n_send = static_cast<core::Index>(halo.send_nodes.size());
            core::Index n_recv = static_cast<core::Index>(halo.recv_nodes.size());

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
            buf.block         = bi;
            buf.block_info    = &blk;   // stable pointer into domain_
            buf.halo          = &halo;  // stable pointer into blk.communication_halos
            buf.send_buf.resize(n_send * total_epn);
            buf.recv_buf.resize(n_recv * total_epn);

            buffers_.push_back(std::move(buf));
        }
    }

    // 同 rank 邻居：没有消息要发，等 MPI 收完之后在内存里直接搬。
    for (std::size_t bi = 0; bi < domain_.blocks.size(); ++bi) {
        const auto& blk = domain_.blocks[bi];
        for (const auto& [dir, halo] : blk.local_halos) {
            auto dst_it = id_to_local.find(halo.neighbor_block);
            ASSERT_ENSURE(dst_it != id_to_local.end(), InvalidArgument,
                          "HaloExchange",
                          "local halo points at a block this rank does not own");
            const auto& src = domain_.blocks[dst_it->second];
            const auto* rev = reverse_halo(src, blk.lattice_tag, blk.block_id(), dir);
            ASSERT_ENSURE(rev != nullptr, InvalidArgument, "HaloExchange",
                          "local halo has no mirrored direction on the neighbour");

            LocalHalo lh;
            lh.src_block  = dst_it->second;
            lh.dst_block  = bi;
            lh.send_nodes = &rev->send_nodes;
            lh.recv_nodes = &halo.recv_nodes;
            local_halos_.push_back(lh);
        }
    }

    initialized_ = true;
    OPENCAL_DEBUG("MpiHaloExchange: ", buffers_.size(), " cross-rank halo buffer(s), ",
                  local_halos_.size(), " same-rank copy pair(s), ",
                  block_codecs_.size(), " block(s)");
}

// ============================================================================
//  begin — pack + initiate async transfers
// ============================================================================

void MpiHaloExchange::begin(int parity)
{
    if (!initialized_) return;
    current_parity_ = parity;

    for (auto& buf : buffers_) {
        // Direct pointer access — no O(N^2) search.
        ASSERT_ENSURE(buf.halo && buf.block_info, InvalidArgument, "HaloBuffer", "HaloBuffer not fully initialised");

        auto& codecs = block_codecs_[buf.block];
        if (codecs.empty()) continue;

        // Pack all distributions sequentially into the buffer.
        // Pointer arithmetic is guarded by send_buf size (checked in init).
        core::real_t* ptr = buf.send_buf.data();
        core::real_t* const buf_end = buf.send_buf.data() + buf.send_buf.size();
        for (auto& codec : codecs) {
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

    // 2. Unpack all distributions from each buffer into ghost layers
    for (auto& buf : buffers_) {
        ASSERT_ENSURE(buf.halo && buf.block_info, InvalidArgument, "HaloBuffer", "HaloBuffer not fully initialised");

        auto& codecs = block_codecs_[buf.block];
        if (codecs.empty()) continue;

        const core::real_t* ptr = buf.recv_buf.data();
        const core::real_t* const buf_end = buf.recv_buf.data() + buf.recv_buf.size();
        for (auto& codec : codecs) {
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

    // 3. 同 rank 的邻居没有消息可等：从源块内侧面直接搬进目标块 ghost 层，
    //    与跨 rank 路径用同一组 codec，两条路径的语义逐字一致。
    for (const auto& lh : local_halos_) {
        auto& src_codecs = block_codecs_[lh.src_block];
        auto& dst_codecs = block_codecs_[lh.dst_block];
        const std::size_t n = std::min(src_codecs.size(), dst_codecs.size());
        for (std::size_t di = 0; di < n; ++di) {
            auto& src = src_codecs[di];
            auto& dst = dst_codecs[di];
            core::Index epn = dst->payload_size();
            ASSERT_ENSURE(src->payload_size() == epn, InvalidArgument,
                          "HaloExchange",
                          "neighbouring blocks disagree on the halo payload size");
            const std::size_t chunk =
                lh.send_nodes->size() * static_cast<std::size_t>(epn);
            if (local_buf_.size() < chunk)
                local_buf_.resize(chunk);
            src->pack(core::span<const core::Index>(lh.send_nodes->data(),
                                                    lh.send_nodes->size()),
                      local_buf_.data(), current_parity_);
            dst->unpack(core::span<const core::Index>(lh.recv_nodes->data(),
                                                      lh.recv_nodes->size()),
                        local_buf_.data(), current_parity_);
        }
    }
}

} // namespace opencal::communication
