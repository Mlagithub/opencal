// ============================================================================
//  test_moment_mpi_halo.cpp — moment halo plan and ghost exchange
// ============================================================================
//
//  A moment ghost node must receive the neighbour's post-collision density,
//  velocity, relaxed Pi and effective omega.  These cases fix the exchange
//  plan: duplicate direction entries for axes without a halo collapse to one
//  message per face, self-wrapping single-block periodic axes are skipped, the
//  same-rank path copies every face/edge/corner ghost cell, and cross-rank
//  tags are symmetric for both sides of a block pair.

#include <OpenCAL/communication/halo_topology_builder.hpp>
#include <OpenCAL/communication/halo_transport.hpp>
#include <OpenCAL/communication/moment_halo_exchange.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/domain/domain_decomposer.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>
#include <OpenCAL/pipeline/moment_block.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>

// Undefine conflicting assertor macros so gtest can define them cleanly
#undef ASSERT_EQ
#undef ASSERT_NE
#undef ASSERT_LT
#undef ASSERT_LE
#undef ASSERT_GT
#undef ASSERT_GE
#undef ASSERT_NEAR

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace core = opencal::core;
namespace communication = opencal::communication;
namespace domain = opencal::domain;
namespace kernel_ns = opencal::dynamics::relaxation;

using opencal::LatticeTag;
using core::Index;
using core::real_t;

template <class Lattice>
using Block = opencal::pipeline::MomentBlock<Lattice, real_t, real_t>;
template <class Lattice>
using Halo =
    communication::MomentMpiHalo<Lattice, real_t, real_t,
                                kernel_ns::NoSgs>;

class NoopTransport final : public communication::IHaloTransport {
public:
    void isend(int, const void *, std::size_t, int) override {}
    void irecv(int, void *, std::size_t, int) override {}
    void wait_all() override {}
};

template <class Lattice>
real_t node_rho(Index block_id, Index n)
{
    return real_t(1) + real_t(0.001) * real_t(block_id * 100 + n);
}

template <class Lattice>
real_t node_u(Index block_id, Index n, int d)
{
    return real_t(0.01) * real_t(d + 1) +
           real_t(0.0001) * real_t(block_id * 100 + n);
}

template <class Lattice>
real_t node_post_pi(Index block_id, Index n, int c)
{
    return real_t(0.1) * real_t(c + 1) +
           real_t(0.001) * real_t(block_id * 100 + n);
}

template <class Lattice>
real_t node_omega(Index block_id, Index n)
{
    return real_t(0.7) + real_t(0.0001) * real_t(block_id * 100 + n);
}

template <class Lattice>
void fill_initial(Block<Lattice> &block)
{
    const Index block_id = block.bd.block_id();
    const Index nodes = block.bd.total_nodes();
    auto view = block.current_view();
    for (Index n = 0; n < nodes; ++n) {
        view.set_rho(n, node_rho<Lattice>(block_id, n));
        for (int d = 0; d < Lattice::D; ++d)
            view.set_u(n, d, node_u<Lattice>(block_id, n, d));
        for (int c = 0; c < opencal::representation::moment::MomentLayout<Lattice::D>::n_pi;
             ++c)
            block.kernel->set_post_pi(n, c, node_post_pi<Lattice>(block_id, n, c));
        block.kernel->set_effective_omega(n, node_omega<Lattice>(block_id, n));
    }
}

template <class Lattice>
std::unique_ptr<Block<Lattice>> make_block(const domain::BlockDomain &bd)
{
    typename kernel_ns::MomentRelaxationKernel<Lattice, real_t, real_t>::Grid grid;
    grid.nx = static_cast<int>(bd.nx());
    grid.ny = static_cast<int>(bd.ny());
    grid.nz = static_cast<int>(bd.nz());
    grid.periodic = {false, false, false};
    std::vector<std::uint8_t> solid(static_cast<std::size_t>(bd.total_nodes()), 0);
    std::vector<core::SurfaceData> links;
    auto block = std::make_unique<Block<Lattice>>(
        bd, grid, std::move(solid), std::move(links), real_t(1.7));
    fill_initial<Lattice>(*block);
    return block;
}

std::unique_ptr<Block<core::lattice::D3Q27>> make_d3_block(
    const domain::BlockDomain &bd)
{
    return make_block<core::lattice::D3Q27>(bd);
}

struct GlobalOwner
{
    const domain::BlockDomain *bd = nullptr;
    Index local_index = 0;
    bool found = false;
};

void find_owner(const std::vector<communication::MpiBlockInfo> &infos,
                int gx, int gy, int gz, std::size_t ignore_block,
                GlobalOwner &out)
{
    for (std::size_t bi = 0; bi < infos.size(); ++bi) {
        if (bi == ignore_block)
            continue;
        const auto &bd = infos[bi].block;
        const int lx = gx - static_cast<int>(bd.off_x()) + bd.halo_x();
        const int ly = gy - static_cast<int>(bd.off_y()) + bd.halo_y();
        const int lz = gz - static_cast<int>(bd.off_z()) + bd.halo_z();
        if (lx < static_cast<int>(bd.inner_x_begin()) ||
            lx >= static_cast<int>(bd.inner_x_end()))
            continue;
        if (ly < static_cast<int>(bd.inner_y_begin()) ||
            ly >= static_cast<int>(bd.inner_y_end()))
            continue;
        if (lz < static_cast<int>(bd.inner_z_begin()) ||
            lz >= static_cast<int>(bd.inner_z_end()))
            continue;
        out.bd = &bd;
        out.local_index = bd.coord_to_index(lx, ly, lz);
        out.found = true;
        return;
    }
}

template <class Lattice>
void expect_ghosts_from_neighbours(
    const std::vector<communication::MpiBlockInfo> &infos,
    std::vector<std::unique_ptr<Block<Lattice>>> &blocks,
    int gnx, int gny, int gnz, bool expect_every_shell = true)
{
    std::size_t face_ghosts = 0;
    std::size_t edge_ghosts = 0;
    std::size_t corner_ghosts = 0;

    for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
        auto &block = *blocks[bi];
        const auto &bd = block.bd;
        const Index block_id = bd.block_id();
        auto view = block.current_view();
        for (Index n = 0; n < bd.total_nodes(); ++n) {
            int lx = 0, ly = 0, lz = 0;
            bd.index_to_coord(n, lx, ly, lz);
            const bool inner_x =
                lx >= static_cast<int>(bd.inner_x_begin()) &&
                lx < static_cast<int>(bd.inner_x_end());
            const bool inner_y =
                ly >= static_cast<int>(bd.inner_y_begin()) &&
                ly < static_cast<int>(bd.inner_y_end());
            const bool inner_z =
                lz >= static_cast<int>(bd.inner_z_begin()) &&
                lz < static_cast<int>(bd.inner_z_end());
            const int ghost_axes = (inner_x ? 0 : 1) + (inner_y ? 0 : 1) +
                                   (inner_z ? 0 : 1);
            if (ghost_axes == 0)
            {
                EXPECT_EQ(view.rho(n), node_rho<Lattice>(block_id, n));
                continue;
            }
            int gx = 0, gy = 0, gz = 0;
            bd.local_to_global(lx - bd.halo_x(), ly - bd.halo_y(),
                               lz - bd.halo_z(), gx, gy, gz);
            if (gx < 0 || gx >= gnx || gy < 0 || gy >= gny || gz < 0 ||
                gz >= gnz)
                continue;
            GlobalOwner owner;
            find_owner(infos, gx, gy, gz, bi, owner);
            if (!owner.found)
                continue;

            const auto &src_bd = *owner.bd;
            const Index src_id = src_bd.block_id();
            const Index src_n = owner.local_index;
            EXPECT_EQ(view.rho(n), node_rho<Lattice>(src_id, src_n))
                << "block " << block_id << " node " << n;
            for (int d = 0; d < Lattice::D; ++d)
                EXPECT_EQ(view.u(n, d), node_u<Lattice>(src_id, src_n, d))
                    << "block " << block_id << " node " << n << " d " << d;
            for (int c = 0;
                 c < opencal::representation::moment::MomentLayout<Lattice::D>::n_pi;
                 ++c)
                EXPECT_EQ(block.kernel->post_pi(n, c),
                          node_post_pi<Lattice>(src_id, src_n, c))
                    << "block " << block_id << " node " << n << " c " << c;
            EXPECT_EQ(block.kernel->effective_omega(n),
                      node_omega<Lattice>(src_id, src_n))
                << "block " << block_id << " node " << n;
            if (ghost_axes == 1)
                ++face_ghosts;
            else if (ghost_axes == 2)
                ++edge_ghosts;
            else
                ++corner_ghosts;
        }
    }
    EXPECT_GT(face_ghosts, 0u);
    if (expect_every_shell)
    {
        EXPECT_GT(edge_ghosts, 0u);
        EXPECT_GT(corner_ghosts, 0u);
    }
}

} // namespace

TEST(MomentMpiHalo, PayloadLayoutMatchesMomentState)
{
    using L2 = core::lattice::D2Q9;
    using L3 = core::lattice::D3Q27;
    EXPECT_EQ(Halo<L2>::payload_size,
              std::size_t(1 + L2::D +
                          opencal::representation::moment::MomentLayout<L2::D>::n_pi +
                          1));
    EXPECT_EQ(Halo<L3>::payload_size,
              std::size_t(1 + L3::D +
                          opencal::representation::moment::MomentLayout<L3::D>::n_pi +
                          1));
}

TEST(MomentMpiHalo, SkipsSelfWrappingPeriodicHalos)
{
    using Lattice = core::lattice::D2Q9;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {1, 1, 1};
    spec.halo_radius = 1;
    spec.per_x = true;
    spec.per_y = true;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 4, 1, spec);
    ASSERT_EQ(forest.num_blocks(), 1u);

    std::vector<std::vector<Index>> ranks{{0}};
    auto infos = communication::HaloTopologyBuilder::build(
        forest, ranks, LatticeTag::D2Q9);
    ASSERT_EQ(infos.size(), 1u);
    ASSERT_FALSE(infos[0].local_halos.empty());

    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    blocks.push_back(make_block<Lattice>(*forest.blocks()[0]));
    auto before = blocks[0]->current_view().rho(0);

    std::vector<Block<Lattice> *> ptrs{blocks[0].get()};
    Halo<Lattice> halo;
    halo.init(ptrs, infos, std::make_unique<NoopTransport>());
    EXPECT_EQ(halo.message_count(), 0u);
    EXPECT_EQ(halo.local_copy_count(), 0u);
    EXPECT_EQ(halo.skipped_self_halos(), infos[0].local_halos.size());

    halo.exchange(blocks);
    EXPECT_EQ(blocks[0]->current_view().rho(0), before);
}

TEST(MomentMpiHalo, DeduplicatesInactiveAxisDirections)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
    ASSERT_EQ(forest.num_blocks(), 2u);

    std::vector<std::vector<Index>> ranks{{0, 1}};
    auto infos = communication::HaloTopologyBuilder::build(
        forest, ranks, LatticeTag::D3Q27);

    std::size_t raw_local_halos = 0;
    for (const auto &info : infos)
        raw_local_halos += info.local_halos.size();
    EXPECT_EQ(raw_local_halos, 18u);

    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    std::vector<Block<Lattice> *> ptrs;
    for (const auto &info : infos) {
        blocks.push_back(make_d3_block(info.block));
        ptrs.push_back(blocks.back().get());
    }

    Halo<Lattice> halo;
    halo.init(ptrs, infos, std::make_unique<NoopTransport>());
    EXPECT_EQ(halo.message_count(), 0u);
    EXPECT_EQ(halo.local_copy_count(), 2u);
    EXPECT_EQ(halo.deduplicated_directions(), 16u);

    halo.exchange(blocks);

    // The shared x face body is copied in both directions; the other two axes
    // have no halo because they are not decomposed.
    auto b0 = blocks[0]->current_view();
    auto b1 = blocks[1]->current_view();
    const auto &bd0 = blocks[0]->bd;
    const auto &bd1 = blocks[1]->bd;
    const Index b0_src = bd0.coord_to_index(
        static_cast<int>(bd0.inner_x_end()) - 1,
        static_cast<int>(bd0.inner_y_begin()),
        static_cast<int>(bd0.inner_z_begin()));
    const Index b0_dst = bd0.coord_to_index(
        static_cast<int>(bd0.inner_x_end()),
        static_cast<int>(bd0.inner_y_begin()),
        static_cast<int>(bd0.inner_z_begin()));
    const Index b1_src = bd1.coord_to_index(
        static_cast<int>(bd1.inner_x_begin()),
        static_cast<int>(bd1.inner_y_begin()),
        static_cast<int>(bd1.inner_z_begin()));
    const Index b1_dst = bd1.coord_to_index(
        static_cast<int>(bd1.inner_x_begin()) - 1,
        static_cast<int>(bd1.inner_y_begin()),
        static_cast<int>(bd1.inner_z_begin()));
    EXPECT_EQ(b1.rho(b1_dst), node_rho<Lattice>(0, b0_src));
    EXPECT_EQ(b0.rho(b0_dst), node_rho<Lattice>(1, b1_src));
}

TEST(MomentMpiHalo, SymmetricTagsForCrossRankFaceMessages)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);

    std::vector<std::vector<Index>> ranks{{0}, {1}};
    auto infos = communication::HaloTopologyBuilder::build(
        forest, ranks, LatticeTag::D3Q27);
    ASSERT_EQ(infos.size(), 2u);
    ASSERT_EQ(infos[0].communication_halos.size(), 9u);
    ASSERT_EQ(infos[1].communication_halos.size(), 9u);

    auto block0 = make_d3_block(infos[0].block);
    auto block1 = make_d3_block(infos[1].block);
    std::vector<Block<Lattice> *> ptrs0{block0.get()};
    std::vector<Block<Lattice> *> ptrs1{block1.get()};
    std::vector<communication::MpiBlockInfo> info0{infos[0]};
    std::vector<communication::MpiBlockInfo> info1{infos[1]};

    Halo<Lattice> halo0;
    Halo<Lattice> halo1;
    halo0.init(ptrs0, info0, std::make_unique<NoopTransport>());
    halo1.init(ptrs1, info1, std::make_unique<NoopTransport>());

    EXPECT_EQ(halo0.message_count(), 1u);
    EXPECT_EQ(halo1.message_count(), 1u);
    EXPECT_EQ(halo0.deduplicated_directions(), 8u);
    EXPECT_EQ(halo1.deduplicated_directions(), 8u);
    ASSERT_EQ(halo0.message_tags().size(), 1u);
    ASSERT_EQ(halo1.message_tags().size(), 1u);
    EXPECT_EQ(halo0.message_tags()[0], halo1.message_tags()[0]);
}

TEST(MomentMpiHalo, RejectsMalformedHaloTopology)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
    std::vector<std::vector<Index>> ranks{{0, 1}};
    auto infos = communication::HaloTopologyBuilder::build(
        forest, ranks, LatticeTag::D3Q27);

    auto blocks0 = make_d3_block(infos[0].block);
    auto blocks1 = make_d3_block(infos[1].block);
    std::vector<Block<Lattice> *> ptrs{blocks0.get(), blocks1.get()};
    std::vector<Block<Lattice> *> ptrs_one{blocks0.get()};

    Halo<Lattice> halo;
    std::vector<communication::MpiBlockInfo> broken{infos[0], infos[1]};
    ASSERT_FALSE(broken[0].local_halos.empty());
    broken[0].local_halos.begin()->second.recv_nodes.pop_back();
    EXPECT_THROW(halo.init(ptrs, broken, std::make_unique<NoopTransport>()),
                 std::invalid_argument);

    EXPECT_THROW(halo.init(ptrs_one, infos, std::make_unique<NoopTransport>()),
                 std::invalid_argument);

    std::vector<communication::MpiBlockInfo> swapped{infos[1], infos[0]};
    EXPECT_THROW(halo.init(ptrs, swapped, std::make_unique<NoopTransport>()),
                 std::invalid_argument);

    EXPECT_THROW(halo.init(ptrs, infos, nullptr),
                 std::invalid_argument);
}

TEST(MomentMpiHalo, ExchangesEveryFaceEdgeAndCornerGhost)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 2, 2};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 4, 4, spec);
    ASSERT_EQ(forest.num_blocks(), 8u);

    std::vector<std::vector<Index>> ranks{{0, 1, 2, 3, 4, 5, 6, 7}};
    auto infos = communication::HaloTopologyBuilder::build(
        forest, ranks, LatticeTag::D3Q27);

    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    std::vector<Block<Lattice> *> ptrs;
    for (const auto &info : infos) {
        blocks.push_back(make_d3_block(info.block));
        ptrs.push_back(blocks.back().get());
    }

    Halo<Lattice> halo;
    halo.init(ptrs, infos, std::make_unique<NoopTransport>());
    EXPECT_EQ(halo.message_count(), 0u);
    EXPECT_EQ(halo.local_copy_count(), 56u);

    halo.exchange(blocks);
    expect_ghosts_from_neighbours<Lattice>(infos, blocks, 4, 4, 4);
}

TEST(MomentMpiHalo, LocalCopyHandlesUnequalBlockSizes)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    // The odd x extent splits into blocks of different local sizes; the copy
    // must validate each node list against the block that owns those indices.
    auto forest = domain::DomainDecomposer::generate_uniform(5, 2, 2, spec);
    ASSERT_EQ(forest.num_blocks(), 2u);
    ASSERT_NE(forest.blocks()[0]->total_nodes(),
              forest.blocks()[1]->total_nodes());

    std::vector<std::vector<Index>> ranks{{0, 1}};
    auto infos = communication::HaloTopologyBuilder::build(
        forest, ranks, LatticeTag::D3Q27);

    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    std::vector<Block<Lattice> *> ptrs;
    for (const auto &info : infos) {
        blocks.push_back(make_d3_block(info.block));
        ptrs.push_back(blocks.back().get());
    }

    Halo<Lattice> halo;
    ASSERT_NO_THROW(
        halo.init(ptrs, infos, std::make_unique<NoopTransport>()));
    EXPECT_EQ(halo.message_count(), 0u);
    EXPECT_EQ(halo.local_copy_count(), 2u);

    halo.exchange(blocks);
    expect_ghosts_from_neighbours<Lattice>(infos, blocks, 5, 2, 2,
                                           /*expect_every_shell=*/false);
}

TEST(MomentMpiHalo, LocalCopyHandlesUnequalSizesOnEveryAxis)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 2, 2};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(5, 2, 2, spec);
    ASSERT_EQ(forest.num_blocks(), 8u);

    std::vector<std::vector<Index>> ranks{{0, 1, 2, 3, 4, 5, 6, 7}};
    auto infos = communication::HaloTopologyBuilder::build(
        forest, ranks, LatticeTag::D3Q27);

    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    std::vector<Block<Lattice> *> ptrs;
    for (const auto &info : infos) {
        blocks.push_back(make_d3_block(info.block));
        ptrs.push_back(blocks.back().get());
    }

    Halo<Lattice> halo;
    ASSERT_NO_THROW(
        halo.init(ptrs, infos, std::make_unique<NoopTransport>()));
    EXPECT_EQ(halo.message_count(), 0u);
    EXPECT_EQ(halo.local_copy_count(), 56u);

    halo.exchange(blocks);
    expect_ghosts_from_neighbours<Lattice>(infos, blocks, 5, 2, 2);
}

namespace {

class RecordingDeviceHalo final : public opencal::scheme::IMomentDeviceHalo {
public:
    explicit RecordingDeviceHalo(std::size_t payload) : payload_(payload) {}

    void pack_block_halo(int block_index, const Index *nodes, Index count,
                         real_t *buffer) override
    {
        pack_blocks.push_back(block_index);
        pack_nodes.emplace_back(nodes, nodes + count);
        for (Index i = 0; i < count * static_cast<Index>(payload_); ++i)
            buffer[i] = real_t(7);
    }

    void unpack_block_halo(int block_index, const Index *nodes, Index count,
                           const real_t *buffer) override
    {
        unpack_blocks.push_back(block_index);
        unpack_nodes.emplace_back(nodes, nodes + count);
        EXPECT_NE(buffer, nullptr);
    }

    std::size_t payload_ = 0;
    std::vector<int> pack_blocks;
    std::vector<int> unpack_blocks;
    std::vector<std::vector<Index>> pack_nodes;
    std::vector<std::vector<Index>> unpack_nodes;
};

} // namespace

TEST(MomentMpiHalo, DeviceAccessorRoutesPackAndUnpack)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 2, 2};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 4, 4, spec);
    std::vector<std::vector<Index>> ranks{{0, 1, 2, 3, 4, 5, 6, 7}};
    auto infos = communication::HaloTopologyBuilder::build(
        forest, ranks, LatticeTag::D3Q27);

    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    std::vector<Block<Lattice> *> ptrs;
    for (const auto &info : infos) {
        blocks.push_back(make_d3_block(info.block));
        ptrs.push_back(blocks.back().get());
    }
    Halo<Lattice> halo;
    halo.init(ptrs, infos, std::make_unique<NoopTransport>());

    const Index ghost = [&]() {
        const auto &bd = blocks[0]->bd;
        return bd.coord_to_index(0, static_cast<int>(bd.inner_y_begin()),
                                 static_cast<int>(bd.inner_z_begin()));
    }();
    const real_t before = blocks[0]->current_view().rho(ghost);

    RecordingDeviceHalo device(Halo<Lattice>::payload_size);
    halo.exchange(blocks, &device);

    EXPECT_EQ(device.pack_blocks.size(), halo.local_copy_count());
    EXPECT_EQ(device.unpack_blocks.size(), halo.local_copy_count());
    EXPECT_EQ(device.pack_nodes.size(), device.unpack_nodes.size());
    for (std::size_t i = 0; i < device.pack_nodes.size(); ++i) {
        EXPECT_FALSE(device.pack_nodes[i].empty());
        EXPECT_EQ(device.pack_nodes[i].size(),
                  device.unpack_nodes[i].size());
    }
    // 设备路径不碰宿主视图：ghost 的宿主 rho 保持交换前的值。
    EXPECT_EQ(blocks[0]->current_view().rho(ghost), before);
}

TEST(MomentMpiHalo, DeviceAccessorRoutesCrossRankMessage)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {2, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 2, 2, spec);
    std::vector<std::vector<Index>> ranks{{0}, {1}};
    auto infos = communication::HaloTopologyBuilder::build(
        forest, ranks, LatticeTag::D3Q27);

    auto block0 = make_d3_block(infos[0].block);
    std::vector<Block<Lattice> *> ptrs0{block0.get()};
    std::vector<communication::MpiBlockInfo> info0{infos[0]};
    Halo<Lattice> halo;
    halo.init(ptrs0, info0, std::make_unique<NoopTransport>());
    ASSERT_EQ(halo.message_count(), 1u);

    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    blocks.push_back(std::move(block0));
    RecordingDeviceHalo device(Halo<Lattice>::payload_size);
    halo.exchange(blocks, &device);

    EXPECT_EQ(device.pack_blocks, std::vector<int>({0}));
    EXPECT_EQ(device.unpack_blocks, std::vector<int>({0}));
    EXPECT_EQ(device.pack_nodes.size(), 1u);
    EXPECT_EQ(device.unpack_nodes.size(), 1u);
}

TEST(MomentMpiHalo, DeviceAccessorSkipsSelfWrappingPeriodicHalo)
{
    using Lattice = core::lattice::D2Q9;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {1, 1, 1};
    spec.halo_radius = 1;
    spec.per_x = true;
    spec.per_y = true;
    auto forest = domain::DomainDecomposer::generate_uniform(4, 4, 1, spec);
    std::vector<std::vector<Index>> ranks{{0}};
    auto infos = communication::HaloTopologyBuilder::build(
        forest, ranks, LatticeTag::D2Q9);

    std::vector<std::unique_ptr<Block<Lattice>>> blocks;
    blocks.push_back(make_block<Lattice>(*forest.blocks()[0]));
    std::vector<Block<Lattice> *> ptrs{blocks[0].get()};
    Halo<Lattice> halo;
    halo.init(ptrs, infos, std::make_unique<NoopTransport>());
    ASSERT_GT(halo.skipped_self_halos(), 0u);

    RecordingDeviceHalo device(Halo<Lattice>::payload_size);
    halo.exchange(blocks, &device);
    EXPECT_TRUE(device.pack_blocks.empty());
    EXPECT_TRUE(device.unpack_blocks.empty());
}

TEST(MomentMpiHalo, ReduceForceRunsThroughPackedSum)
{
    using Lattice = core::lattice::D3Q27;
    domain::BlockDecompositionSpec spec;
    spec.blocks = {1, 1, 1};
    spec.halo_radius = 1;
    auto forest = domain::DomainDecomposer::generate_uniform(2, 2, 2, spec);
    std::vector<std::vector<Index>> ranks{{0}};
    auto infos = communication::HaloTopologyBuilder::build(
        forest, ranks, LatticeTag::D3Q27);
    auto block = make_d3_block(infos[0].block);
    std::vector<Block<Lattice> *> ptrs{block.get()};

    Halo<Lattice> halo;
    halo.init(ptrs, infos, std::make_unique<NoopTransport>());

    domain::ForceAccumulator<3> force;
    force.resize_zones(2);
    force.add_zone(0, {real_t(1), real_t(2), real_t(3)},
                   {real_t(0.5), real_t(0), real_t(0)},
                   {real_t(0.5), real_t(2), real_t(3)}, {real_t(1), real_t(0), real_t(0)});
    halo.reduce_force(force);

    EXPECT_EQ(force.zone_total(0)[0], real_t(1));
    EXPECT_EQ(force.total()[2], real_t(3));
    EXPECT_EQ(force.zone_total(1)[0], real_t(0));
}
