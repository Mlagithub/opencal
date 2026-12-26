// ============================================================================
//  test_moment_block_assembly.cpp — block-local geometry and owned-node kernel
// ============================================================================
//
//  The moment kernel advances one halo-padded block at a time while the
//  cut-link plan and zone tables describe the whole grid.  These cases fix the
//  constraints that keep the two views consistent:
//    * an explicit owned mask must reproduce the single-block face rule and
//      decide which nodes the gather writes;
//    * collision runs on every node, including physical faces, because owned
//      neighbours gather their post-collision state;
//    * cut links map their fluid node into the owner's interior and their wall
//      into the owner's memory, including a periodic halo across the domain
//      seam, while links owned by another rank are skipped;
//    * boundary nodes and donors map into the same block interior, with donor
//      validation applied only to conditions that consume a donor;
//    * one zero-halo block reproduces the serial engine bit for bit.

#include <gtest/gtest.h>

#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/boundaries/moment/boundary_kind_traits.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/decomposition_topology.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>
#include <OpenCAL/pipeline/moment_block.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <OpenCAL/pipeline/moment/moment_block_projector.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace core = opencal::core;
namespace domain = opencal::domain;
namespace boundaries = opencal::boundaries;
namespace kernel_ns = opencal::dynamics::relaxation;
namespace moment_proj = opencal::pipeline::moment;
using core::Index;
using core::real_t;

namespace
{
    constexpr core::Index kOrphanFluidNode = 8;
    constexpr core::Index kOrphanWallNode = 6;
    constexpr core::Index kFarFluidNode = 9;
    constexpr std::size_t kSmallSolidNodeCount = 8;
    constexpr real_t kRelaxationOmega = real_t(1.9);
    constexpr real_t kKernelRelaxationOmega = real_t(1.7);
    constexpr std::uint8_t kMixedPeriodicMask = 0b101u;
    constexpr int kSentinelExtent = 99;

    const std::vector<const std::vector<std::uint8_t> *> &no_solids()
    {
        static const std::vector<const std::vector<std::uint8_t> *> empty;
        return empty;
    }

    using D2 = core::lattice::D2Q9;
    using Kernel2D = kernel_ns::MomentRelaxationKernel<D2>;
    using Storage2D = opencal::representation::moment::MomentStorage<2, real_t, real_t>;
    using View2D = opencal::representation::moment::MomentView<2, real_t, real_t>;
    using Engine2D = opencal::scheme::HOMEEngine<D2, real_t, real_t>;

    Index idx2(int x, int y, int nx)
    {
        return static_cast<Index>(y) * static_cast<Index>(nx) + static_cast<Index>(x);
    }

void fill_state(Storage2D &storage, Index nodes, const std::vector<std::uint8_t> &solid)
{
    for (int layer = 0; layer < 2; ++layer)
    {
        View2D view(storage.state(layer));
        for (Index n = 0; n < nodes; ++n)
        {
            const real_t phase = static_cast<real_t>((n % 11) + 1) / real_t(100);
            view.set_rho(n, solid[n] ? real_t(1) : real_t(1) + phase);
            view.set_u(n, 0, solid[n] ? real_t(0) : real_t(0.01) + phase);
            view.set_u(n, 1, solid[n] ? real_t(0) : real_t(-0.005) - phase);
            view.set_pi(n, 0, solid[n] ? real_t(0) : phase * real_t(0.1));
            view.set_pi(n, 1, solid[n] ? real_t(0) : -phase * real_t(0.05));
            view.set_pi(n, 2, solid[n] ? real_t(0) : phase * real_t(0.07));
        }
    }
}

/// Block inner range is [halo, nx - halo) per axis; this constructs the same
/// two-block split used by the decomposition stage.
std::vector<domain::BlockDomain> make_split_x_domains()
{
    // Global 4x2 split along x into two blocks of two inner cells each.
    std::vector<domain::BlockDomain> domains;
    domains.emplace_back(0, 4, 2, 1, 1, 0, 0, 0, 0, 0, 0, false, false,
                         false);
    domains.emplace_back(1, 4, 2, 1, 1, 0, 0, 2, 0, 0, 0, false, false,
                         false);
    return domains;
}

domain::GridGeometry make_grid(Index nx, Index ny, Index nz = 1, bool per_x = false,
                               bool per_y = false, bool per_z = false)
{
    return domain::GridGeometry(nx, ny, nz, per_x, per_y, per_z);
}

domain::DecompositionTopology make_topology(const std::vector<domain::BlockDomain> &global_domains,
                                            const std::vector<domain::BlockDomain> &local_domains,
                                            const domain::GridGeometry &grid,
                                            std::vector<int> owner_ranks = {})
{
    return domain::DecompositionTopology::build(global_domains, local_domains,
                                                std::move(owner_ranks), grid);
}

boundaries::moment::BoundaryKindTraitsTable make_boundary_traits()
{
    return boundaries::moment::make_builtin_moment_boundary_traits();
}

template <class Fn> std::string topology_error(Fn &&fn)
{
    try
    {
        (void)fn();
    }
    catch (const std::exception &error)
    {
        return error.what();
    }
    return {};
}

core::SurfaceData make_link(Index fluid, Index wall, int direction,
                            std::int16_t zone)
{
    core::SurfaceData link;
    link.fluid_idx = fluid;
    link.wall_idx = wall;
    link.direction = direction;
    link.q = real_t(0.5);
    link.zone_id = zone;
    return link;
}

boundaries::moment::BoundarySpec make_symmetry_row_spec(Index global_nx)
{
    boundaries::moment::BoundarySpec spec;
    spec.name = "Symmetry";
    for (Index x = 0; x < global_nx; ++x)
    {
        boundaries::PatchNode p;
        p.node = idx2(static_cast<int>(x), 1, static_cast<int>(global_nx));
        p.donor = idx2(static_cast<int>(x), 0, static_cast<int>(global_nx));
        p.has_donor = true;
        spec.patch.push_back(p);
        spec.node_velocity.push_back(
            {static_cast<real_t>(x + 1), real_t(0), real_t(0)});
    }
    return spec;
}

} // namespace

TEST(MomentBlockAssembly, OwnedMaskMatchesSingleBlockRule)
{
    const int nx = 6, ny = 5;
    const Index nodes = static_cast<Index>(nx) * ny;
    std::vector<std::uint8_t> solid(nodes, 0);
    solid[idx2(3, 2, nx)] = 1;

    Kernel2D::Grid grid;
    grid.nx = nx;
    grid.ny = ny;
    grid.nz = 1;
    grid.periodic = {false, true, false};

    Kernel2D reference(grid, solid, real_t(1.9));
    Kernel2D masked(grid, solid, real_t(1.9));

    std::vector<std::uint8_t> mask(nodes, 0);
    for (Index n = 0; n < nodes; ++n)
    {
        if (solid[n])
            continue;
        const int x = static_cast<int>(n % nx);
        const int y = static_cast<int>((n / nx) % ny);
        bool owned = true;
        if (!grid.periodic[0] && (x == 0 || x == nx - 1))
            owned = false;
        if (!grid.periodic[1] && (y == 0 || y == ny - 1))
            owned = false;
        if (owned)
            mask[n] = 1;
    }
    masked.set_owned_mask(mask);

    for (Index n = 0; n < nodes; ++n)
    {
        const bool reference_owned = !solid[n] && reference.owns_node(n);
        EXPECT_EQ(masked.owns_node(n), mask[n] != 0);
        EXPECT_EQ(masked.owns_node(n), reference_owned);
    }
    EXPECT_EQ(masked.interior_nodes(), reference.interior_nodes());
    EXPECT_FALSE(masked.owns_node(idx2(3, 2, nx)));

    // A mask overrides the face rule in both directions: an unowned interior
    // node is skipped, while a physical-face node can be marked owned.
    std::vector<std::uint8_t> custom(nodes, 0);
    custom[idx2(2, 2, nx)] = 0;
    custom[idx2(0, 1, nx)] = 1;
    Kernel2D custom_kernel(grid, solid, real_t(1.9));
    custom_kernel.set_owned_mask(custom);
    EXPECT_TRUE(custom_kernel.owns_node(idx2(0, 1, nx)));
    EXPECT_FALSE(custom_kernel.owns_node(idx2(2, 2, nx)));
    EXPECT_EQ(custom_kernel.interior_nodes(),
              std::vector<Index>{idx2(0, 1, nx)});
    EXPECT_THROW(custom_kernel.set_owned_mask({1, 0}), std::invalid_argument);
}

TEST(MomentBlockAssembly, CollideCoversBoundaryAndHaloNodes)
{
    const int nx = 4, ny = 4;
    const Index nodes = static_cast<Index>(nx) * ny;
    std::vector<std::uint8_t> solid(nodes, 0);
    solid[idx2(2, 2, nx)] = 1;

    Kernel2D::Grid grid;
    grid.nx = nx;
    grid.ny = ny;
    grid.nz = 1;
    grid.periodic = {false, false, false};

    Kernel2D kernel(grid, solid, real_t(1.8));
    std::vector<std::uint8_t> mask(nodes, 0);
    for (int y = 1; y < 3; ++y)
        for (int x = 1; x < 3; ++x)
            if (!solid[idx2(x, y, nx)])
                mask[idx2(x, y, nx)] = 1;
    kernel.set_owned_mask(mask);
    EXPECT_EQ(kernel.interior_nodes(),
              (std::vector<Index>{idx2(1, 1, nx), idx2(2, 1, nx),
                                  idx2(1, 2, nx)}));

    Storage2D storage(nodes);
    View2D view(storage.current());
    for (Index n = 0; n < nodes; ++n)
    {
        view.set_rho(n, 1);
        view.set_u(n, 0, 0.01);
        view.set_u(n, 1, 0);
        view.set_pi(n, 0, 0.001);
        view.set_pi(n, 1, 0);
        view.set_pi(n, 2, 0);
    }

    kernel.stage_i_collide(view);

    // Physical-face (0,0) and local-corner (3,3) nodes are not in the owned
    // mask, yet collision still relaxes them so owned neighbours can gather
    // their post-collision state.
    EXPECT_NE(kernel.post_pi(idx2(0, 0, nx), 0), real_t(0));
    EXPECT_NE(kernel.post_pi(idx2(3, 3, nx), 0), real_t(0));
    EXPECT_NE(kernel.post_pi(idx2(1, 1, nx), 0), real_t(0));
}

TEST(MomentBlockAssembly, GatherWritesOnlyOwnedNodes)
{
    const int nx = 4, ny = 4;
    const Index nodes = static_cast<Index>(nx) * ny;
    std::vector<std::uint8_t> solid(nodes, 0);
    solid[idx2(2, 2, nx)] = 1;

    Kernel2D::Grid grid;
    grid.nx = nx;
    grid.ny = ny;
    grid.nz = 1;
    grid.periodic = {false, false, false};

    Kernel2D kernel(grid, solid, real_t(1.8));
    std::vector<std::uint8_t> mask(nodes, 0);
    for (int y = 1; y < 3; ++y)
        for (int x = 1; x < 3; ++x)
            if (!solid[idx2(x, y, nx)])
                mask[idx2(x, y, nx)] = 1;
    kernel.set_owned_mask(mask);

    Storage2D storage(nodes);
    View2D cur(storage.current());
    View2D nxt(storage.next());
    for (Index n = 0; n < nodes; ++n)
    {
        cur.set_rho(n, real_t(1) + real_t(n % 5) / real_t(100));
        cur.set_u(n, 0, real_t(0.01));
        cur.set_u(n, 1, real_t(-0.02));
        cur.set_pi(n, 0, real_t(0.001));
        cur.set_pi(n, 1, real_t(-0.002));
        cur.set_pi(n, 2, real_t(0.003));

        nxt.set_rho(n, real_t(-7));
        nxt.set_u(n, 0, real_t(-7));
        nxt.set_u(n, 1, real_t(-7));
        nxt.set_pi(n, 0, real_t(-7));
        nxt.set_pi(n, 1, real_t(-7));
        nxt.set_pi(n, 2, real_t(-7));
    }

    const std::vector<Index> owned = kernel.interior_nodes();
    kernel.stage_ii_gather(cur, nxt, owned, opencal::BackendKind::CpuSerial);

    // Only owned fluid nodes are written; physical faces, halo corners and
    // solid cells keep the untouched next-layer sentinel.
    for (Index n = 0; n < nodes; ++n)
    {
        if (mask[n] != 0)
        {
            EXPECT_NE(nxt.rho(n), real_t(-7));
            EXPECT_NE(nxt.u(n, 0), real_t(-7));
        }
        else
        {
            EXPECT_EQ(nxt.rho(n), real_t(-7)) << "node " << n;
            EXPECT_EQ(nxt.u(n, 0), real_t(-7)) << "node " << n;
            EXPECT_EQ(nxt.u(n, 1), real_t(-7)) << "node " << n;
            EXPECT_EQ(nxt.pi(n, 0), real_t(-7)) << "node " << n;
            EXPECT_EQ(nxt.pi(n, 1), real_t(-7)) << "node " << n;
            EXPECT_EQ(nxt.pi(n, 2), real_t(-7)) << "node " << n;
        }
    }
}

TEST(MomentBlockAssembly, CutLinksSplitByOwnerWithHaloWallMapping)
{
    const std::vector<domain::BlockDomain> domains = make_split_x_domains();
    const auto grid = make_grid(4, 2);
    const auto topology = make_topology(domains, domains, grid);
    const auto traits = make_boundary_traits();
    const moment_proj::MomentBlockProjector projector(topology, no_solids(), traits);

    std::vector<core::SurfaceData> links;
    links.push_back(make_link(idx2(1, 0, 4), idx2(2, 0, 4), 6, 2));
    links.push_back(make_link(idx2(0, 1, 4), idx2(0, 0, 4), 7, 1));
    links.push_back(make_link(idx2(2, 1, 4), idx2(1, 1, 4), 8, 3));

    auto partition = projector.partition_cut_links(links);
    ASSERT_TRUE(partition.ok()) << partition.error;
    ASSERT_TRUE(partition.links.size() == std::size_t(2));
    ASSERT_TRUE(partition.links[0].size() == std::size_t(2));
    ASSERT_TRUE(partition.links[1].size() == std::size_t(1));

    // Block 0 inner covers global x in [0, 2); its local memory x=2,3 maps to
    // global x=1,2 because of the halo offset.  The wall at global x=2 is the
    // right halo cell x=3 of block 0.
    EXPECT_EQ(partition.links[0][0].fluid_idx, Index(2));
    EXPECT_EQ(partition.links[0][0].wall_idx, Index(3));
    EXPECT_EQ(partition.links[0][0].zone_id, 2);
    EXPECT_EQ(partition.links[0][1].fluid_idx, Index(5));
    EXPECT_EQ(partition.links[0][1].wall_idx, Index(1));
    EXPECT_EQ(partition.links[0][1].zone_id, 1);

    // Block 1 offset is 2; the wall at global x=1 lands in its left halo x=0.
    EXPECT_EQ(partition.links[1][0].fluid_idx, Index(5));
    EXPECT_EQ(partition.links[1][0].wall_idx, Index(4));
    EXPECT_EQ(partition.links[1][0].zone_id, 3);

    auto orphan =
        projector.partition_cut_links({make_link(kOrphanFluidNode, 0, kOrphanWallNode, 0)});
    EXPECT_FALSE(orphan.ok());
    EXPECT_NE(orphan.error.find("outside every block interior"),
              std::string::npos);

    // Fluid in block 1, wall outside the block's memory in z.
    auto too_far = projector.partition_cut_links(
        {make_link(idx2(3, 0, 4), kFarFluidNode, kOrphanWallNode, 0)});
    EXPECT_FALSE(too_far.ok());
    EXPECT_NE(too_far.error.find("block 1"), std::string::npos);
    EXPECT_NE(too_far.error.find("halo"), std::string::npos);
}

TEST(MomentBlockAssembly, CutLinksPreserveSameTargetOrder)
{
    const std::vector<domain::BlockDomain> domains = make_split_x_domains();
    const auto grid = make_grid(4, 2);
    const auto topology = make_topology(domains, domains, grid);
    const auto traits = make_boundary_traits();
    const moment_proj::MomentBlockProjector projector(topology, no_solids(), traits);

    // Two walls act on the same fluid node; their addition order in the
    // moment space is the order in which the plan lists them.
    std::vector<core::SurfaceData> links;
    links.push_back(make_link(idx2(0, 1, 4), idx2(1, 0, 4), 3, 7));
    links.push_back(make_link(idx2(0, 1, 4), idx2(0, 0, 4), 1, 5));

    auto partition = projector.partition_cut_links(links);
    ASSERT_TRUE(partition.ok()) << partition.error;
    ASSERT_TRUE(partition.links[0].size() == std::size_t(2));
    EXPECT_EQ(partition.links[0][0].zone_id, 7);
    EXPECT_EQ(partition.links[0][0].direction, 3);
    EXPECT_EQ(partition.links[0][0].wall_idx, Index(2));
    EXPECT_EQ(partition.links[0][1].zone_id, 5);
    EXPECT_EQ(partition.links[0][1].direction, 1);
    EXPECT_EQ(partition.links[0][1].wall_idx, Index(1));
    EXPECT_TRUE(partition.links[1].empty());
}

TEST(MomentBlockAssembly, PeriodicSeamWallsMapIntoWrappedHalo)
{
    const std::vector<domain::BlockDomain> domains = make_split_x_domains();
    const auto grid = make_grid(4, 2, 1, /*per_x=*/true);
    const auto topology = make_topology(domains, domains, grid);
    const auto traits = make_boundary_traits();
    const moment_proj::MomentBlockProjector projector(topology, no_solids(), traits);

    // Periodic x seam: a fluid cell at global x=0 touches a wall at global
    // x=N-1, which lives in the owner block's left halo as the wrapped image
    // x=-1; the symmetric link from global x=N-1 touches x=0 in its right halo.
    std::vector<core::SurfaceData> links;
    links.push_back(make_link(idx2(0, 0, 4), idx2(3, 0, 4), 1, 4));
    links.push_back(make_link(idx2(3, 0, 4), idx2(0, 0, 4), 5, 6));

    auto partition = projector.partition_cut_links(links);
    ASSERT_TRUE(partition.ok()) << partition.error;
    ASSERT_TRUE(partition.links[0].size() == std::size_t(1));
    ASSERT_TRUE(partition.links[1].size() == std::size_t(1));

    // Block 0 memory x = global x + 1: fluid at global 0 is memory 1, and the
    // wrapped wall at global -1 is the left halo memory 0.
    EXPECT_EQ(partition.links[0][0].fluid_idx, Index(1));
    EXPECT_EQ(partition.links[0][0].wall_idx, Index(0));
    // Block 1 memory x = global x - 2 + 1: fluid at global 3 is memory 2 and
    // the wrapped wall at global 4 is the right halo memory 3.
    EXPECT_EQ(partition.links[1][0].fluid_idx, Index(2));
    EXPECT_EQ(partition.links[1][0].wall_idx, Index(3));
    EXPECT_EQ(partition.links[1][0].zone_id, 6);

    // A block memory wider than one periodic period has two images for the
    // same global coordinate, which must be reported instead of guessed.
    const domain::BlockDomain wide(0, 4, 2, 1, 1, 0, 0, 0, 0, 0, 0, false,
                                   false, false);
    const auto wide_grid = make_grid(2, 2, 1, true);
    const auto wide_topology = make_topology({wide}, {wide}, wide_grid);
    const auto ambiguous = wide_topology.local_block(0).to_memory(core::LatticeIndex{0, 0, 0});
    EXPECT_EQ(ambiguous.status, domain::MemoryLookupStatus::Ambiguous);
    const auto missing = wide_topology.local_block(0).to_memory(core::LatticeIndex{0, 7, 0});
    EXPECT_EQ(missing.status, domain::MemoryLookupStatus::NotFound);

    // The link layer keeps the ambiguity visible instead of mapping the wall
    // to whichever periodic image happened to be found last.
    const moment_proj::MomentBlockProjector wide_projector(wide_topology, no_solids(), traits);
    const auto ambiguous_links =
        wide_projector.partition_cut_links({make_link(idx2(0, 0, 2), idx2(1, 0, 2), 1, 0)});
    EXPECT_FALSE(ambiguous_links.ok());
    EXPECT_NE(ambiguous_links.error.find("more than one periodic image"),
              std::string::npos);
    EXPECT_NE(ambiguous_links.error.find("block 0"), std::string::npos);
}

TEST(MomentBlockAssembly, PartialLocalBlocksSkipRemoteNodes)
{
    const std::vector<domain::BlockDomain> domains = make_split_x_domains();
    const auto grid = make_grid(4, 2);
    const auto topology_b1 = make_topology(domains, {domains[1]}, grid);
    const auto topology_b0 = make_topology(domains, {domains[0]}, grid);
    const auto traits = make_boundary_traits();
    std::vector<std::vector<std::uint8_t>> solids(
        2, std::vector<std::uint8_t>(kSmallSolidNodeCount, 0));
    std::vector<std::uint8_t> solid_b1(kSmallSolidNodeCount, 0);
    std::vector<const std::vector<std::uint8_t> *> solid_ptrs_b1{&solid_b1};
    std::vector<const std::vector<std::uint8_t> *> solid_ptrs_b0{&solids[0]};
    const moment_proj::MomentBlockProjector projector_b1(topology_b1, solid_ptrs_b1, traits);
    const moment_proj::MomentBlockProjector projector_b0(topology_b0, solid_ptrs_b0, traits);

    std::vector<core::SurfaceData> links;
    links.push_back(make_link(idx2(0, 1, 4), idx2(0, 0, 4), 1, 1));
    links.push_back(make_link(idx2(2, 1, 4), idx2(1, 1, 4), 8, 3));
    links.push_back(make_link(idx2(3, 1, 4), idx2(2, 1, 4), 2, 5));

    // A rank owning only block 1 skips links owned by block 0 and keeps both
    // block 1 links in global order, remapped into block 1 memory.
    auto block1 = projector_b1.partition_cut_links(links);
    ASSERT_TRUE(block1.ok()) << block1.error;
    ASSERT_TRUE(block1.links.size() == std::size_t(1));
    ASSERT_TRUE(block1.links[0].size() == std::size_t(2));
    EXPECT_EQ(block1.links[0][0].fluid_idx, Index(5));
    EXPECT_EQ(block1.links[0][0].wall_idx, Index(4));
    EXPECT_EQ(block1.links[0][0].zone_id, 3);
    EXPECT_EQ(block1.links[0][1].fluid_idx, Index(6));
    EXPECT_EQ(block1.links[0][1].wall_idx, Index(5));
    EXPECT_EQ(block1.links[0][1].zone_id, 5);

    // A rank owning only block 0 keeps just the block 0 link.
    auto block0 = projector_b0.partition_cut_links(links);
    ASSERT_TRUE(block0.ok()) << block0.error;
    ASSERT_TRUE(block0.links.size() == std::size_t(1));
    ASSERT_TRUE(block0.links[0].size() == std::size_t(1));
    EXPECT_EQ(block0.links[0][0].fluid_idx, Index(5));
    EXPECT_EQ(block0.links[0][0].wall_idx, Index(1));
    EXPECT_EQ(block0.links[0][0].zone_id, 1);

    // A link whose fluid cell is covered by no block at all is still an error
    // even when the local block set is partial.
    auto orphan =
        projector_b1.partition_cut_links({make_link(kOrphanFluidNode, 0, kOrphanWallNode, 0)});
    EXPECT_FALSE(orphan.ok());
    EXPECT_NE(orphan.error.find("outside every block interior"),
              std::string::npos);

    const auto global_spec = make_symmetry_row_spec(4);

    // Projection with only block 1: block 0 nodes are skipped, block 1 nodes
    // and their velocities are remapped without an error.
    auto projected_b1 = projector_b1.project_boundary_spec(
        {"top", "Symmetry", opencal::BoundaryKind::Symmetry, &global_spec});
    ASSERT_TRUE(projected_b1.ok()) << projected_b1.error;
    ASSERT_TRUE(projected_b1.specs.size() == std::size_t(1));
    ASSERT_TRUE(projected_b1.specs[0].patch.size() == std::size_t(2));
    EXPECT_EQ(projected_b1.specs[0].patch[0].node, Index(5));
    EXPECT_EQ(projected_b1.specs[0].patch[0].donor, Index(1));
    EXPECT_EQ(projected_b1.specs[0].patch[1].node, Index(6));
    EXPECT_EQ(projected_b1.specs[0].patch[1].donor, Index(2));
    ASSERT_TRUE(projected_b1.specs[0].node_velocity.size() == std::size_t(2));
    EXPECT_EQ(projected_b1.specs[0].node_velocity[0][0], real_t(3));
    EXPECT_EQ(projected_b1.specs[0].node_velocity[1][0], real_t(4));

    // Projection with only block 0 keeps only the first two global nodes.
    auto projected_b0 = projector_b0.project_boundary_spec(
        {"top", "Symmetry", opencal::BoundaryKind::Symmetry, &global_spec});
    ASSERT_TRUE(projected_b0.ok()) << projected_b0.error;
    ASSERT_TRUE(projected_b0.specs.size() == std::size_t(1));
    ASSERT_TRUE(projected_b0.specs[0].patch.size() == std::size_t(2));
    EXPECT_EQ(projected_b0.specs[0].patch[0].node, Index(5));
    EXPECT_EQ(projected_b0.specs[0].patch[0].donor, Index(1));
    EXPECT_EQ(projected_b0.specs[0].patch[1].node, Index(6));
    EXPECT_EQ(projected_b0.specs[0].patch[1].donor, Index(2));
    EXPECT_EQ(projected_b0.specs[0].node_velocity[0][0], real_t(1));
    EXPECT_EQ(projected_b0.specs[0].node_velocity[1][0], real_t(2));

    // A patch node that no global block covers is still rejected, with the
    // same wording regardless of how many blocks the rank holds.
    boundaries::moment::BoundarySpec uncovered;
    uncovered.name = "Symmetry";
    uncovered.patch.push_back({kOrphanFluidNode, 0, false});
    auto uncovered_result = projector_b1.project_boundary_spec(
        {"top", "Symmetry", opencal::BoundaryKind::Symmetry, &uncovered});
    EXPECT_FALSE(uncovered_result.ok());
    EXPECT_NE(uncovered_result.error.find("outside every block interior"),
              std::string::npos);
}

TEST(MomentBlockAssembly, BoundaryProjectionSplitsAndRejectsCrossBlockDonor)
{
    const std::vector<domain::BlockDomain> domains = make_split_x_domains();
    const auto grid = make_grid(4, 2);
    const auto topology = make_topology(domains, domains, grid);
    const auto traits = make_boundary_traits();
    std::vector<std::vector<std::uint8_t>> solids(
        2, std::vector<std::uint8_t>(8, 0));
    std::vector<const std::vector<std::uint8_t> *> solid_ptrs{
        &solids[0], &solids[1]};
    const moment_proj::MomentBlockProjector projector(topology, solid_ptrs, traits);

    const auto global_spec = make_symmetry_row_spec(4);

    auto projection = projector.project_boundary_spec(
        {"top", "Symmetry", opencal::BoundaryKind::Symmetry, &global_spec});
    ASSERT_TRUE(projection.ok()) << projection.error;
    ASSERT_TRUE(projection.specs.size() == std::size_t(2));
    ASSERT_TRUE(projection.specs[0].patch.size() == std::size_t(2));
    ASSERT_TRUE(projection.specs[1].patch.size() == std::size_t(2));

    EXPECT_EQ(projection.specs[0].patch[0].node, Index(5));
    EXPECT_EQ(projection.specs[0].patch[0].donor, Index(1));
    EXPECT_TRUE(projection.specs[0].patch[0].has_donor);
    EXPECT_EQ(projection.specs[0].patch[1].node, Index(6));
    EXPECT_EQ(projection.specs[0].patch[1].donor, Index(2));
    ASSERT_TRUE(projection.specs[0].node_velocity.size() == std::size_t(2));
    EXPECT_EQ(projection.specs[0].node_velocity[0][0], real_t(1));
    EXPECT_EQ(projection.specs[0].node_velocity[1][0], real_t(2));

    EXPECT_EQ(projection.specs[1].patch[0].node, Index(5));
    EXPECT_EQ(projection.specs[1].patch[0].donor, Index(1));
    EXPECT_EQ(projection.specs[1].patch[1].node, Index(6));
    EXPECT_EQ(projection.specs[1].patch[1].donor, Index(2));
    ASSERT_TRUE(projection.specs[1].node_velocity.size() == std::size_t(2));
    EXPECT_EQ(projection.specs[1].node_velocity[0][0], real_t(3));
    EXPECT_EQ(projection.specs[1].node_velocity[1][0], real_t(4));

    // Patch node in block 0 whose donor falls in block 1's interior.  Every
    // condition that reads its donor must keep rejecting that geometry.
    boundaries::moment::BoundarySpec cross;
    cross.name = "PressureOutlet";
    boundaries::PatchNode p;
    p.node = idx2(1, 1, 4);
    p.donor = idx2(2, 1, 4);
    p.has_donor = true;
    cross.patch.push_back(p);

    for (const opencal::BoundaryKind kind :
         {opencal::BoundaryKind::ZeroGradientOutlet,
          opencal::BoundaryKind::ConvectiveOutlet,
          opencal::BoundaryKind::PressureOutlet,
          opencal::BoundaryKind::Symmetry})
    {
        SCOPED_TRACE(static_cast<int>(kind));
        auto rejected = projector.project_boundary_spec({"outlet", "Outlet", kind, &cross});
        EXPECT_FALSE(rejected.ok());
        EXPECT_NE(rejected.error.find("outlet"), std::string::npos);
        EXPECT_NE(rejected.error.find("block 0"), std::string::npos);
        EXPECT_NE(rejected.error.find("outside the block interior"),
                  std::string::npos);
    }

    // A solid donor is rejected for a condition that reads it.
    solids[0][1] = 1;
    auto solid_rejected = projector.project_boundary_spec(
        {"top", "Symmetry", opencal::BoundaryKind::Symmetry, &global_spec});
    EXPECT_FALSE(solid_rejected.ok());
    EXPECT_NE(solid_rejected.error.find("block 0"), std::string::npos);
    EXPECT_NE(solid_rejected.error.find("solid"), std::string::npos);

    // A velocity inlet overwrites the whole state and never reads the donor,
    // so a donor crossing into another block is accepted and cleared.
    boundaries::moment::BoundarySpec inlet;
    inlet.name = "VelocityInlet";
    inlet.velocity = {real_t(1), real_t(0), real_t(0)};
    inlet.patch.push_back(p);
    inlet.node_velocity.push_back({real_t(0.5), real_t(0), real_t(0)});
    EXPECT_FALSE(traits.reads_donor(opencal::BoundaryKind::VelocityInlet));
    EXPECT_TRUE(traits.reads_donor(opencal::BoundaryKind::PressureOutlet));

    // 新增边界种类只需注册特征，投影器无需改动。
    const opencal::BoundaryKind custom_kind = static_cast<opencal::BoundaryKind>(999);
    struct TraitsCleanup
    {
        ~TraitsCleanup()
        {
            boundaries::moment::moment_boundary_traits_registry().erase(kind);
        }
        opencal::BoundaryKind kind;
    } cleanup{custom_kind};
    EXPECT_THROW(traits.reads_donor(custom_kind), opencal::ConfigValidationFailed);
    boundaries::moment::register_moment_boundary_traits(custom_kind, {true, nullptr});
    const boundaries::moment::BoundaryKindTraitsTable extended = make_boundary_traits();
    EXPECT_TRUE(extended.reads_donor(custom_kind));
    auto inlet_projection = projector.project_boundary_spec(
        {"inlet", "VelocityInlet", opencal::BoundaryKind::VelocityInlet, &inlet});
    ASSERT_TRUE(inlet_projection.ok()) << inlet_projection.error;
    ASSERT_TRUE(inlet_projection.specs[0].patch.size() == std::size_t(1));
    EXPECT_EQ(inlet_projection.specs[0].patch[0].node, Index(6));
    EXPECT_FALSE(inlet_projection.specs[0].patch[0].has_donor);
    EXPECT_EQ(inlet_projection.specs[0].patch[0].donor, Index(0));
    ASSERT_TRUE(inlet_projection.specs[0].node_velocity.size() == std::size_t(1));
    EXPECT_EQ(inlet_projection.specs[0].node_velocity[0][0], real_t(0.5));
    EXPECT_TRUE(inlet_projection.specs[1].patch.empty());

    // The same inlet with a solid donor in its own block is also accepted.
    solids[0][5] = 1;
    inlet.patch[0].donor = idx2(0, 1, 4);
    auto solid_inlet = projector.project_boundary_spec(
        {"inlet", "VelocityInlet", opencal::BoundaryKind::VelocityInlet, &inlet});
    ASSERT_TRUE(solid_inlet.ok()) << solid_inlet.error;
    ASSERT_TRUE(solid_inlet.specs[0].patch.size() == std::size_t(1));
    EXPECT_FALSE(solid_inlet.specs[0].patch[0].has_donor);
    EXPECT_EQ(solid_inlet.specs[0].patch[0].donor, Index(0));

    // A donor-reading condition whose patch entry carries no donor keeps an
    // empty donor rather than a stale global index.
    boundaries::moment::BoundarySpec no_donor;
    no_donor.name = "Symmetry";
    no_donor.patch.push_back({idx2(1, 1, 4), Index(3), false});
    auto no_donor_projection = projector.project_boundary_spec(
        {"wall", "Symmetry", opencal::BoundaryKind::Symmetry, &no_donor});
    ASSERT_TRUE(no_donor_projection.ok()) << no_donor_projection.error;
    ASSERT_TRUE(no_donor_projection.specs[0].patch.size() == std::size_t(1));
    EXPECT_FALSE(no_donor_projection.specs[0].patch[0].has_donor);
    EXPECT_EQ(no_donor_projection.specs[0].patch[0].donor, Index(0));

    // A periodic-seam donor that stays on the node's own block is accepted;
    // a wrapped image in the owner's halo is still outside the interior.
    boundaries::moment::BoundarySpec seam;
    seam.name = "Symmetry";
    seam.patch.push_back({idx2(0, 1, 4), idx2(3, 1, 4), true});
    const auto periodic_topology = make_topology(domains, domains, make_grid(4, 2, 1, true));
    const moment_proj::MomentBlockProjector periodic_projector(periodic_topology, solid_ptrs,
                                                               traits);
    auto seam_projection = periodic_projector.project_boundary_spec(
        {"seam", "Symmetry", opencal::BoundaryKind::Symmetry, &seam});
    EXPECT_FALSE(seam_projection.ok());
    EXPECT_NE(seam_projection.error.find("outside the block interior"),
              std::string::npos);
}

TEST(MomentBlockAssembly, TopologyRejectsInvalidDecomposition)
{
    const std::vector<domain::BlockDomain> domains = make_split_x_domains();
    const auto grid = make_grid(4, 2);

    EXPECT_NO_THROW(make_topology(domains, domains, grid));

    const auto duplicate_global =
        topology_error([&]() { make_topology({domains[0], domains[0]}, {domains[0]}, grid); });
    EXPECT_NE(duplicate_global.find("appears more than once"),
              std::string::npos);

    const auto unknown_local = topology_error(
        [&]() { make_topology({domains[0]}, {domains[0], domains[1]}, make_grid(2, 2)); });
    EXPECT_NE(unknown_local.find("missing from the global block set"),
              std::string::npos);

    const domain::BlockDomain reshaped(0, 4, 3, 1, 1, 0, 0, 0, 0, 0, 0, false,
                                       false, false);
    const auto geometry_mismatch =
        topology_error([&]() { make_topology({domains[0]}, {reshaped}, grid); });
    EXPECT_NE(geometry_mismatch.find("disagrees with the geometry"),
              std::string::npos);

    EXPECT_THROW(domain::GridGeometry(0, 2, 1), std::exception);
}

TEST(MomentBlockAssembly, PressureOutletValidationUsesBlockInterior)
{
    const domain::BlockDomain block_domain(0, 4, 2, 1, 1, 0, 0, 0, 0, 0, 0, false, false, false);
    const auto topology = make_topology({block_domain}, {block_domain}, make_grid(2, 2, 1));
    const auto traits = make_boundary_traits();
    std::vector<std::uint8_t> solid(kSmallSolidNodeCount, 0);
    std::vector<const std::vector<std::uint8_t> *> solid_ptrs{&solid};
    const moment_proj::MomentBlockProjector projector(topology, solid_ptrs, traits);
    const auto validate_with = [](const moment_proj::MomentBlockProjector &candidate,
                                  const boundaries::moment::BoundarySpec &spec,
                                  const domain::FlagField *flags)
    {
        const moment_proj::BoundaryValidationRequest request{
            0, "outlet", "PressureOutlet", opencal::BoundaryKind::PressureOutlet, &spec, flags};
        return candidate.validation_error(request);
    };
    const auto validate =
        [&](const boundaries::moment::BoundarySpec &spec, const domain::FlagField *flags)
    { return validate_with(projector, spec, flags); };

    boundaries::moment::BoundarySpec outside;
    outside.rho = 1;
    outside.patch.push_back({1, 3, true});
    const std::string outside_error = validate(outside, nullptr);
    EXPECT_NE(outside_error.find("block 0"), std::string::npos);
    EXPECT_NE(outside_error.find("outside the block interior"),
              std::string::npos);

    std::vector<std::uint8_t> solid_donor = solid;
    solid_donor[2] = 1;
    std::vector<const std::vector<std::uint8_t> *> solid_donor_ptrs{&solid_donor};
    const moment_proj::MomentBlockProjector donor_projector(topology, solid_donor_ptrs, traits);
    boundaries::moment::BoundarySpec donor_solid;
    donor_solid.rho = 1;
    donor_solid.patch.push_back({1, 2, true});
    const std::string solid_error = validate_with(donor_projector, donor_solid, nullptr);
    EXPECT_NE(solid_error.find("solid"), std::string::npos);

    boundaries::moment::BoundarySpec multi_layer;
    multi_layer.rho = 1;
    multi_layer.patch.push_back({1, 2, true});
    multi_layer.patch.push_back({2, 1, true});
    const std::string patch_error = validate(multi_layer, nullptr);
    EXPECT_NE(patch_error.find("patch node"), std::string::npos);
    EXPECT_NE(patch_error.find("multi-layer"), std::string::npos);

    domain::FlagField flags(8);
    flags.set_flag(2, opencal::NodeFlag::INLET_VELOCITY);
    boundaries::moment::BoundarySpec non_wall_donor;
    non_wall_donor.rho = 1;
    non_wall_donor.patch.push_back({1, 2, true});
    const std::string flag_error = validate(non_wall_donor, &flags);
    EXPECT_NE(flag_error.find("non-wall boundary patch node"),
              std::string::npos);

    // A periodic node is streamed like an interior cell; its wrap lives in the
    // kernel grid flags, not in a boundary sweep, so it is a valid donor.
    flags.set_flag(2, opencal::NodeFlag::PERIODIC);
    EXPECT_TRUE(validate(non_wall_donor, &flags).empty());

    flags.set_flag(2, opencal::NodeFlag::FLUID);
    boundaries::moment::BoundarySpec valid;
    valid.rho = 1;
    valid.patch.push_back({1, 2, true});
    EXPECT_TRUE(validate(valid, &flags).empty());

    for (const real_t rho : {real_t(0), real_t(-1)})
    {
        boundaries::moment::BoundarySpec bad_density = valid;
        bad_density.rho = rho;
        const std::string rho_error = validate(bad_density, &flags);
        EXPECT_NE(rho_error.find("positive density target"),
                  std::string::npos);
    }
}

TEST(MomentBlockAssembly, SingleBlockMatchesSerialEngineBitwise)
{
    const int nx = 8, ny = 6;
    const Index nodes = static_cast<Index>(nx) * ny;

    std::vector<std::uint8_t> solid(nodes, 0);
    for (int x = 0; x < nx; ++x)
    {
        solid[idx2(x, 0, nx)] = 1;
        solid[idx2(x, ny - 1, nx)] = 1;
    }
    solid[idx2(3, 2, nx)] = 1;
    solid[idx2(5, 3, nx)] = 1;

    std::vector<core::SurfaceData> links;
    for (Index wall = 0; wall < nodes; ++wall)
    {
        if (!solid[wall])
            continue;
        const int wx = static_cast<int>(wall % nx);
        const int wy = static_cast<int>(wall / nx);
        for (int i = 0; i < D2::Q; ++i)
        {
            const int fx = wx + D2::c_at(i, 0);
            const int fy = wy + D2::c_at(i, 1);
            if (fx < 0 || fx >= nx || fy < 0 || fy >= ny)
                continue;
            const Index fluid = idx2(fx, fy, nx);
            if (solid[fluid])
                continue;
            links.push_back(make_link(fluid, wall, i,
                                      static_cast<std::int16_t>(i % 2)));
        }
    }
    ASSERT_FALSE(links.empty());

    const real_t omega = real_t(1.7);
    Kernel2D::Grid grid;
    grid.nx = nx;
    grid.ny = ny;
    grid.nz = 1;
    grid.periodic = {false, false, false};

    auto old_storage = std::make_shared<Storage2D>(nodes);
    auto new_storage = std::make_shared<Storage2D>(nodes);
    fill_state(*old_storage, nodes, solid);
    fill_state(*new_storage, nodes, solid);

    auto old_engine = std::make_unique<Engine2D>(grid, solid, links,
                                                 old_storage, omega);

    domain::BlockDomain block_domain(0, nx, ny, 1, 0, 0, 0, 0, 0, 0, 0, false, false, false);
    auto block =
        std::make_unique<Engine2D::block_t>(block_domain, grid, solid, links, new_storage, omega);

    std::vector<std::uint8_t> mask(nodes, 0);
    for (Index n = 0; n < nodes; ++n)
    {
        if (solid[n])
            continue;
        const int x = static_cast<int>(n % nx);
        const int y = static_cast<int>((n / nx) % ny);
        if (x == 0 || x == nx - 1 || y == 0 || y == ny - 1)
            continue;
        mask[n] = 1;
    }
    block->kernel->set_owned_mask(mask);
    block->update_nodes = block->kernel->interior_nodes();
    std::size_t zones = 0;
    for (const core::SurfaceData &link : links)
        zones = std::max(zones, static_cast<std::size_t>(link.zone_id) + 1);
    block->wall_force.zones.resize(zones);
    block->zone_wall_velocity.assign(zones, std::array<real_t, 2>{});

    std::vector<std::unique_ptr<Engine2D::block_t>> blocks;
    blocks.push_back(std::move(block));
    opencal::GridSpec global_grid;
    global_grid.Nx = nx;
    global_grid.Ny = ny;
    global_grid.Nz = 1;
    auto new_engine = std::make_unique<Engine2D>(
        global_grid, std::move(blocks), nullptr, omega);

    EXPECT_EQ(new_engine->interior_nodes(), old_engine->interior_nodes());

    for (int step = 0; step < 12; ++step)
    {
        for (Engine2D *engine : {old_engine.get(), new_engine.get()})
        {
            engine->begin_step();
            engine->collide_emit_pass();
            engine->exchange_stage();
            engine->stream_commit_pass();
            engine->swap_stage();
        }
    }

    auto old_view = old_engine->current_view();
    auto new_view = new_engine->current_view();
    constexpr int n_components = View2D::num_components();
    for (int c = 0; c < n_components; ++c)
    {
        const std::size_t bytes = static_cast<std::size_t>(nodes) *
                                  sizeof(core::real_t);
        EXPECT_EQ(std::memcmp(old_view.component_data(c),
                              new_view.component_data(c), bytes),
                  0)
            << "component " << c << " differs after stepping";
    }
}

TEST(MomentBlockAssembly, DeviceBlockSizeValidationRunsAtConstruction)
{
    const auto traits = make_boundary_traits();
    const domain::BlockDomain flat(
        0, 4, 2, 1, 0, 0, 0, 0, 0, 0, 0, false, false, false);
    {
        const auto topology = make_topology({flat}, {flat}, make_grid(4, 2));
        EXPECT_NO_THROW(moment_proj::MomentBlockProjector(topology, no_solids(), traits,
                                                          opencal::BackendKind::Cuda));
    }

    const domain::BlockDomain haloed(
        0, 5, 2, 1, 1, 0, 0, 0, 0, 0, 0, false, false, false);
    // A single halo block is valid: halo exchange and the owned mask are
    // handled on the device path.
    {
        const auto topology = make_topology({haloed}, {haloed}, make_grid(3, 2));
        EXPECT_NO_THROW(moment_proj::MomentBlockProjector(topology, no_solids(), traits,
                                                          opencal::BackendKind::Cuda));
    }

    const std::vector<domain::BlockDomain> split = make_split_x_domains();
    {
        const auto topology = make_topology(split, split, make_grid(4, 2));
        EXPECT_NO_THROW(moment_proj::MomentBlockProjector(topology, no_solids(), traits,
                                                          opencal::BackendKind::Cuda));
    }

    const domain::BlockDomain uneven_a(0, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, false, false, false);
    const domain::BlockDomain uneven_b(1, 4, 2, 1, 1, 0, 0, 3, 0, 0, 0, false, false, false);
    const auto uneven_grid = make_grid(5, 2);
    const auto uneven_topology =
        make_topology({uneven_a, uneven_b}, {uneven_a}, uneven_grid, {0, 0});
    const auto expect_layout_error = [&](const domain::DecompositionTopology &topology)
    {
        std::string message;
        try
        {
            const moment_proj::MomentBlockProjector projector(topology, no_solids(), traits,
                                                              opencal::BackendKind::Cuda);
            ADD_FAILURE() << "expected the Cuda layout validation to reject uneven blocks";
        }
        catch (const opencal::ConfigValidationFailed &error)
        {
            message = error.what();
        }
        EXPECT_FALSE(message.empty());
        EXPECT_NE(message.find("identical local dimensions"), std::string::npos) << message;
        EXPECT_NE(message.find("block 0"), std::string::npos) << message;
        EXPECT_NE(message.find("block 1"), std::string::npos) << message;
        EXPECT_NE(message.find("rank 0"), std::string::npos) << message;
        return message;
    };
    const std::string uneven_error = expect_layout_error(uneven_topology);

    // Unequal layouts are rejected on the CPU path too only when the device
    // backend is requested; the CPU backend permits uneven local blocks.
    EXPECT_NO_THROW(moment_proj::MomentBlockProjector(uneven_topology, no_solids(), traits));

    // A rank with a different local block count sees the same global layout
    // and therefore the same rejection as its peers.
    const auto topology_rank0 =
        make_topology({uneven_a, uneven_b}, {uneven_a}, uneven_grid, {0, 0});
    const auto topology_rank1 =
        make_topology({uneven_a, uneven_b}, {uneven_b}, uneven_grid, {0, 0});
    EXPECT_EQ(expect_layout_error(topology_rank0), uneven_error);
    EXPECT_EQ(expect_layout_error(topology_rank1), uneven_error);

    // Unequal sizes on different ranks are allowed: each rank's own blocks
    // are uniform.
    const auto other_topology =
        make_topology({uneven_a, uneven_b}, {uneven_b}, uneven_grid, {0, 1});
    EXPECT_NO_THROW(moment_proj::MomentBlockProjector(other_topology, no_solids(), traits,
                                                      opencal::BackendKind::Cuda));
}

TEST(MomentBlockAssembly, ProjectorValidatesSolidViewsAtConstruction)
{
    const std::vector<domain::BlockDomain> domains = make_split_x_domains();
    const auto topology = make_topology(domains, domains, make_grid(4, 2));
    const auto traits = make_boundary_traits();
    std::vector<std::uint8_t> solid_a(kSmallSolidNodeCount, 0);
    std::vector<std::uint8_t> solid_b(kSmallSolidNodeCount, 0);
    std::vector<const std::vector<std::uint8_t> *> valid{&solid_a, &solid_b};
    EXPECT_NO_THROW(moment_proj::MomentBlockProjector projector(topology, valid, traits));

    std::vector<const std::vector<std::uint8_t> *> wrong_count{&solid_a};
    EXPECT_THROW(moment_proj::MomentBlockProjector(topology, wrong_count, traits),
                 opencal::ConfigValidationFailed);

    std::vector<const std::vector<std::uint8_t> *> missing{&solid_a, nullptr};
    EXPECT_THROW(moment_proj::MomentBlockProjector(topology, missing, traits),
                 opencal::ConfigValidationFailed);

    std::vector<std::uint8_t> short_solid(kSmallSolidNodeCount - 1, 0);
    std::vector<const std::vector<std::uint8_t> *> too_short{&solid_a, &short_solid};
    EXPECT_THROW(moment_proj::MomentBlockProjector(topology, too_short, traits),
                 opencal::ConfigValidationFailed);

    // 空 solids 列表是显式的无固体模式：可用于纯拓扑查询，但需要固体掩码
    // 的边界投影/校验必须显式报错而不是静默跳过。
    const moment_proj::MomentBlockProjector no_solid_projector(topology, no_solids(), traits);
    boundaries::moment::BoundarySpec donor_spec;
    donor_spec.name = "outlet";
    donor_spec.patch.push_back({1, 0, true});
    const auto projection = no_solid_projector.project_boundary_spec(
        {"outlet", "PressureOutlet", opencal::BoundaryKind::PressureOutlet, &donor_spec});
    EXPECT_FALSE(projection.ok());
    EXPECT_NE(projection.error.find("solid mask is unavailable"), std::string::npos);
}

TEST(MomentBlockAssembly, DeviceBackendAcceptsHaloBlock)
{
    const domain::BlockDomain block_domain(0, 4, 2, 1, 1, 0, 0, 0, 0, 0, 0, false, false, false);
    Kernel2D::Grid grid;
    grid.nx = static_cast<int>(block_domain.nx());
    grid.ny = static_cast<int>(block_domain.ny());
    grid.nz = static_cast<int>(block_domain.nz());
    grid.periodic = {false, false, false};
    std::vector<std::uint8_t> solid(static_cast<std::size_t>(block_domain.total_nodes()), 0);
    std::vector<core::SurfaceData> links;
    std::vector<std::unique_ptr<Engine2D::block_t>> blocks;
    blocks.push_back(std::make_unique<Engine2D::block_t>(block_domain, grid, std::move(solid),
                                                         std::move(links), kRelaxationOmega));
    opencal::GridSpec global;
    global.Nx = 2;
    global.Ny = 2;
    global.Nz = 1;
    Engine2D engine(global, std::move(blocks), nullptr, kRelaxationOmega);

    std::string error;
    if (!engine.enable_gpu(error))
    {
        EXPECT_EQ(error.find("halo"), std::string::npos) << error;
        EXPECT_EQ(error.find("several local blocks"), std::string::npos)
            << error;
        EXPECT_EQ(error.find("same local dimensions"), std::string::npos)
            << error;
        GTEST_SKIP() << error;
    }
    EXPECT_TRUE(engine.uses_gpu());
}

TEST(MomentBlockAssembly, DeviceBackendRejectsUnequalLocalBlocks)
{
    const domain::BlockDomain block_domain(0, 4, 2, 1, 1, 0, 0, 0, 0, 0, 0, false, false, false);
    const domain::BlockDomain uneven(
        1, 5, 2, 1, 1, 0, 0, 2, 0, 0, 0, false, false, false);
    auto make_block = [](const domain::BlockDomain &domain) {
        Kernel2D::Grid grid;
        grid.nx = static_cast<int>(domain.nx());
        grid.ny = static_cast<int>(domain.ny());
        grid.nz = static_cast<int>(domain.nz());
        grid.periodic = {false, false, false};
        std::vector<std::uint8_t> solid(
            static_cast<std::size_t>(domain.total_nodes()), 0);
        std::vector<core::SurfaceData> links;
        return std::make_unique<Engine2D::block_t>(
            domain, grid, std::move(solid), std::move(links), real_t(1.9));
    };
    std::vector<std::unique_ptr<Engine2D::block_t>> blocks;
    blocks.push_back(make_block(block_domain));
    blocks.push_back(make_block(uneven));
    opencal::GridSpec global;
    global.Nx = 4;
    global.Ny = 2;
    global.Nz = 1;
    Engine2D engine(global, std::move(blocks), nullptr, real_t(1.9));

    std::string error;
    EXPECT_FALSE(engine.enable_gpu(error));
    EXPECT_FALSE(engine.uses_gpu());
    EXPECT_NE(error.find("same local dimensions"), std::string::npos) << error;
    EXPECT_NE(error.find("block 1"), std::string::npos) << error;
}

TEST(MomentBlockAssembly, KernelConsumesPackedBlockTransform)
{
    using Lattice = core::lattice::D3Q27;
    using Kernel = kernel_ns::MomentRelaxationKernel<Lattice, real_t, real_t>;

    domain::BlockTransform transform;
    transform.origin_x = -2;
    transform.origin_y = -3;
    transform.origin_z = -4;
    transform.halo_x = 1;
    transform.halo_y = 1;
    transform.halo_z = 1;
    transform.nx = 4;
    transform.ny = 3;
    transform.nz = 4;
    constexpr int kGlobalExtentX = 8;
    constexpr int kGlobalExtentY = 6;
    constexpr int kGlobalExtentZ = 6;
    transform.global_nx = kGlobalExtentX;
    transform.global_ny = kGlobalExtentY;
    transform.global_nz = kGlobalExtentZ;
    transform.periodic_mask = kMixedPeriodicMask;

    Kernel::Grid grid;
    grid.nx = transform.nx;
    grid.ny = transform.ny;
    grid.nz = transform.nz;
    grid.periodic = {false, false, false};
    grid.transform = transform;

    std::vector<std::uint8_t> solid(
        static_cast<std::size_t>(transform.nx * transform.ny * transform.nz), 0);
    Kernel kernel(grid, core::span<const std::uint8_t>(solid.data(), solid.size()),
                  kKernelRelaxationOmega);

    const domain::BlockTransform &stored = kernel.grid().transform;
    EXPECT_EQ(stored.origin_x, -2);
    EXPECT_EQ(stored.origin_y, -3);
    EXPECT_EQ(stored.origin_z, -4);
    EXPECT_EQ(stored.halo_x, 1);
    EXPECT_EQ(stored.halo_y, 1);
    EXPECT_EQ(stored.halo_z, 1);
    EXPECT_EQ(stored.nx, 4);
    EXPECT_EQ(stored.ny, 3);
    EXPECT_EQ(stored.nz, 4);
    EXPECT_TRUE(stored.periodic(0));
    EXPECT_FALSE(stored.periodic(1));
    EXPECT_TRUE(stored.periodic(2));
    EXPECT_EQ(stored.global_nx, 8);
    EXPECT_EQ(stored.global_ny, 6);
    EXPECT_EQ(stored.global_nz, 6);
    EXPECT_FALSE(stored.wraps_within_block(0));
    EXPECT_FALSE(stored.wraps_within_block(2));
    EXPECT_EQ(kernel.grid().nx, 4);
    EXPECT_EQ(kernel.grid().ny, 3);
    EXPECT_EQ(kernel.grid().nz, 4);
    EXPECT_FALSE(kernel.grid().periodic[0]);
    EXPECT_FALSE(kernel.grid().periodic[1]);
    EXPECT_FALSE(kernel.grid().periodic[2]);

    Kernel::Grid incomplete;
    incomplete.transform.nx = 4;
    incomplete.transform.ny = 0;
    incomplete.transform.nz = 2;
    std::vector<std::uint8_t> incomplete_solid(4 * 2, 0);
    EXPECT_THROW(
        Kernel(incomplete,
               core::span<const std::uint8_t>(incomplete_solid.data(), incomplete_solid.size()),
               kKernelRelaxationOmega),
        std::invalid_argument);

    Kernel::Grid missing_global = grid;
    missing_global.transform.global_nx = 0;
    EXPECT_THROW(
        Kernel(missing_global,
               core::span<const std::uint8_t>(incomplete_solid.data(), incomplete_solid.size()),
               kKernelRelaxationOmega),
        std::invalid_argument);

    Kernel::Grid mismatched_extents = grid;
    mismatched_extents.nx = transform.nx + 1;
    std::vector<std::uint8_t> mismatch_solid(
        static_cast<std::size_t>((transform.nx + 1) * transform.ny * transform.nz), 0);
    EXPECT_THROW(
        Kernel(mismatched_extents,
               core::span<const std::uint8_t>(mismatch_solid.data(), mismatch_solid.size()),
               kKernelRelaxationOmega),
        std::invalid_argument);
}
