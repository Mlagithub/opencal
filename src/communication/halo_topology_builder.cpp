// ============================================================================
//  halo_topology_builder.cpp — Face-node identification from BlockForest adjacency
// ============================================================================

#include <OpenCAL/communication/halo_topology_builder.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/io/logger.hpp>

#include <algorithm>
#include <unordered_map>

namespace opencal::communication
{

    // Direction -> Cartesian offset mapping is provided by
    // get_lattice_offset() in core/lattice_defs.hpp, which dispatches
    // on the concrete lattice type to return the correct offsets.

    // ============================================================================
    //  identify_face_nodes
    // ============================================================================

    void HaloTopologyBuilder::identify_face_nodes(const domain::BlockDomain &block,
                                                  LatticeTag lattice_tag, int direction,
                                                  std::vector<core::Index> &out_send,
                                                  std::vector<core::Index> &out_recv)
    {
        const core::LatticeIndex offset = lattice_offset(lattice_tag, direction);
        if (offset.x == 0 && offset.y == 0 && offset.z == 0)
            return; // rest particle — no face

        const domain::GridGeometry memory_grid(block.nx(), block.ny(), block.nz());

        // Delegate face-layer range computation to BlockDomain
        auto fe = block.face_extent(offset);

        core::Index face_nodes = fe.send_box.volume();
        out_send.reserve(out_send.size() + face_nodes);
        out_recv.reserve(out_recv.size() + face_nodes);

        // Row-major traversal: z -> y -> x
        for (int iz = fe.send_box.lo.z; iz < fe.send_box.hi.z; ++iz)
            for (int iy = fe.send_box.lo.y; iy < fe.send_box.hi.y; ++iy)
                for (int ix = fe.send_box.lo.x; ix < fe.send_box.hi.x; ++ix)
                    out_send.push_back(memory_grid.flat_index(core::LatticeIndex{ix, iy, iz}));

        for (int iz = fe.recv_box.lo.z; iz < fe.recv_box.hi.z; ++iz)
            for (int iy = fe.recv_box.lo.y; iy < fe.recv_box.hi.y; ++iy)
                for (int ix = fe.recv_box.lo.x; ix < fe.recv_box.hi.x; ++ix)
                    out_recv.push_back(memory_grid.flat_index(core::LatticeIndex{ix, iy, iz}));
    }

    // ============================================================================
    //  build
    // ============================================================================

    std::vector<MpiBlockInfo> HaloTopologyBuilder::build(
        const domain::BlockForest &forest,
        const std::vector<std::vector<core::Index>> &rank_to_blocks, LatticeTag lattice_tag)
    {
        int max_lattice_directions = lattice_q(lattice_tag);

        // Build block_id -> owner_rank lookup
        std::unordered_map<core::Index, int> block_to_rank;
        for (int r = 0; r < static_cast<int>(rank_to_blocks.size()); ++r)
            for (core::Index bid : rank_to_blocks[static_cast<std::size_t>(r)])
                block_to_rank[bid] = r;

        const auto &blocks = forest.blocks();
        std::vector<MpiBlockInfo> result;
        result.reserve(blocks.size());

        for (auto &b : blocks)
        {
            MpiBlockInfo info{*b, block_to_rank.at(b->block_id()), {}};
            info.lattice_tag =
                lattice_tag; // single source of truth for halo direction interpretation

            // Iterate over lattice directions up to the Q.
            for (int dir = 0; dir < max_lattice_directions; ++dir)
            {
                // Map the lattice direction to D3Q27 index to query neighbor in forest
                const core::LatticeIndex offset = lattice_offset(lattice_tag, dir);
                const int d3q27_dir = lattice_direction_from_offset(LatticeTag::D3Q27, offset);

                core::Index neighbor = static_cast<core::Index>(-1);
                if (d3q27_dir >= 0)
                {
                    neighbor = forest.get_neighbor_block(b->block_id(), d3q27_dir);
                }

                if (neighbor == static_cast<core::Index>(-1))
                    continue; // domain boundary — handled by physical BCs

                auto nbr_it = block_to_rank.find(neighbor);
                if (nbr_it == block_to_rank.end())
                    continue; // shouldn't happen

                int nbr_rank = nbr_it->second;

                MpiBlockInfo::DirectionalHalo halo;
                halo.direction = dir;
                halo.neighbor_block = domain::BlockId::from_index(neighbor);
                halo.neighbor_rank = nbr_rank;

                // Identify send/recv nodes for this direction
                identify_face_nodes(*b, lattice_tag, dir, halo.send_nodes, halo.recv_nodes);

                // Check for AMR resolution ratio via octree.
                // resolution_ratio = neighbor_resolution / my_resolution,
                // stored as a rational pair (numerator, denominator).
                core::Index parent_id = forest.parent_id_of(b->block_id());
                if (parent_id == neighbor)
                {
                    // I am a child of the neighbour -> neighbour is COARSER.
                    // neighbor_res / my_res = coarse / fine = 1/2.
                    halo.resolution_ratio = 1;
                    halo.resolution_denom = 2;
                }
                else
                {
                    const auto &children = forest.child_ids_of(b->block_id());
                    if (std::find(children.begin(), children.end(), neighbor) != children.end())
                    {
                        // I am the parent -> neighbour is FINER.
                        // neighbor_res / my_res = fine / coarse = 2/1.
                        halo.resolution_ratio = 2;
                        halo.resolution_denom = 1;
                    }
                    else
                    {
                        // Same resolution.
                        halo.resolution_ratio = 1;
                        halo.resolution_denom = 1;
                    }
                }

                // 跨 rank 的方向走通信；同 rank 的邻居留在 local_halos 里，由
                // 交换器在内存中直接拷贝——一个 rank 多块时这些 ghost 层同样要填。
                if (nbr_rank != info.owner_rank)
                    info.communication_halos[dir] = std::move(halo);
                else
                    info.local_halos[dir] = std::move(halo);
            }

            result.push_back(std::move(info));
        }

        OPENCAL_DEBUG("HaloTopologyBuilder: built ", result.size(), " MpiBlockInfo entries");
        return result;
    }

} // namespace opencal::communication
