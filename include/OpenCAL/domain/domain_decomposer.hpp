#pragma once
// ============================================================================
//  domain_decomposer.hpp — Generate a BlockForest from global grid specs
// ============================================================================
//
//  DomainDecomposer takes global grid dimensions and a decomposition spec
//  (Bx × By × Bz block grid, halo radius) and produces a BlockForest with
//  all blocks created and full velocity-direction adjacency populated.
//
//  The decomposition is *block-uniform*: each block has roughly the same
//  number of inner nodes, with remainder nodes distributed across the first
//  few blocks in each dimension.

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block_forest.hpp>

#include <array>
#include <memory>

namespace opencal::domain
{

    // ============================================================================
    //  BlockDecompositionSpec
    // ============================================================================

    struct BlockDecompositionSpec
    {
        /// Number of blocks in each dimension (Bx × By × Bz).
        std::array<int, 3> blocks = {1, 1, 1};

        /// Width of the ghost / halo layer on each side of a block.
        core::Index halo_radius = 1;

        /// Periodic wrapping per axis.  When true and the axis is decomposed
        /// (blocks[i] > 1), block-level adjacency wraps around: block 0's left
        /// neighbour is block (B-1), and block (B-1)'s right neighbour is block 0.
        /// This ensures MPI halo exchanges cover the periodic boundary correctly.
        bool per_x = false;
        bool per_y = false;
        bool per_z = false;
    };

    /// Static two-level refinement region.
    ///
    /// The refined region is a box of coarse (level-0) cells
    /// `[coarse_min, coarse_max)` on every axis.  Fine blocks are created at twice
    /// the base resolution (ratio = 2) over that box, with a ghost layer on every
    /// axis where the box does not reach the domain boundary or is split into
    /// multiple fine blocks.
    struct RefinementSpec
    {
        bool enabled = false;
        std::array<int, 3> coarse_min{0, 0, 0};
        std::array<int, 3> coarse_max{0, 0, 0};
        int ratio = 2;
    };

    // ============================================================================
    //  DomainDecomposer
    // ============================================================================

    class DomainDecomposer
    {
      public:
        /// Generate a uniform block decomposition.
        ///
        /// @param global_Nx,global_Ny,global_Nz  Full-domain grid dimensions
        ///                                       (without halo).
        /// @param spec  Block count per axis + halo radius.
        /// @return      Populated BlockForest with blocks and full adjacency.
        static BlockForest generate_uniform(core::Index global_Nx, core::Index global_Ny,
                                            core::Index global_Nz,
                                            const BlockDecompositionSpec &spec);

        /// Generate a static two-level block forest.
        ///
        /// Level-0 blocks cover the whole domain exactly like generate_uniform().
        /// Level-1 blocks cover the refinement box at `ratio` times the base
        /// resolution; their offsets are expressed in fine-grid coordinates.  Fine
        /// blocks receive a halo layer on every axis where the refinement box has
        /// a coarse-only neighbour or is decomposed into several fine blocks.
        static BlockForest generate_hierarchical(core::Index global_Nx, core::Index global_Ny,
                                                 core::Index global_Nz,
                                                 const BlockDecompositionSpec &spec,
                                                 const RefinementSpec &refinement);

      private:
        /// Compute the inner (non-halo) extent for one axis.
        /// Distributes remainder nodes to earlier blocks.
        static void compute_axis_partition(core::Index global_N, int num_blocks, int block_idx,
                                           core::Index &out_offset, core::Index &out_inner_count);
    };

} // namespace opencal::domain
