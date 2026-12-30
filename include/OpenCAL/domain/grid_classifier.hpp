#pragma once
// ============================================================================
//  grid_classifier.hpp — Unified grid-point classification
// ============================================================================
//
//  GridClassifier replaces three scattered pieces of logic with a single
//  pass over all allocated nodes:
//    1. MPI ghost-cell identification (was in compile_mpi_local_data)
//    2. inner/outer FLUID split (was build_inner_outer_lattice)
//    3. MPI boundary adjacency reclassification (was reclassify_inner_to_outer)
//
//  Stage 1 (classify_points) is non-templated and determines the PointClass
//  of every memory index: InteriorPhysical | MpiHaloCell | PhysicalEnvelope.
//
//  Stage 2 (build_inner_outer<Lattice>) is templated and runs a neighbour
//  check over the FLUID list produced by Stage 1, consulting the point_classes
//  array (O(1)) to decide inner vs outer.

#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/domain/link_table.hpp>

#include <cstdint>
#include <memory>
#include <vector>

namespace opencal::domain
{

    /// True for node classes whose neighbours are not locally computable.
    inline bool is_non_local(PointClass pc)
    {
        return pc == PointClass::MpiHaloCell || pc == PointClass::PhysicalEnvelope;
    }

    /// Order in which inner/outer index lists are emitted. RowMajor walks the
    /// flat memory order; MortonTile groups nodes into cache-sized bricks
    /// visited in Z-order so tile-local working sets stay contiguous for
    /// callers that iterate them. Both orders emit the same node set.
    enum class NodeTraversalOrder
    {
        RowMajor,
        MortonTile,
    };

    // ============================================================================
    //  GridClassifier
    // ============================================================================

    class GridClassifier
    {
      public:
        // =========================================================================
        //  Result — everything produced by a single classification pass
        // =========================================================================

        struct Result
        {
            /// FlagField sized to alloc_num_nodes.
            FlagField flag_field;

            /// Index lists — only InteriorPhysical nodes are registered.
            /// inner / outer NOT yet split; call build_inner_outer<L>() next.
            IndexLists index_lists;

            /// PointClass for every memory index [0 .. block.total_nodes()).
            /// Used by build_inner_outer (O(1) neighbour lookup) and by
            /// downstream filters (VTK, observers).
            std::vector<PointClass> point_classes;

            /// Link closure table for the block's lattice directions.  Filled
            /// by build_links<L>() after build_inner_outer<L>().
            LinkTable link_table;

            /// Counters for diagnostics.
            core::Index num_mpi_halos = 0;
            core::Index num_physical_envelopes = 0;
        };

        // =========================================================================
        //  Stage 1 — classify every allocated node (non-templated)
        // =========================================================================
        //
        //    block          — BlockDomain with local dimensions, halos, offsets, and
        //                     per_* periodicity (set by DomainDecomposer).  For
        //                     single-rank runs, pass a BlockDomain with halo=0.
        //    physical_flags — 本地节点标志场，下标与 block 的含 halo 内存布局一致。
        //    global_grid    — immutable global domain GridSpec (Nx,Ny,Nz,per_* before
        //                     MPI decomposition).  Sourced from BlockForest::global_grid().

        static Result classify_points(const BlockDomain &block, const FlagField &physical_flags,
                                      const GridSpec &global_grid);

        // =========================================================================
        //  Stage 2 — split FLUID nodes into inner / outer (templated on Lattice)
        // =========================================================================
        //
        //  An inner node has all Q neighbours in {InteriorPhysical} and flagged
        //  FLUID, so its gather stays inside locally owned fluid values and can
        //  run before halo completion and boundary projection.
        //  An outer node has at least one neighbour in {MpiHaloCell,
        //  PhysicalEnvelope} or flagged as a non-fluid boundary node.

        template <typename Lattice>
        /// nx/ny/nz are the *memory* dimensions of the block this rank owns (halo
        /// included).  Passing the global grid here decodes memory indices with the
        /// wrong stride, which mostly mislabels MPI halo neighbours as local.
        /// traversal_order only reorders the emitted lists; membership is unchanged.
        /// The default keeps flat memory order so the direction-major PDF
        /// streams stay sequential during sweeps.
        static void build_inner_outer(
            Result &result, core::Index nx, core::Index ny, core::Index nz,
            NodeTraversalOrder traversal_order = NodeTraversalOrder::RowMajor);

        // =========================================================================
        //  Stage 3 — build the per-node link closure table for Lattice
        // =========================================================================
        //
        //  Must run after build_inner_outer<Lattice>() so both endpoints know
        //  whether they belong to the inner list.  The table resolves every
        //  direction once through resolve_link() and is consumed unchanged by
        //  the host and device streaming kernels.
        template <typename Lattice>
        static void build_links(Result &result, const BlockDomain &block,
                                const GridSpec &global_grid);
    };

} // namespace opencal::domain
