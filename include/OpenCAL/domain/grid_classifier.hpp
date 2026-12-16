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
//  of every memory index: InteriorPhysical | PeriodicGhost | MpiHaloCell |
//  OutOfDomain | PhysicalEnvelope.  It also populates the ghost_sync_map for
//  periodic wrapping.
//
//  Stage 2 (build_inner_outer<Lattice>) is templated and runs a neighbour
//  check over the FLUID list produced by Stage 1, consulting the point_classes
//  array (O(1)) to decide inner vs outer.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/interfaces/ISweep.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/representation/pdf/view.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/core/config.hpp>

#include <memory>
#include <vector>
#include <cstdint>

namespace opencal::domain {

/// True for node classes whose neighbours are not locally computable.
inline bool is_non_local(PointClass pc) {
    return pc == PointClass::MpiHaloCell || pc == PointClass::OutOfDomain ||
           pc == PointClass::PhysicalEnvelope;
}

// ============================================================================
//  GridClassifier
// ============================================================================

class GridClassifier {
public:
    // =========================================================================
    //  Result — everything produced by a single classification pass
    // =========================================================================

    struct Result {
        /// FlagField sized to alloc_num_nodes.
        FlagField flag_field;

        /// Index lists — only InteriorPhysical nodes are registered.
        /// inner / outer NOT yet split; call build_inner_outer<L>() next.
        IndexLists index_lists;

        /// Periodic ghost sync mapping: interleaved [src0, dst0, src1, dst1, …].
        /// Both src and dst are memory-coordinate indices.
        /// Empty when no periodic ghost layers exist.
        std::vector<core::Index> ghost_sync_map;

        /// PointClass for every memory index [0 .. alloc_num_nodes).
        /// Used by build_inner_outer (O(1) neighbour lookup) and by
        /// downstream filters (VTK, observers).
        std::vector<PointClass> point_classes;

        /// Counters for diagnostics.
        core::Index num_periodic_ghosts = 0;
        core::Index num_mpi_halos       = 0;
        core::Index num_out_of_domain   = 0;
        core::Index num_physical_envelopes = 0;
    };

    // =========================================================================
    //  Stage 1 — classify every allocated node (non-templated)
    // =========================================================================
    //
    //    block          — BlockDomain with local dimensions, halos, offsets, and
    //                     per_* periodicity (set by DomainDecomposer).  For
    //                     single-rank runs, pass a BlockDomain with halo=0.
    //    physical_flags — FlagField on *physical* dimensions.
    //    global_grid    — immutable global domain GridSpec (Nx,Ny,Nz,per_* before
    //                     MPI decomposition).  Sourced from BlockForest::global_grid().

    static Result classify_points(
        const BlockDomain&                    block,
        const FlagField&                      physical_flags,
        const GridSpec&                       global_grid);


    // =========================================================================
    //  Stage 2 — split FLUID nodes into inner / outer (templated on Lattice)
    // =========================================================================
    //
    //  An inner node has all Q neighbours in {InteriorPhysical, PeriodicGhost}.
    //  An outer node has at least one neighbour in {MpiHaloCell, OutOfDomain,
    //  PhysicalEnvelope}.

    template <typename Lattice>
    /// nx/ny/nz are the *memory* dimensions of the block this rank owns (halo
    /// included).  Passing the global grid here decodes memory indices with the
    /// wrong stride, which mostly mislabels MPI halo neighbours as local.
    static void build_inner_outer(Result& result,
                                  core::Index nx, core::Index ny, core::Index nz);
};

} // namespace opencal::domain
