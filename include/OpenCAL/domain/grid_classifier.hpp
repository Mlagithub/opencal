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
//  OutOfDomain.  It also populates the ghost_sync_map for periodic wrapping.
//
//  Stage 2 (build_inner_outer<Lattice>) is templated and runs a neighbour
//  check over the FLUID list produced by Stage 1, consulting the point_classes
//  array (O(1)) to decide inner vs outer.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/interfaces/ISweep.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/domain/neighbor_index.hpp>
#include <OpenCAL/pipeline/grid_spec.hpp>
#include <OpenCAL/communication/mpi_block_info.hpp>

#include <memory>
#include <vector>
#include <cstdint>

namespace opencal::domain {

// ============================================================================
//  PointClass — what kind of grid point is this?
// ============================================================================

enum class PointClass : uint8_t {
    /// Owned by this rank — participates in collision.
    InteriorPhysical = 0,

    /// Physical periodic ghost layer — data copied from the opposite
    /// physical boundary by ghost sync (Phase G).  Not in IndexLists;
    /// flagged FLUID so boundary kernels accept it as a fluid neighbour.
    PeriodicGhost    = 1,

    /// MPI communication ghost layer — data received from a neighbour rank
    /// via halo_end.  Not in IndexLists.
    MpiHaloCell      = 2,

    /// Outside the global domain (corner padding in MPI decompositions,
    /// or outside a non-periodic boundary).  Flagged SOLID_BOUNCE_BACK.
    OutOfDomain      = 3,
};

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
    };

    // =========================================================================
    //  Stage 1 — classify every allocated node (non-templated)
    // =========================================================================
    //
    //  Parameters:
    //    grid          — GridSpec with alloc_N*() / ghost_offset_*() methods.
    //    physical_flags — FlagField on *physical* dimensions (preprocessing output).
    //    mpi_info      — nullptr for single-rank runs.
    //    global_N*      — global domain dimensions (used for MPI halo validation).

    static Result classify_points(
        const GridSpec&                       grid,
        const FlagField&                      physical_flags,
        const communication::MpiBlockInfo*    mpi_info,
        core::Index                           global_Nx,
        core::Index                           global_Ny,
        core::Index                           global_Nz,
        bool                                  global_per_x = false,
        bool                                  global_per_y = false,
        bool                                  global_per_z = false);

    // =========================================================================
    //  Stage 2 — split FLUID nodes into inner / outer (templated on Lattice)
    // =========================================================================
    //
    //  An inner node has all Q neighbours in {InteriorPhysical, PeriodicGhost}.
    //  An outer node has at least one neighbour in {MpiHaloCell, OutOfDomain}.

    template <typename Lattice>
    static void build_inner_outer(Result& result, const GridSpec& grid);
};

// ============================================================================
//  OutOfDomainFillSweep — fills OutOfDomain cells from adjacent fluid neighbors
// ============================================================================
//
//  In MPI-decomposed simulations, padding cells that fall outside the global
//  physical domain (PointClass::OutOfDomain) must be filled after collision
//  so that outer nodes have valid neighbor data.  This sweep copies the PDF
//  from each adjacent FLUID neighbor using the bounce-back pattern.
//
//  Registered as a post-collision sweep by Simulation::compile().

template <typename Lattice>
class OutOfDomainFillSweep : public core::ISweep {
public:
    OutOfDomainFillSweep(PdfView<Lattice> pdfs,
                         core::span<const core::Index> ghost_cells,
                         std::shared_ptr<const FlagField> flag_field)
        : pdfs_(std::move(pdfs)),
          ghost_cells_(ghost_cells.begin(), ghost_cells.end()),
          flag_field_(std::move(flag_field)) {}

    void execute(int current_parity, core::Index) override {
        int next_parity = 1 - current_parity;
        for (core::Index idx : ghost_cells_) {
            for (int q = 0; q < Lattice::Q; ++q) {
                auto opt_neighbor = neighbor_index<Lattice>(
                    idx, q, pdfs_.nx(), pdfs_.ny(), pdfs_.nz(),
                    pdfs_.per_x(), pdfs_.per_y(), pdfs_.per_z());
                if (opt_neighbor && flag_field_->get_flag(*opt_neighbor) == core::NodeFlag::FLUID) {
                    pdfs_.f(idx, q, next_parity) = pdfs_.f(*opt_neighbor, Lattice::opp[q], next_parity);
                }
            }
        }
    }

private:
    PdfView<Lattice> pdfs_;
    std::vector<core::Index> ghost_cells_;
    std::shared_ptr<const FlagField> flag_field_;
};

// ============================================================================
//  Inline helpers
// ============================================================================

/// Map a local physical coordinate to a memory index.
/// px/py/pz are in local-physical space (already include MPI halo offset).
inline core::Index phys_to_mem(int px, int py, int pz,
                               core::Index alloc_Nx, core::Index alloc_Ny,
                               int goff_x, int goff_y, int goff_z)
{
    return static_cast<core::Index>(pz + goff_z) * alloc_Ny * alloc_Nx
         + static_cast<core::Index>(py + goff_y) * alloc_Nx
         + static_cast<core::Index>(px + goff_x);
}

} // namespace opencal::domain
