#pragma once
// ============================================================================
//  grid_transfer_operator.hpp — AMR inter-resolution interpolation interface
// ============================================================================
//
//  IGridTransferOperator decouples AMR prolongation / restriction from the
//  communication layer.  When two neighbouring blocks have different
//  resolutions (resolution_ratio != 1), the halo exchange calls into this
//  interface to interpolate data between coarse and fine grids.
//
//  Implementations (Phase 6+, deferred):
//    LinearProlongation  — tri-linear interpolation coarse -> fine
//    LinearRestriction   — volume-weighted averaging fine -> coarse
//
//  Phase 1-5 (uniform resolution): this interface is never instantiated;
//  MpiHaloExchange uses standard pack/unpack when resolution_ratio == 1.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/communication/mpi_block_info.hpp>

namespace opencal::communication {

// Forward
struct SimulationAssembly;

// ============================================================================
//  IGridTransferOperator
// ============================================================================

class IGridTransferOperator {
public:
    virtual ~IGridTransferOperator() = default;

    /// Interpolate from a coarse neighbour's received buffer into this
    /// block's fine ghost layer (prolongation).
    ///
    /// @param coarse_dist   Distribution of the coarse neighbour block.
    /// @param fine_dist     Distribution of this (fine) block — ghost layer
    ///                      PDFs will be written.
    /// @param halo          Directional halo descriptor.  resolution_ratio
    ///                      and resolution_denom encode the scale factor
    ///                      (e.g. 1/2 for coarse->fine).
    /// @param recv_buf      Raw receive buffer (already unpacked if using a
    ///                      pack strategy, or raw bytes otherwise).
    /// @param parity        Current time-step parity.
    virtual void prolongate(
        const SimulationAssembly::Distribution& coarse_dist,
        SimulationAssembly::Distribution& fine_dist,
        const MpiBlockInfo::DirectionalHalo& halo,
        const core::real_t* recv_buf,
        int parity) const = 0;

    /// Restrict from a fine neighbour's received buffer into this block's
    /// coarse ghost layer.
    virtual void restrict(
        const SimulationAssembly::Distribution& fine_dist,
        SimulationAssembly::Distribution& coarse_dist,
        const MpiBlockInfo::DirectionalHalo& halo,
        const core::real_t* recv_buf,
        int parity) const = 0;

    /// Whether this operator handles the given resolution ratio pair.
    /// @param num   numerator   (resolution_ratio)
    /// @param denom denominator (resolution_denom)
    virtual bool supports(core::Index num, core::Index denom) const = 0;
};

} // namespace opencal::communication
