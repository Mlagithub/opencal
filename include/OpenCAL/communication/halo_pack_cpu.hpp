#pragma once
// ============================================================================
//  halo_pack_cpu.hpp — CPU halo payload codecs and payload selection
// ============================================================================
//
//  Two concerns are kept apart:
//
//    * IHaloCodec — a thin object bound to one distribution's state.  It
//      serialises face-node values and scatters received values back into
//      ghost nodes.  Its interface names neither a representation nor a
//      lattice, so a moment codec can be driven by the same exchange loop.
//
//    * IHaloPackStrategy — the cold-path choice of *which* payload a PDF
//      distribution exchanges (every f_i, or only rho and u).  It builds the
//      codec once, when the exchange is initialised.
//
//  The transport and MpiHaloExchange only ever touch IHaloCodec, so adding a
//  new representation never changes them.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <memory>
#include <string>
#include <vector>

namespace opencal::communication {

struct MpiBlockInfo;

// ============================================================================
//  IHaloCodec — representation-agnostic face-node serialiser
// ============================================================================

class IHaloCodec {
public:
    virtual ~IHaloCodec() = default;

    /// Elements per face node.  Buffers are sliced as payload_size()
    /// contiguous runs of nodes.size().
    virtual core::Index payload_size() const = 0;

    /// Serialise `nodes` from the bound state into `out` (SoA).
    virtual void pack(core::span<const core::Index> nodes,
                      core::real_t* out, int parity) const = 0;

    /// Scatter `in` into `nodes` of the bound state.
    virtual void unpack(core::span<const core::Index> nodes,
                        const core::real_t* in, int parity) = 0;
};

// ============================================================================
//  IHaloPackStrategy — cold-path payload selection for a PDF distribution
// ============================================================================

class IHaloPackStrategy {
public:
    virtual ~IHaloPackStrategy() = default;

    /// Bind a codec to `dist`.  Called once; the codec keeps a reference to
    /// the distribution's views, so `dist` must outlive it.
    virtual std::unique_ptr<IHaloCodec>
    make_codec(SimulationAssembly::Distribution& dist) const = 0;

    /// Elements per face node for the given lattice shape.
    virtual core::Index elements_per_node(int Q, int D) const = 0;
};

// ============================================================================
//  FullPdfPack — all Q distribution values (conservative, default)
// ============================================================================

class FullPdfPack : public IHaloPackStrategy {
public:
    std::unique_ptr<IHaloCodec>
    make_codec(SimulationAssembly::Distribution& dist) const override;

    core::Index elements_per_node(int Q, int /*D*/) const override { return Q; }
};

// ============================================================================
//  MacroscopicPack  —  only rho + u (D+1 scalars); receiver reconstructs f_eq
// ============================================================================
//
//  Communication reduction vs FullPdfPack:
//    D3Q27:  27 ->  4   (6.75x)
//    D3Q19:  19 ->  4   (4.75x)
//    D2Q9:    9 ->  3   (3.00x)
//
//  On the receiver side, each ghost node's PDF is set to f_eq(rho, u).
//  The non-equilibrium part f_neq is discarded — Level 1 (pure equilibrium)
//  reconstruction.  Level 2 (non-equilibrium extrapolation) is deferred.

class MacroscopicPack : public IHaloPackStrategy {
public:
    std::unique_ptr<IHaloCodec>
    make_codec(SimulationAssembly::Distribution& dist) const override;

    /// Pack D+1 scalars per node: rho, ux, uy, [uz].
    core::Index elements_per_node(int /*Q*/, int D) const override { return D + 1; }
};

// ============================================================================
//  Factory
// ============================================================================

std::unique_ptr<IHaloPackStrategy> create_pack_strategy(const std::string& mode);

} // namespace opencal::communication
