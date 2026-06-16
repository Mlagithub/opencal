#pragma once
// ============================================================================
//  halo_pack_cpu.hpp — CPU PDF packing strategies for halo exchange
// ============================================================================

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <memory>
#include <string>
#include <vector>

namespace opencal::communication {

struct MpiBlockInfo;

// ============================================================================
//  IHaloPackStrategy
// ============================================================================

class IHaloPackStrategy {
public:
    virtual ~IHaloPackStrategy() = default;

    /// Pack data from send_nodes into a contiguous send buffer.
    /// Implementations dispatch_by_lattice internally.
    virtual void pack(
        const SimulationAssembly::Distribution& dist,
        const std::vector<core::Index>& send_nodes,
        core::real_t* send_buf, int parity) const = 0;

    /// Unpack received data into ghost-layer nodes.
    virtual void unpack(
        SimulationAssembly::Distribution& dist,
        const std::vector<core::Index>& recv_nodes,
        const core::real_t* recv_buf, int parity) const = 0;

    /// Number of real_t elements per face node in the buffer.
    virtual core::Index elements_per_node(int Q, int D) const = 0;
};

// ============================================================================
//  FullPdfPack  — all Q distribution values (conservative, default)
// ============================================================================

class FullPdfPack : public IHaloPackStrategy {
public:
    void pack(const SimulationAssembly::Distribution& dist,
              const std::vector<core::Index>& send_nodes,
              core::real_t* send_buf, int parity) const override;

    void unpack(SimulationAssembly::Distribution& dist,
                const std::vector<core::Index>& recv_nodes,
                const core::real_t* recv_buf, int parity) const override;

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
    void pack(const SimulationAssembly::Distribution& dist,
              const std::vector<core::Index>& send_nodes,
              core::real_t* send_buf, int parity) const override;

    void unpack(SimulationAssembly::Distribution& dist,
                const std::vector<core::Index>& recv_nodes,
                const core::real_t* recv_buf, int parity) const override;

    /// Pack D+1 scalars per node: rho, ux, uy, [uz].
    core::Index elements_per_node(int /*Q*/, int D) const override { return D + 1; }
};

// ============================================================================
//  Factory
// ============================================================================

std::unique_ptr<IHaloPackStrategy> create_pack_strategy(const std::string& mode);

} // namespace opencal::communication
