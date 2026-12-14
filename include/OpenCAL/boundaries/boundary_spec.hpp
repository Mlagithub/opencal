#pragma once
// ============================================================================
//  boundary_spec.hpp — shared boundary data contract
// ============================================================================
//
//  Both representations describe a boundary patch with the same data: the nodes
//  it covers, the neighbour each gradient-type condition samples, and the
//  prescribed values.  Keeping the description here means the zone parser, the
//  name catalogue and the builders do not each grow a private copy.
//
//  The condition implementations stay representation-specific: a distribution
//  boundary writes populations while a moment boundary writes moments, so they
//  cannot share a node loop.  They do share this description and the lifecycle
//  exposed by IBoundaryCondition<Context>.

#include <OpenCAL/core/types.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace opencal::boundaries {


/// One node of a patch.  A gradient type condition reads its value from
/// `donor`; conditions that prescribe an absolute value ignore it.
struct PatchNode {
    core::Index node{0};
    core::Index donor{0};
    bool has_donor{false};
};

/// Representation-independent description of one boundary patch.
struct BoundarySpec {
    std::string name;
    BoundaryRole role = BoundaryRole::Other;
    std::vector<PatchNode> patch;
    std::array<core::real_t, 3> velocity{0, 0, 0};
    /// 逐节点速度，与 patch 同序；空表示每个节点都用 velocity。
    std::vector<std::array<core::real_t, 3>> node_velocity;
    /// 入口速度的爬升步数（0 = 无斜坡）。
    int ramp_steps = 0;
    core::real_t rho = 1;
    core::real_t coefficient = 1;
    int axis = 0;
    int wall_dir = 1;
    std::int16_t zone_id = 0;
};

} // namespace opencal::boundaries
