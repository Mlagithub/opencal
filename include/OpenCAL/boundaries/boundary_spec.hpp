#pragma once
// ============================================================================
//  boundary_spec.hpp — shared boundary data contract
// ============================================================================
//
//  Both representations describe a boundary patch with the same data: the kind
//  of condition, the nodes it covers, the neighbour each gradient-type
//  condition samples, and the prescribed values.  Keeping the description here
//  means the zone parser, the name catalogue and the builders do not each grow
//  a private copy.
//
//  The condition implementations stay representation-specific: a distribution
//  boundary writes populations while a moment boundary writes moments, so they
//  cannot share a node loop.  They do share this description and the lifecycle
//  exposed by IBoundaryCondition<Context>.

#include <OpenCAL/boundaries/boundary_kind.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/face_direction.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace opencal::preprocessing
{
    class IGeometryIndicator;
}

namespace opencal::boundaries
{

    /// One node of a patch.  A gradient type condition reads its value from
    /// `donor`; conditions that prescribe an absolute value ignore it.
    struct PatchNode
    {
        core::Index node{0};
        core::Index donor{0};
        bool has_donor{false};
    };

    /// Representation-independent description of one boundary patch.  The scalar
    /// fields are the parsed configuration; the patch and per-node velocities are
    /// attached once the target coordinate space is known.
    struct BoundarySpec
    {
        std::string name;
        BoundaryKind kind = BoundaryKind::BounceBack;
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
        /// 入口剖面描述；空字符串表示均匀入口。
        std::string inlet_profile;
        int profile_axis = 1;
        /// 曲面壁投影需要的几何来源；其余边界类型忽略。
        std::shared_ptr<const preprocessing::IGeometryIndicator> indicator;
        core::Vector<core::real_t, 3> domain_min{};
        core::Vector<core::real_t, 3> spacing{};
        /// 曲面壁投影的块与全局几何上下文：切链路按块内存邻接构造，需要知道块在
        /// 全局网格中的位置与周期口径。由装配层按块填写；留空时投影器不产生切链路。
        std::optional<domain::BlockDomain> block;
        std::optional<GridSpec> global_grid;

        /// 边界指向内部的面方向；由统一的轴与符号换算，投影器不再各自推导。
        core::FaceDirection direction() const
        {
            return core::face_direction(axis, wall_dir);
        }

        /// 补丁节点的下标，保持 patch 中的顺序。
        std::vector<core::Index> node_indices() const
        {
            std::vector<core::Index> indices;
            indices.reserve(patch.size());
            for (const PatchNode &node : patch)
                indices.push_back(node.node);
            return indices;
        }

        /// 取指定补丁节点的目标速度；逐节点速度为空时退化为统一速度。
        const std::array<core::real_t, 3> &velocity_at(std::size_t patch_index) const
        {
            return node_velocity.empty() ? velocity : node_velocity[patch_index];
        }
    };

} // namespace opencal::boundaries
