#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/index_lists.hpp>
#include <OpenCAL/preprocessing/indicators.hpp>
#include <vector>
#include <string>
#include <memory>
#include <any>

namespace opencal::preprocessing {

// =============================================================================
// ZoneDescriptor — pure POD passed from preprocessing to SimulationBuilder.
//
// Constraint B compliance: ZoneDescriptor does NOT include any boundaries/
// headers — only a string tag (boundary_kind) that SimulationBuilder uses
// to look up and create the appropriate IBoundaryCondition.
// =============================================================================

/**
 * @brief 入口速度剖面：把 zone 的均匀速度换成沿某个轴的分布。
 *
 * 剖面存在 zone 上而不是条件上，因为“沿哪个轴变化”是几何信息，两个表示
 * 的入口条件都需要同一份描述。`kind` 为空表示不启用（均匀入口）。
 */
struct InletProfile {
    std::string kind;   ///< "" | "parabolic"
    int axis = 1;       ///< 速度沿哪个轴变化
    /// 入口速度的爬升步数：0 = 一开始就是目标速度。阶跃入口会在
    /// 入口/出口之间激发出驻波，斜坡让声学瞬态小到可以忽略。
    int ramp_steps = 0;
};

/**
 * @brief Metadata describing one geometric zone for boundary condition creation.
 *
 * Produced by PreprocessingPipeline and consumed by SimulationBuilder.
 * The boundary_kind string is resolved to a concrete IBoundaryCondition
 * subclass by SimulationBuilder::build().
 */
struct ZoneDescriptor {
    std::string name;                        ///< Human-readable zone name
    NodeFlag flag_type;               ///< NodeFlag assigned to this zone
    std::string boundary_kind;              ///< "BounceBack" | "VelocityInlet" | "ZeroGradientOutlet" | ...
    core::Vector<core::real_t, 3> velocity{};      ///< Target velocity (for velocity inlet / moving wall)
    core::real_t density = 1.0;             ///< Target density (for pressure BC)
    core::real_t temperature = 0.0;         ///< Target temperature (for thermal wall)
    int wall_dir = 1;                       ///< Direction from boundary to interior (+1 or -1)
    int wall_axis = 0;                      ///< Axis of boundary (0=x, 1=y, 2=z)
    std::string material_name;              ///< Material name (references Materials section)
    std::shared_ptr<IGeometryIndicator> indicator;  ///< Geometry indicator (for CurvedWall / LinkDetector)
    core::Vector<core::real_t, 3> domain_min{};    ///< Physical domain origin (for LinkDetector)
    core::Vector<core::real_t, 3> dx{};            ///< Grid spacing (for LinkDetector)
    InletProfile profile;                          ///< 入口速度剖面（仅 VelocityInlet 使用）
};

// =============================================================================
// PreprocessingResult — aggregate output of the preprocessing pipeline.
// =============================================================================

/**
 * @brief Result of running the preprocessing pipeline.
 *
 * Contains all data contracts needed by SimulationBuilder:
 *   - FlagField: per-node classification
 *   - IndexLists: nodes grouped by NodeFlag
 *   - zones: ZoneDescriptors for boundary condition creation
 */
struct PreprocessingResult {
    domain::FlagField flag_field;
    domain::IndexLists index_lists;
    std::vector<ZoneDescriptor> zones;
    /// Per-node material index (-1 = default fluid)
    std::vector<int16_t> material_ids;
    /// 1 = wall-like node, shared by every representation that needs the
    /// solid side for cut links or mask-based initial conditions.
    std::vector<std::uint8_t> solid;
};

// =============================================================================
// PreprocessingPipeline — STL / indicator → FlagField + IndexLists + Zones
// =============================================================================

/**
 * @brief Unified preprocessing pipeline that converts geometric zones
 *        into the data contracts consumed by the LBM runtime.
 *
 * Zones are processed in registration order: later zones override earlier
 * ones at overlapping nodes.  The typical registration pattern is:
 *   1. Domain box (BounceBack) — sets up the outer boundary
 *   2. Obstacles (cylinder, sphere) — override interior nodes
 *   3. Inlet / Outlet planes — override boundary faces with specific BCs
 *
 * Usage:
 * @code
 *   auto result = PreprocessingPipeline()
 *       .set_domain(Nx, Ny, Nz, domain_min, dx)
 *       .add_zone("walls", box_indicator,
 *                 NodeFlag::SOLID_BOUNCE_BACK, "BounceBack")
 *       .add_zone("cylinder", cyl_indicator,
 *                 NodeFlag::SOLID_BOUNCE_BACK, "BounceBack")
 *       .add_zone("inlet", inlet_plane,
 *                 NodeFlag::INLET_VELOCITY, "VelocityInlet", {u_lbm, 0, 0})
 *       .execute();
 *   // result.flag_field, result.index_lists, result.zones → SimulationBuilder
 * @endcode
 */
class PreprocessingPipeline {
public:
    PreprocessingPipeline() = default;

    /**
     * @brief Set the computational domain parameters.
     *
     * @param Nx, Ny, Nz  Grid resolution.
     * @param domain_min  Physical coordinates of the domain origin (node 0).
     * @param dx          Grid spacing in each direction.
     */
    PreprocessingPipeline& set_domain(core::Index Nx, core::Index Ny,
                                      core::Index Nz,
                                      const core::Vector<core::real_t, 3>& domain_min,
                                      const core::Vector<core::real_t, 3>& dx) {
        Nx_ = Nx; Ny_ = Ny; Nz_ = Nz;
        domain_min_ = domain_min;
        dx_ = dx;
        return *this;
    }

    /**
     * @brief Register a geometric zone.
     *
     * @param name           Zone name (for diagnostics / ZoneDescriptor).
     * @param indicator      Geometry indicator (owns the shape).
     * @param flag_type      NodeFlag to assign to nodes inside this zone.
     * @param boundary_kind  String tag for SimulationBuilder (e.g. "BounceBack").
     * @param velocity       Optional target velocity (for inlets / moving walls).
     * @param density        Optional target density (for pressure BCs).
     */
    PreprocessingPipeline& add_zone(
        const std::string& name,
        std::shared_ptr<IGeometryIndicator> indicator,
        NodeFlag flag_type,
        const std::string& boundary_kind,
        core::Vector<core::real_t, 3> velocity = {0, 0, 0},
        core::real_t density = 1.0,
        int wall_dir = 1,
        int wall_axis = 0,
        core::real_t temperature = 0.0,
        const std::string& material_name = "",
        InletProfile profile = {})
    {
        zones_.push_back({name, std::move(indicator), flag_type,
                          boundary_kind, velocity, density, wall_dir, wall_axis, temperature, material_name, profile});
        return *this;
    }

    /**
     * @brief Execute the preprocessing pipeline.
     *
     * Initializes everything to FLUID, then applies each zone in registration
     * order.  Nodes inside a zone get that zone's NodeFlag.  Later zones
     * override earlier ones at overlapping nodes.
     *
     * After voxelization, builds IndexLists from the FlagField.
     *
     * @return PreprocessingResult ready to feed into SimulationBuilder.
     */
    PreprocessingResult execute();

private:
    core::Index Nx_ = 0, Ny_ = 0, Nz_ = 1;
    core::Vector<core::real_t, 3> domain_min_{0, 0, 0};
    core::Vector<core::real_t, 3> dx_{1, 1, 1};

    struct ZoneSpec {
        std::string name;
        std::shared_ptr<IGeometryIndicator> indicator;
        NodeFlag flag_type;
        std::string boundary_kind;
        core::Vector<core::real_t, 3> velocity;
        core::real_t density;
        int wall_dir = 1;
        int wall_axis = 0;
        core::real_t temperature = 0.0;
        std::string material_name;
        InletProfile profile;
    };
    std::vector<ZoneSpec> zones_;
};

} // namespace opencal::preprocessing
