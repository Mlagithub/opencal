#pragma once

#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/preprocessing/indicators.hpp>

#include <any>
#include <memory>
#include <string>
#include <vector>

namespace opencal::preprocessing
{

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
    struct InletProfile
    {
        std::string kind; ///< "" | "parabolic"
        int axis = 1;     ///< 速度沿哪个轴变化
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
    struct ZoneDescriptor
    {
        std::string name;          ///< Human-readable zone name
        NodeFlag flag_type;        ///< NodeFlag assigned to this zone
        std::string boundary_kind; ///< "BounceBack" | "VelocityInlet" | "ZeroGradientOutlet" | ...
        core::Vector<core::real_t, 3>
            velocity{};                 ///< Target velocity (for velocity inlet / moving wall)
        core::real_t density = 1.0;     ///< Target density (for pressure BC)
        core::real_t temperature = 0.0; ///< Target temperature (for thermal wall)
        int wall_dir = 1;               ///< Direction from boundary to interior (+1 or -1)
        int wall_axis = 0;              ///< Axis of boundary (0=x, 1=y, 2=z)
        std::string material_name;      ///< Material name (references Materials section)
        std::shared_ptr<IGeometryIndicator>
            indicator; ///< Geometry indicator (for CurvedWall / LinkDetector)
        core::Vector<core::real_t, 3> domain_min{}; ///< Physical domain origin (for LinkDetector)
        core::Vector<core::real_t, 3> dx{};         ///< Grid spacing (for LinkDetector)
        InletProfile profile;                       ///< 入口速度剖面（仅 VelocityInlet 使用）
    };

    // =============================================================================
    // PreprocessingResult — aggregate output of the preprocessing pipeline.
    // =============================================================================

    /**
     * @brief Result of running the preprocessing pipeline.
     *
     * Only global, geometry-derived metadata lives here: zone descriptors are the
     * same on every rank, while the per-node flag, material and solid fields are
     * built separately for each local block so their size follows the local
     * block rather than the global grid.
     */
    struct PreprocessingResult
    {
        std::vector<ZoneDescriptor> zones;
    };

    /**
     * @brief Per-block classification fields built from the zone descriptors.
     *
     * Every vector is sized to the block's memory layout including halo layers.
     * `material_ids` holds material-table ids (0 when no zone covers the cell);
     * `solid` is 1 for wall-like nodes and for cells outside the global domain.
     */
    struct BlockPreprocessingResult
    {
        domain::FlagField flag_field;
        std::vector<int16_t> material_ids;
        std::vector<std::uint8_t> solid;
    };

    /**
     * @brief Build the flag, material and solid fields of one block.
     *
     * Cells outside the global domain become wall-like so a halo layer with no
     * physical owner closes as a wall. Inside the domain the zones are applied in
     * registration order at the cell's global coordinate, matching a global scan
     * while only touching the block's own memory.
     */
    BlockPreprocessingResult preprocess_block(const std::vector<ZoneDescriptor> &zones,
                                              const std::vector<int16_t> &zone_material_ids,
                                              const domain::BlockDomain &block,
                                              const GridSpec &global_grid,
                                              bool build_material_ids = true);

    /**
     * @brief Estimate the fraction of fluid cells in one block from a sparse sample.
     *
     * The decomposition has to be chosen before any block is voxelized, so the
     * load estimate cannot come from the flag fields.  This probes a regular grid
     * of `samples_per_axis` points per axis inside the block's inner region
     * through the same zone indicators `preprocess_block` uses and returns the
     * share of probe points that are not solid.  Sample positions depend only on
     * the block geometry, so every rank computes the same value for the same
     * block; the cost is independent of the block size.
     */
    double estimate_fluid_fraction(const std::vector<ZoneDescriptor> &zones,
                                   const domain::BlockDomain &block, const GridSpec &global_grid,
                                   int samples_per_axis = 4);

    // =============================================================================
    // PreprocessingPipeline — STL / indicator → zone metadata + per-block fields
    // =============================================================================

    /**
     * @brief Unified preprocessing pipeline that converts geometric zones
     *        into zone descriptors consumed by the per-block field builder.
     *
     * Zones are processed in registration order: later zones override earlier
     * ones at overlapping nodes.  The typical registration pattern is:
     *   1. Domain box (BounceBack) — sets up the outer boundary
     *   2. Obstacles (cylinder, sphere) — override interior nodes
     *   3. Inlet / Outlet planes — override boundary faces with specific BCs
     *
     * Usage:
     * @code
     *   PreprocessingPipeline pipeline;
     *   pipeline.set_domain(Nx, Ny, Nz, domain_min, dx)
     *       .add_zone("walls", box_indicator,
     *                 NodeFlag::SOLID_BOUNCE_BACK, "BounceBack")
     *       .add_zone("cylinder", cyl_indicator,
     *                 NodeFlag::SOLID_BOUNCE_BACK, "BounceBack")
     *       .add_zone("inlet", inlet_plane,
     *                 NodeFlag::INLET_VELOCITY, "VelocityInlet", {u_lbm, 0, 0});
     *   auto zones = pipeline.describe_zones();
     *   auto block_fields = preprocess_block(zones, zone_material_ids, block, global_grid);
     * @endcode
     */
    class PreprocessingPipeline
    {
      public:
        PreprocessingPipeline() = default;

        /**
         * @brief Set the computational domain parameters.
         *
         * @param Nx, Ny, Nz  Grid resolution.
         * @param domain_min  Physical coordinates of the domain origin (node 0).
         * @param spacing     Grid spacing in each direction.
         */
        PreprocessingPipeline &set_domain(core::Index Nx, core::Index Ny, core::Index Nz,
                                          const core::Vector<core::real_t, 3> &domain_min,
                                          const core::Vector<core::real_t, 3> &spacing)
        {
            Nx_ = Nx;
            Ny_ = Ny;
            Nz_ = Nz;
            domain_min_ = domain_min;
            spacing_ = spacing;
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
        PreprocessingPipeline &add_zone(const std::string &name,
                                        std::shared_ptr<IGeometryIndicator> indicator,
                                        NodeFlag flag_type, const std::string &boundary_kind,
                                        core::Vector<core::real_t, 3> velocity = {0, 0, 0},
                                        core::real_t density = 1.0, int wall_dir = 1,
                                        int wall_axis = 0, core::real_t temperature = 0.0,
                                        const std::string &material_name = "",
                                        InletProfile profile = {})
        {
            zones_.push_back({name, std::move(indicator), flag_type, boundary_kind, velocity,
                              density, wall_dir, wall_axis, temperature, material_name, profile});
            return *this;
        }

        /**
         * @brief Materialize the registered zones as descriptors without touching
         *        any grid-sized field.
         *
         * The descriptors carry the geometry indicators and boundary metadata;
         * per-block fields are built later by preprocess_block().
         */
        std::vector<ZoneDescriptor> describe_zones() const;

      private:
        core::Index Nx_ = 0, Ny_ = 0, Nz_ = 1;
        core::Vector<core::real_t, 3> domain_min_{0, 0, 0};
        core::Vector<core::real_t, 3> spacing_{1, 1, 1};

        struct ZoneSpec
        {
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
