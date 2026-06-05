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
// to look up and create the appropriate IBoundaryProcessor.
// =============================================================================

/**
 * @brief Metadata describing one geometric zone for boundary condition creation.
 *
 * Produced by PreprocessingPipeline and consumed by SimulationBuilder.
 * The boundary_kind string is resolved to a concrete IBoundaryProcessor
 * subclass by SimulationBuilder::build().
 */
struct ZoneDescriptor {
    std::string name;                        ///< Human-readable zone name
    core::NodeFlag flag_type;               ///< NodeFlag assigned to this zone
    std::string boundary_kind;              ///< "BounceBack" | "VelocityInlet" | "ZeroGradientOutlet" | ...
    core::Vector<float, 3> velocity{};      ///< Target velocity (for velocity inlet / moving wall)
    core::real_t density = 1.0;             ///< Target density (for pressure BC)
    int wall_dir = 1;                       ///< Direction from boundary to interior (+1 or -1)
    int wall_axis = 0;                      ///< Axis of boundary (0=x, 1=y, 2=z)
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
                                      const core::Vector<float, 3>& domain_min,
                                      const core::Vector<float, 3>& dx) {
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
        core::NodeFlag flag_type,
        const std::string& boundary_kind,
        core::Vector<float, 3> velocity = {0, 0, 0},
        core::real_t density = 1.0,
        int wall_dir = 1,
        int wall_axis = 0)
    {
        zones_.push_back({name, std::move(indicator), flag_type,
                          boundary_kind, velocity, density, wall_dir, wall_axis});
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
    PreprocessingResult execute() {
        core::Index num_nodes = Nx_ * Ny_ * Nz_;

        // Initialize: everything is FLUID
        domain::FlagField ff(num_nodes);
        for (core::Index i = 0; i < num_nodes; ++i) {
            ff.set_flag(i, core::NodeFlag::FLUID);
        }

        // Voxelize: apply each zone in order (later zones override)
        for (const auto& zs : zones_) {
            for (core::Index z = 0; z < Nz_; ++z) {
                for (core::Index y = 0; y < Ny_; ++y) {
                    for (core::Index x = 0; x < Nx_; ++x) {
                        core::Vector<float, 3> p{
                            domain_min_[0] + static_cast<float>(x) * dx_[0],
                            domain_min_[1] + static_cast<float>(y) * dx_[1],
                            domain_min_[2] + static_cast<float>(z) * dx_[2]
                        };

                        if (zs.indicator->is_inside(p)) {
                            core::Index idx = z * (Nx_ * Ny_) + y * Nx_ + x;
                            ff.set_flag(idx, zs.flag_type);
                        }
                    }
                }
            }
        }

        // Build IndexLists from the populated FlagField
        domain::IndexLists il;
        for (core::Index i = 0; i < num_nodes; ++i) {
            core::NodeFlag nf = ff.get_flag(i);
            il.add_node(i, nf);
        }

        // Build inner/outer separation (if dimensions are set)
        if (Nx_ > 0 && Ny_ > 0 && Nz_ > 0) {
            // We need a lattice type for inner/outer splitting, but
            // PreprocessingPipeline is lattice-agnostic.  The caller
            // should call index_lists.build_inner_outer_lattice<Lattice>()
            // after execute() returns.
        }

        // Build ZoneDescriptor list
        std::vector<ZoneDescriptor> descriptors;
        descriptors.reserve(zones_.size());
        for (const auto& zs : zones_) {
            descriptors.push_back({
                zs.name,
                zs.flag_type,
                zs.boundary_kind,
                zs.velocity,
                zs.density,
                zs.wall_dir,
                zs.wall_axis
            });
        }

        return {std::move(ff), std::move(il), std::move(descriptors)};
    }

private:
    core::Index Nx_ = 0, Ny_ = 0, Nz_ = 1;
    core::Vector<float, 3> domain_min_{0, 0, 0};
    core::Vector<float, 3> dx_{1, 1, 1};

    struct ZoneSpec {
        std::string name;
        std::shared_ptr<IGeometryIndicator> indicator;
        core::NodeFlag flag_type;
        std::string boundary_kind;
        core::Vector<float, 3> velocity;
        core::real_t density;
        int wall_dir = 1;
        int wall_axis = 0;
    };
    std::vector<ZoneSpec> zones_;
};

} // namespace opencal::preprocessing
