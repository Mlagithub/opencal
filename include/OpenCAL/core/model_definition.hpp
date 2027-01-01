#pragma once

#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/types.hpp>

#include <string>
#include <variant>
#include <vector>

namespace opencal
{

    /**
     * @brief One storage block a model asks the state factory to create.
     *
     * A block groups the distributions that share a lattice and an update path.
     * Scalar blocks additionally name the per-node scalar fields they carry.
     */
    struct BlockDefinition
    {
        std::string name;
        BlockKind kind = BlockKind::Fluid;
        LatticeTag lattice = LatticeTag::D2Q9;
        std::vector<std::string> scalar_fields;
        bool has_force = false;
        bool has_macro = true;
        /// Collision model for this block; empty means the model default.
        std::string dynamics;
        /// Storage representation for this block.  It is orthogonal to the block
        /// kind: a fluid block can be stored as a distribution or as moments
        /// without changing the equation the model declares.
        RepresentationKind representation = RepresentationKind::Pdf;
    };

    /**
     * @brief Cold-path declaration of what a model needs from the state.
     *
     * The model must not allocate storage: allocation belongs to the state
     * factory so the same model can run on different representations.
     */
    struct ModelDefinition
    {
        std::string model_id;
        std::vector<BlockDefinition> blocks;
    };

    /**
     * @brief Boundary condition on an auxiliary (non-fluid) block.
     *
     * Models declare these as typed values; the pipeline owns the construction and
     * applies them in the boundary stage of the block's update path.  Unlike a
     * generic sweep, a scalar boundary has fixed physical meaning, so there is no
     * string kind and no untyped payload.
     */
    struct MaterialTemperatureWallSpec
    {
        /// Distribution block holding the temperature field.
        std::string block;
    };

    struct PhaseFieldWettingSpec
    {
        /// Distribution block holding the order parameter.
        std::string block;
        core::real_t beta = 0;
        core::real_t kappa = 0;
        core::real_t phi_A = 0;
        core::real_t phi_B = 1;
        /// Equilibrium contact angle in radians.
        core::real_t theta_rad = 0;
    };

    using ScalarBoundarySpec = std::variant<MaterialTemperatureWallSpec, PhaseFieldWettingSpec>;

} // namespace opencal
