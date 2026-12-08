#pragma once

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/representation_kind.hpp>

#include <any>
#include <cstdint>
#include <string>
#include <vector>

namespace opencal {

/**
 * @brief Kind of storage a model block needs.
 */
enum class BlockKind : std::uint8_t {
    Fluid,
    Scalar
};

/**
 * @brief One storage block a model asks the state factory to create.
 *
 * A block groups the distributions that share a lattice and an update path.
 * Scalar blocks additionally name the per-node scalar fields they carry.
 */
struct BlockDefinition {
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
    core::RepresentationKind representation = core::RepresentationKind::Pdf;
};

/**
 * @brief Cold-path declaration of what a model needs from the state.
 *
 * The model must not allocate storage: allocation belongs to the state
 * factory so the same model can run on different representations.
 */
struct ModelDefinition {
    std::string model_id;
    std::vector<BlockDefinition> blocks;
};

/**
 * @brief Which scheduler phase a model-declared sweep belongs to.
 */
enum class SweepPhase : std::uint8_t {
    PreCollision,
    Boundary,
    PostCollision
};

/**
 * @brief Declarative description of a sweep the model needs.
 *
 * The model supplies the kind and a cold-path payload; the pipeline builds the
 * concrete sweep through model_sweep_registry() and registers it in the declared
 * phase.  The model never touches the scheduler.
 */
struct SweepSpec {
    std::string kind;
    SweepPhase phase = SweepPhase::PostCollision;
    /// Storage block the sweep operates on (empty = pipeline default).
    std::string block;
    /// Kind-specific parameters; builders cast to their own struct.
    std::any payload;
};

} // namespace opencal
