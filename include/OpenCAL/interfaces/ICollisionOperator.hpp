#pragma once

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>

namespace opencal::core
{

    /**
     * @brief Per-call inputs that are not part of an operator's configuration.
     *
     * Relaxation rates are fixed when the operator is created; only values that
     * change between calls, such as the body force, are passed here.
     */
    struct CollisionContext
    {
        Vector<real_t, 3> body_force{};
    };

    /**
     * @brief Node-local relaxation over one representation's stored quantities.
     *
     * The view type is a template parameter because PDF and moment states expose
     * different data. A single relax(f) signature would force one representation
     * to convert its storage on every node, which the hot loop cannot afford.
     *
     * `Context` carries the representation-specific inputs a batch needs (parity,
     * force field, neighbour offsets). The virtual call happens once per batch:
     * the node loop stays inside the implementation and keeps its compile-time
     * policy, so no per-node dispatch is introduced.
     */
    template <class View, class Context = CollisionContext> class ICollisionOperator
    {
      public:
        virtual ~ICollisionOperator() = default;

        virtual void relax(View view, span<const Index> nodes, const Context &context) = 0;

        /// Stability mask produced by the most recent relax() call.
        virtual uint64_t last_error_mask() const
        {
            return 0;
        }
    };

} // namespace opencal::core
