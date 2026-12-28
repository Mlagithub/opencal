#pragma once

#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/any_field_view.hpp>

namespace opencal::core
{

    /**
     * @brief Read-only description of one representation's node storage.
     *
     * The hot loop works with typed views; this interface exposes only the
     * layout needed by cold-path consumers such as writers and checkpointing.
     * Keeping it read-only prevents output code from mutating simulation state.
     */
    class IStateStorage
    {
      public:
        virtual ~IStateStorage() = default;

        virtual RepresentationKind representation() const = 0;
        virtual core::Index num_nodes() const = 0;
        virtual int num_components() const = 0;

        /// Non-owning view over the fields that cold-path consumers may export.
        virtual domain::AnyFieldView field_view() const = 0;
    };

} // namespace opencal::core
