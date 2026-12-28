#pragma once

#include <OpenCAL/core/enums.hpp>

#include <iosfwd>

namespace opencal::io
{

    /**
     * @brief Serializes one representation's state.
     *
     * A codec is bound to the state it was built for, so the checkpoint manager
     * never has to know how many values a node holds or what they mean.  The
     * manager owns file naming, retention and stream lifetime; the codec owns the
     * bytes — header included — so a new representation costs one codec and no
     * change to the manager.
     *
     * `read` throws on a format mismatch instead of returning a flag: a partially
     * restored state is not usable, and the throw carries the reason.
     */
    class ICheckpointCodec
    {
      public:
        virtual ~ICheckpointCodec() = default;

        virtual RepresentationKind representation() const = 0;

        /// Write header and payload of the bound state to `out`.
        virtual void write(std::ostream &out) const = 0;

        /// Restore the bound state from `in`.
        virtual void read(std::istream &in) = 0;
    };

} // namespace opencal::io
