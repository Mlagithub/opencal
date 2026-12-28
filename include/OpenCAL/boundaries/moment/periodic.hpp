#pragma once
// ============================================================================
//  periodic.hpp — wrap marker for a periodic axis
// ============================================================================
//
//  Wrapping is resolved by the gather itself: a periodic axis lets the kernel
//  step across the domain edge instead of rejecting the source.  The
//  condition therefore writes nothing; it exists so the assembly can turn the
//  same patch description into the kernel's periodic flags.

#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/core/types.hpp>

#include <memory>

namespace opencal::boundaries::moment
{

    template <int D, class MacroT = core::real_t, class PiT = core::real_t>
    class Periodic final : public IMomentBoundary<D, MacroT, PiT>
    {
      public:
        using base_t = IMomentBoundary<D, MacroT, PiT>;

        explicit Periodic(const BoundarySpec &spec) : axis_(spec.axis)
        {
        }

        const char *name() const override
        {
            return "Periodic";
        }

        int axis() const
        {
            return axis_;
        }

        static std::unique_ptr<base_t> make(const BoundarySpec &spec)
        {
            return std::make_unique<Periodic>(spec);
        }

      private:
        int axis_;
    };

} // namespace opencal::boundaries::moment
