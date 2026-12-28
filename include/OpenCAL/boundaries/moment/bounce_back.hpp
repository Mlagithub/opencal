#pragma once
// ============================================================================
//  bounce_back.hpp — stationary wall marker
// ============================================================================
//
//  The bounce-back correction is applied by the kernel's wall stage, which
//  walks the cut links once and adds each bounced contribution to the target
//  node.  This condition carries only the zone label so force output can be
//  grouped per patch; it deliberately writes no node state.

#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/core/types.hpp>

#include <memory>

namespace opencal::boundaries::moment
{

    template <int D, class MacroT = core::real_t, class PiT = core::real_t>
    class BounceBack final : public IMomentBoundary<D, MacroT, PiT>
    {
      public:
        using base_t = IMomentBoundary<D, MacroT, PiT>;

        explicit BounceBack(const BoundarySpec &spec) : zone_(spec.zone_id)
        {
        }

        const char *name() const override
        {
            return "BounceBack";
        }

        std::int16_t zone_id() const
        {
            return zone_;
        }

        static std::unique_ptr<base_t> make(const BoundarySpec &spec)
        {
            return std::make_unique<BounceBack>(spec);
        }

      private:
        std::int16_t zone_;
    };

} // namespace opencal::boundaries::moment
