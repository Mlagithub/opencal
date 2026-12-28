#pragma once
// ============================================================================
//  moving_wall.hpp — wall velocity carried to the kernel wall stage
// ============================================================================
//
//  A moving wall reflects with an extra momentum term, so it cannot be
//  expressed as a node value.  The condition stores the zone and velocity; the
//  assembly copies them into the block's zone wall velocity table, which
//  apply_cut_link_wall reads while it walks the cut links.

#include <OpenCAL/boundaries/moment/boundary.hpp>
#include <OpenCAL/core/types.hpp>

#include <array>
#include <cstdint>
#include <memory>

namespace opencal::boundaries::moment
{

    template <int D, class MacroT = core::real_t, class PiT = core::real_t>
    class MovingWall final : public IMomentBoundary<D, MacroT, PiT>
    {
      public:
        using base_t = IMomentBoundary<D, MacroT, PiT>;

        explicit MovingWall(const BoundarySpec &spec)
            : zone_(spec.zone_id), velocity_(spec.velocity)
        {
        }

        const char *name() const override
        {
            return "MovingWall";
        }

        std::int16_t zone_id() const
        {
            return zone_;
        }
        const std::array<core::real_t, 3> &velocity() const
        {
            return velocity_;
        }

        static std::unique_ptr<base_t> make(const BoundarySpec &spec)
        {
            return std::make_unique<MovingWall>(spec);
        }

      private:
        std::int16_t zone_;
        std::array<core::real_t, 3> velocity_;
    };

} // namespace opencal::boundaries::moment
