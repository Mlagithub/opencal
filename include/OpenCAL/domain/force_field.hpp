#pragma once

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/field_storage.hpp>

namespace opencal::domain
{

    /**
     * @brief Optional per-node force view (SoA layout).
     *
     * Carries grid dimensions for consistency with PdfView / MacroView.
     * Provides non-owning access to body-force vectors Fx, Fy, Fz for every node.
     */
    class ForceView
    {
      public:
        ForceView()
            : fx_(nullptr), fy_(nullptr), fz_(nullptr), num_nodes_(0), nx_(0), ny_(0), nz_(1),
              per_x_(false), per_y_(false), per_z_(false)
        {
        }

        explicit ForceView(FieldStorage &storage, core::Index nx = 0, core::Index ny = 0,
                           core::Index nz = 1, bool per_x = false, bool per_y = false,
                           bool per_z = false)
            : fx_(storage.component(0)), fy_(storage.component(1)), fz_(storage.component(2)),
              num_nodes_(storage.num_nodes()), nx_(nx), ny_(ny), nz_(nz), per_x_(per_x),
              per_y_(per_y), per_z_(per_z)
        {
            component_stride_ = storage.padded_nodes();
        }

        ForceView(core::real_t *fx, core::real_t *fy, core::real_t *fz, core::Index num_nodes,
                  core::Index nx = 0, core::Index ny = 0, core::Index nz = 1, bool per_x = false,
                  bool per_y = false, bool per_z = false)
            : fx_(fx), fy_(fy), fz_(fz), num_nodes_(num_nodes), nx_(nx), ny_(ny), nz_(nz),
              per_x_(per_x), per_y_(per_y), per_z_(per_z)
        {
            component_stride_ = num_nodes;
        }

        core::Index num_nodes() const
        {
            return num_nodes_;
        }

        /// Element stride between the fx / fy / fz component arrays.
        core::Index component_stride() const
        {
            return component_stride_;
        }

        // ---- Topology queries ----
        core::Index nx() const
        {
            return nx_;
        }
        core::Index ny() const
        {
            return ny_;
        }
        core::Index nz() const
        {
            return nz_;
        }
        bool per_x() const
        {
            return per_x_;
        }
        bool per_y() const
        {
            return per_y_;
        }
        bool per_z() const
        {
            return per_z_;
        }
        bool is_3d() const
        {
            return nz_ > 1;
        }

        // Hot path
        inline core::Vector<core::real_t, 3> force(core::Index idx) const
        {
            return {fx_[idx], fy_[idx], fz_[idx]};
        }

        inline void set_force(core::Index idx, const core::Vector<core::real_t, 3> &F)
        {
            fx_[idx] = F[0];
            fy_[idx] = F[1];
            fz_[idx] = F[2];
        }

        inline void set_fx(core::Index idx, core::real_t val)
        {
            fx_[idx] = val;
        }
        inline void set_fy(core::Index idx, core::real_t val)
        {
            fy_[idx] = val;
        }
        inline void set_fz(core::Index idx, core::real_t val)
        {
            fz_[idx] = val;
        }

        core::real_t *fx_data()
        {
            return fx_;
        }
        core::real_t *fy_data()
        {
            return fy_;
        }
        core::real_t *fz_data()
        {
            return fz_;
        }
        const core::real_t *fx_data() const
        {
            return fx_;
        }
        const core::real_t *fy_data() const
        {
            return fy_;
        }
        const core::real_t *fz_data() const
        {
            return fz_;
        }

        // Cold path
        static constexpr int num_components()
        {
            return 3;
        }
        const core::real_t *component_data(int c) const
        {
            switch (c)
            {
            case 0:
                return fx_;
            case 1:
                return fy_;
            case 2:
                return fz_;
            default:
                ASSERT_ENSURE(false, PreconditionFailed, "Invalid component index in ForceView");
                return nullptr;
            }
        }
        static const char *component_name(int c)
        {
            switch (c)
            {
            case 0:
                return "fx";
            case 1:
                return "fy";
            case 2:
                return "fz";
            default:
                return "unknown";
            }
        }

      private:
        core::real_t *fx_;
        core::real_t *fy_;
        core::real_t *fz_;
        core::Index num_nodes_;
        core::Index component_stride_ = 0;
        core::Index nx_, ny_, nz_;
        bool per_x_, per_y_, per_z_;
    };

} // namespace opencal::domain
