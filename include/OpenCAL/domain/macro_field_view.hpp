#pragma once
// ============================================================================
//  macro_field_view.hpp — representation-neutral macroscopic field access
// ============================================================================
//
//  Observers and writers need rho and u, not a particular storage layout.
//  AnyFieldView already exposes named components for both the PDF macro view
//  and the moment view; this adapter binds those names once so output code has
//  no compile-time dependency on a representation.

#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/any_field_view.hpp>

#include <cstring>
#include <stdexcept>

namespace opencal::domain
{

    class MacroFieldView
    {
      public:
        MacroFieldView(AnyFieldView field, core::Index nx = 0, core::Index ny = 0,
                       core::Index nz = 1)
            : field_(field), nx_(nx), ny_(ny), nz_(nz), rho_(find("rho")), ux_(find("ux")),
              uy_(find("uy")), uz_(find("uz"))
        {
            if (rho_ < 0 || ux_ < 0)
            {
                throw std::invalid_argument("MacroFieldView: field has no rho/ux component");
            }
        }

        core::Index num_nodes() const
        {
            return field_.num_nodes();
        }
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

        core::real_t rho(core::Index i) const
        {
            return data(rho_)[i];
        }
        core::real_t ux(core::Index i) const
        {
            return data(ux_)[i];
        }
        core::real_t uy(core::Index i) const
        {
            return uy_ >= 0 ? data(uy_)[i] : core::real_t(0);
        }
        core::real_t uz(core::Index i) const
        {
            return uz_ >= 0 ? data(uz_)[i] : core::real_t(0);
        }

        core::real_t u(core::Index i, int d) const
        {
            switch (d)
            {
            case 0:
                return ux(i);
            case 1:
                return uy(i);
            case 2:
                return uz(i);
            default:
                return core::real_t(0);
            }
        }

        template <int D> core::Vector<core::real_t, D> velocity(core::Index i) const
        {
            core::Vector<core::real_t, D> out{};
            for (int d = 0; d < D; ++d)
                out[d] = u(i, d);
            return out;
        }

        const core::real_t *rho_data() const
        {
            return data(rho_);
        }
        const core::real_t *ux_data() const
        {
            return data(ux_);
        }
        const core::real_t *uy_data() const
        {
            return data(uy_);
        }
        const core::real_t *uz_data() const
        {
            return data(uz_);
        }

        const AnyFieldView &field() const
        {
            return field_;
        }

      private:
        int find(const char *name) const
        {
            for (int c = 0; c < field_.num_components(); ++c)
            {
                if (std::strcmp(field_.name(c), name) == 0)
                    return c;
            }
            return -1;
        }

        const core::real_t *data(int component) const
        {
            return component >= 0 ? field_.data(component) : nullptr;
        }

        AnyFieldView field_;
        core::Index nx_, ny_, nz_;
        int rho_, ux_, uy_, uz_;
    };

} // namespace opencal::domain
