#pragma once

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/lattice_slot.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/field_storage.hpp>

#include <cstdio>

namespace opencal::representation::pdf
{

    /**
     * @brief View for macroscopic fields (density, velocity).
     *
     * Carries grid dimensions and periodicity flags so that downstream
     * code (BCs, collision, IO) can query Nx/Ny/Nz directly from the View
     * instead of receiving them as separate parameters.
     */
    class MacroView
    {
      public:
        explicit MacroView(domain::FieldStorage &storage, core::Index nx = 0, core::Index ny = 0,
                           core::Index nz = 1, bool per_x = false, bool per_y = false,
                           bool per_z = false)
            : rho_(storage.component(0)), ux_(storage.component(1)), uy_(storage.component(2)),
              uz_(storage.component(3)), num_nodes_(storage.num_nodes()), nx_(nx), ny_(ny), nz_(nz),
              per_x_(per_x), per_y_(per_y), per_z_(per_z)
        {
        }

        MacroView(core::real_t *rho, core::real_t *ux, core::real_t *uy, core::real_t *uz,
                  core::Index num_nodes, core::Index nx = 0, core::Index ny = 0, core::Index nz = 1,
                  bool per_x = false, bool per_y = false, bool per_z = false)
            : rho_(rho), ux_(ux), uy_(uy), uz_(uz), num_nodes_(num_nodes), nx_(nx), ny_(ny),
              nz_(nz), per_x_(per_x), per_y_(per_y), per_z_(per_z)
        {
        }

        core::Index num_nodes() const
        {
            return num_nodes_;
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
        inline core::real_t &rho(core::Index idx)
        {
            ASSERT_INDEX_IN(idx, num_nodes_);
            return rho_[idx];
        }
        inline const core::real_t &rho(core::Index idx) const
        {
            ASSERT_INDEX_IN(idx, num_nodes_);
            return rho_[idx];
        }

        inline core::real_t &ux(core::Index idx)
        {
            ASSERT_INDEX_IN(idx, num_nodes_);
            return ux_[idx];
        }
        inline const core::real_t &ux(core::Index idx) const
        {
            ASSERT_INDEX_IN(idx, num_nodes_);
            return ux_[idx];
        }

        inline core::real_t &uy(core::Index idx)
        {
            ASSERT_INDEX_IN(idx, num_nodes_);
            return uy_[idx];
        }
        inline const core::real_t &uy(core::Index idx) const
        {
            ASSERT_INDEX_IN(idx, num_nodes_);
            return uy_[idx];
        }

        inline core::real_t &uz(core::Index idx)
        {
            ASSERT_INDEX_IN(idx, num_nodes_);
            return uz_[idx];
        }
        inline const core::real_t &uz(core::Index idx) const
        {
            ASSERT_INDEX_IN(idx, num_nodes_);
            return uz_[idx];
        }

        template <int D> inline core::Vector<core::real_t, D> velocity(core::Index idx) const
        {
            core::Vector<core::real_t, D> u;
            u[0] = ux_[idx];
            if constexpr (D >= 2)
                u[1] = uy_[idx];
            if constexpr (D >= 3)
                u[2] = uz_[idx];
            return u;
        }

        template <int D>
        inline void set_velocity(core::Index idx, const core::Vector<core::real_t, D> &u)
        {
            ux_[idx] = u[0];
            if constexpr (D >= 2)
                uy_[idx] = u[1];
            if constexpr (D >= 3)
                uz_[idx] = u[2];
        }

        // Direct access to raw pointers for SIMD/OpenMP operations
        core::real_t *rho_data()
        {
            return rho_;
        }
        const core::real_t *rho_data() const
        {
            return rho_;
        }
        core::real_t *ux_data()
        {
            return ux_;
        }
        const core::real_t *ux_data() const
        {
            return ux_;
        }
        core::real_t *uy_data()
        {
            return uy_;
        }
        const core::real_t *uy_data() const
        {
            return uy_;
        }
        core::real_t *uz_data()
        {
            return uz_;
        }
        const core::real_t *uz_data() const
        {
            return uz_;
        }

        // Cold path
        static constexpr int num_components()
        {
            return 4;
        }
        const core::real_t *component_data(int c) const
        {
            switch (c)
            {
            case 0:
                return rho_;
            case 1:
                return ux_;
            case 2:
                return uy_;
            case 3:
                return uz_;
            default:
                ASSERT_ENSURE(false, PreconditionFailed, "Invalid component index in MacroView");
                return nullptr;
            }
        }
        core::real_t *component_data(int c)
        {
            switch (c)
            {
            case 0:
                return rho_;
            case 1:
                return ux_;
            case 2:
                return uy_;
            case 3:
                return uz_;
            default:
                ASSERT_ENSURE(false, PreconditionFailed, "Invalid component index in MacroView");
                return nullptr;
            }
        }
        static const char *component_name(int c)
        {
            switch (c)
            {
            case 0:
                return "rho";
            case 1:
                return "ux";
            case 2:
                return "uy";
            case 3:
                return "uz";
            default:
                return "unknown";
            }
        }

        /// Vector groups: one group {rho=0, ux=1, uy=2, uz=3} → Velocity (indices 1,2,3)
        static constexpr int num_vec_groups()
        {
            return 1;
        }
        static domain::VecGroupInfo vec_group(int /*g*/)
        {
            // g == 0: velocity vector from ux/uy/uz
            return {"Velocity", /*x=*/1, /*y=*/2, /*z=*/3};
        }

      private:
        core::real_t *rho_;
        core::real_t *ux_;
        core::real_t *uy_;
        core::real_t *uz_;
        core::Index num_nodes_;
        core::Index nx_, ny_, nz_;
        bool per_x_, per_y_, per_z_;
    };

    /**
     * @brief Single-component scalar view (temperature, concentration, etc.).
     *
     * Carries grid dimensions for consistency with other View types.
     */
    class ScalarView
    {
      public:
        explicit ScalarView(domain::FieldStorage &storage, core::Index nx = 0, core::Index ny = 0,
                            core::Index nz = 1, bool per_x = false, bool per_y = false,
                            bool per_z = false)
            : data_(storage.data()), num_nodes_(storage.num_nodes()), nx_(nx), ny_(ny), nz_(nz),
              per_x_(per_x), per_y_(per_y), per_z_(per_z)
        {
        }

        ScalarView(core::real_t *data, core::Index num_nodes, core::Index nx = 0,
                   core::Index ny = 0, core::Index nz = 1, bool per_x = false, bool per_y = false,
                   bool per_z = false)
            : data_(data), num_nodes_(num_nodes), nx_(nx), ny_(ny), nz_(nz), per_x_(per_x),
              per_y_(per_y), per_z_(per_z)
        {
        }

        core::Index num_nodes() const
        {
            return num_nodes_;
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
        core::real_t &operator()(core::Index idx)
        {
            return data_[idx];
        }
        const core::real_t &operator()(core::Index idx) const
        {
            return data_[idx];
        }

        core::real_t &value(core::Index idx)
        {
            return data_[idx];
        }
        const core::real_t &value(core::Index idx) const
        {
            return data_[idx];
        }

        core::real_t *data()
        {
            return data_;
        }
        const core::real_t *data() const
        {
            return data_;
        }

        // Cold path
        static constexpr int num_components()
        {
            return 1;
        }
        const core::real_t *component_data(int /*c*/) const
        {
            return data_;
        }
        static const char *component_name(int /*c*/)
        {
            return "value";
        }

        static constexpr int num_vec_groups()
        {
            return 0;
        }
        static domain::VecGroupInfo vec_group(int /*g*/)
        {
            return {nullptr, -1, -1, -1};
        }

      private:
        core::real_t *data_;
        core::Index num_nodes_;
        core::Index nx_, ny_, nz_;
        bool per_x_, per_y_, per_z_;
    };

    /**
     * @brief Non-owning view for particle distribution functions (f_i).
     *
     * Carries grid dimensions and periodicity flags.  The neighbor()
     * member function replaces the free function neighbor_index().
     *
     * Direction pairs share the Q slots of a node: the slot holding a logical
     * direction is swapped with its opposite on every parity change, so one
     * buffer carries the whole distribution while each slot still has a single
     * owner during a step.
     */
    template <typename Lattice> class PdfView
    {
      public:
        explicit PdfView(domain::FieldStorage &storage, core::Index nx = 0, core::Index ny = 0,
                         core::Index nz = 1, bool per_x = false, bool per_y = false,
                         bool per_z = false)
            : data_(storage.data()), num_nodes_(storage.num_nodes()),
              stride_(storage.padded_nodes()), nx_(nx), ny_(ny), nz_(nz), per_x_(per_x),
              per_y_(per_y), per_z_(per_z)
        {
        }

        PdfView(core::real_t *data, core::Index num_nodes, core::Index nx = 0, core::Index ny = 0,
                core::Index nz = 1, bool per_x = false, bool per_y = false, bool per_z = false,
                core::Index stride = 0)
            : data_(data), num_nodes_(num_nodes), stride_(stride > 0 ? stride : num_nodes),
              nx_(nx), ny_(ny), nz_(nz), per_x_(per_x), per_y_(per_y), per_z_(per_z)
        {
        }

        core::Index num_nodes() const
        {
            return num_nodes_;
        }
        core::Index stride() const
        {
            return stride_;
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
        /// Physical component index that holds logical direction q at `parity`.
        /// Reads and writes both go through this mapping so a layout change only
        /// has to touch the storage mapping, never the call sites.
        static constexpr int slot_for(int q, int parity)
        {
            return core::pdf_slot<Lattice>(q, parity);
        }

        inline const core::real_t &read(core::Index idx, int q, int parity) const
        {
            LBM_HOT_ASSERT(parity == 0 || parity == 1);
            LBM_HOT_ASSERT(q >= 0 && q < Lattice::Q);
            LBM_HOT_ASSERT(idx < num_nodes_);
            return data_[static_cast<std::size_t>(slot_for(q, parity)) * stride_ + idx];
        }

        inline core::real_t &write(core::Index idx, int q, int parity)
        {
            LBM_HOT_ASSERT(parity == 0 || parity == 1);
            LBM_HOT_ASSERT(q >= 0 && q < Lattice::Q);
            LBM_HOT_ASSERT(idx < num_nodes_);
            return data_[static_cast<std::size_t>(slot_for(q, parity)) * stride_ + idx];
        }

        /// Contiguous array of one physical slot.  The streaming pass swaps whole
        /// slots between neighbouring nodes, so it addresses a slot directly
        /// instead of going through the per-node accessors.
        inline core::real_t *slot_data(int q, int parity)
        {
            LBM_HOT_ASSERT(parity == 0 || parity == 1);
            LBM_HOT_ASSERT(q >= 0 && q < Lattice::Q);
            return data_ + static_cast<std::size_t>(slot_for(q, parity)) * stride_;
        }

        inline const core::real_t *slot_data(int q, int parity) const
        {
            LBM_HOT_ASSERT(parity == 0 || parity == 1);
            LBM_HOT_ASSERT(q >= 0 && q < Lattice::Q);
            return data_ + static_cast<std::size_t>(slot_for(q, parity)) * stride_;
        }

        inline core::real_t &f(core::Index idx, int q, int parity)
        {
            return write(idx, q, parity);
        }

        inline const core::real_t &f(core::Index idx, int q, int parity) const
        {
            return read(idx, q, parity);
        }

        /// Raw pointer to the flat SoA buffer (slot-major, Q slots per node).
        core::real_t *data()
        {
            return data_;
        }
        const core::real_t *data() const
        {
            return data_;
        }

        // Cold path
        static constexpr int num_components()
        {
            return Lattice::Q;
        }

        const core::real_t *component_data(int c) const
        {
            return data_ + static_cast<std::size_t>(c) * stride_;
        }

        static const char *component_name(int c)
        {
            static thread_local char buf[32];
            std::snprintf(buf, sizeof(buf), "f_slot%d", c);
            return buf;
        }

        static constexpr int num_vec_groups()
        {
            return 0;
        }
        static domain::VecGroupInfo vec_group(int /*g*/)
        {
            return {nullptr, -1, -1, -1};
        }

      private:
        core::real_t *data_;
        core::Index num_nodes_;
        core::Index stride_;
        core::Index nx_, ny_, nz_;
        bool per_x_, per_y_, per_z_;
    };

} // namespace opencal::representation::pdf
