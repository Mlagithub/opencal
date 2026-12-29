#pragma once
// ============================================================================
//  state_layer.hpp — hot-path concept shared by the representations
// ============================================================================
//
//  The cold path exposes a representation through `core::IStateStorage`
//  (node count, component count, AnyFieldView).  The hot path needs a typed
//  counterpart: a concrete, non-polymorphic view that can read and write one
//  slot of a node at a given parity and compute the macroscopic state of a
//  layer.  This header defines that contract as a C++20 concept plus the two
//  adapters (PDF single-buffer AA and Moment double-buffer) that satisfy it.
//
//  The concept is a compile-time constraint on a template parameter: it adds
//  no virtual call and no type erasure to the node loop.  Adapters are cheap
//  value types (pointers and dimensions) passed by value, so instantiating a
//  sweep on `StateLayer` generates the same inlined code as naming the
//  concrete view directly.

#include <OpenCAL/core/force_velocity.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <concepts>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace opencal::representation
{

    /// Macroscopic state of one layer at a node.
    ///
    /// `u` is the stored momentum velocity (sum_i c_i f_i / rho, or the
    /// velocity components stored by a moment state).  The physical velocity
    /// under a body force adds the half-force correction; `physical_macro`
    /// below applies that correction through the single shared definition in
    /// core/force_velocity.hpp.  Keeping the two names separate is what lets a
    /// layer adapter match the collision path (which stores momentum velocity)
    /// and the observer path (which reports physical velocity) without either
    /// side re-deriving the correction.
    template <int D> struct LayerMacro
    {
        core::real_t rho = 0;
        core::Vector<core::real_t, D> u{};
    };

    /// A single time layer of a representation.  `read_macro` returns the
    /// stored momentum velocity; `physical_macro` returns the same state with
    /// the half-force correction for the given body force applied.
    template <class LayerView>
    concept StateLayerView =
        requires(const LayerView &view, core::Index i, const core::Vector<core::real_t, 3> &force)
    {
        {view.read_macro(i)};
        {view.physical_macro(i, force)};
    };

    /// Hot-path contract of a representation.
    ///
    /// `read`/`write` address one logical slot of one node at a given parity;
    /// `layer(parity)` returns the view of that time layer, whose `read_macro`
    /// yields (rho, u).  `num_slots` is the number of stored slots per node.
    template <class Layer>
    concept StateLayer =
        requires(Layer layer, const Layer const_layer, core::Index i, int q, int parity)
    {
        {const_layer.num_nodes()}->std::convertible_to<core::Index>;
        {Layer::num_slots()}->std::convertible_to<int>;
        {const_layer.read(i, q, parity)}->std::convertible_to<core::real_t>;
        {layer.write(i, q, parity) = core::real_t{0}};
        {const_layer.layer(parity)}->StateLayerView;
    };

} // namespace opencal::representation

// ============================================================================
//  PDF adapter — single-buffer AA layout
// ============================================================================
namespace opencal::representation::pdf
{

    /// One parity layer of a single-buffer PDF distribution.
    template <typename Lattice> class PdfLayerView
    {
      public:
        PdfLayerView(const PdfView<Lattice> &view, int parity) : view_(&view), parity_(parity)
        {
        }

        LayerMacro<Lattice::D> read_macro(core::Index i) const
        {
            constexpr int Q = Lattice::Q;
            constexpr int D = Lattice::D;
            LayerMacro<D> macro;
            core::real_t rho = 0;
            core::Vector<core::real_t, D> momentum{};
            for (int q = 0; q < Q; ++q)
            {
                const core::real_t fq = view_->read(i, q, parity_);
                rho += fq;
                for (int d = 0; d < D; ++d)
                    momentum[d] += fq * static_cast<core::real_t>(Lattice::c_at(q, d));
            }
            macro.rho = rho;
            // 与碰撞路径同一写法：先取倒数再乘，避免除法的末位差异。
            const core::real_t inv_rho = core::real_t(1) / rho;
            for (int d = 0; d < D; ++d)
                macro.u[d] = momentum[d] * inv_rho;
            return macro;
        }

        /// Physical velocity for a body force: read_macro plus F / (2 rho).
        LayerMacro<Lattice::D> physical_macro(core::Index i,
                                              const core::Vector<core::real_t, 3> &force) const
        {
            constexpr int D = Lattice::D;
            LayerMacro<D> macro = read_macro(i);
            core::real_t u_raw[D];
            core::real_t f[D];
            core::real_t u_phys[D];
            for (int d = 0; d < D; ++d)
            {
                u_raw[d] = macro.u[d];
                f[d] = force[d];
            }
            core::effective_velocity_d<D>(macro.rho, u_raw, f, u_phys);
            for (int d = 0; d < D; ++d)
                macro.u[d] = u_phys[d];
            return macro;
        }

      private:
        const PdfView<Lattice> *view_;
        int parity_;
    };

    /// `StateLayer` adapter over a single-buffer PDF view.  The view is a
    /// cheap handle (buffer pointer and dimensions) and is stored by value, so
    /// the adapter never dangles when the caller passes a temporary view.
    template <typename Lattice> class PdfStateLayer
    {
      public:
        explicit PdfStateLayer(PdfView<Lattice> view) : view_(std::move(view))
        {
        }

        core::Index num_nodes() const
        {
            return view_.num_nodes();
        }

        static constexpr int num_slots()
        {
            return Lattice::Q;
        }

        core::real_t read(core::Index i, int q, int parity) const
        {
            return view_.read(i, q, parity);
        }

        core::real_t &write(core::Index i, int q, int parity)
        {
            return view_.write(i, q, parity);
        }

        PdfLayerView<Lattice> layer(int parity) const
        {
            return PdfLayerView<Lattice>(view_, parity);
        }

        bool per_x() const
        {
            return view_.per_x();
        }
        bool per_y() const
        {
            return view_.per_y();
        }
        bool per_z() const
        {
            return view_.per_z();
        }

      private:
        PdfView<Lattice> view_;
    };

} // namespace opencal::representation::pdf

// ============================================================================
//  Moment adapter — double-buffered rho/u/Pi layout
// ============================================================================
namespace opencal::representation::moment
{

    /// One time layer of a Moment state.  Slot order matches the stored
    /// component order: rho, u[0..D-1], then the upper triangle of Pi.
    template <int D, class MacroT = core::real_t, class PiT = core::real_t> class MomentLayerView
    {
      public:
        explicit MomentLayerView(const MomentView<D, MacroT, PiT> &view) : view_(view)
        {
        }

        LayerMacro<D> read_macro(core::Index i) const
        {
            LayerMacro<D> macro;
            macro.rho = view_.rho(i);
            for (int d = 0; d < D; ++d)
                macro.u[d] = view_.u(i, d);
            return macro;
        }

        /// Physical velocity for a body force: stored momentum velocity plus
        /// F / (2 rho), the same correction the observer path applies.
        LayerMacro<D> physical_macro(core::Index i,
                                     const core::Vector<core::real_t, 3> &force) const
        {
            LayerMacro<D> macro = read_macro(i);
            core::real_t u_raw[D];
            core::real_t f[D];
            core::real_t u_phys[D];
            for (int d = 0; d < D; ++d)
            {
                u_raw[d] = macro.u[d];
                f[d] = force[d];
            }
            core::effective_velocity_d<D>(macro.rho, u_raw, f, u_phys);
            for (int d = 0; d < D; ++d)
                macro.u[d] = u_phys[d];
            return macro;
        }

        const MomentView<D, MacroT, PiT> &view() const
        {
            return view_;
        }

      private:
        MomentView<D, MacroT, PiT> view_;
    };

    /// `StateLayer` adapter over a double-buffered Moment state.
    ///
    /// The storage owns two layers (`current` / `next`) and the scheme flips
    /// them on swap; the adapter remembers which parity the current layer has
    /// so `layer(parity)` can select the matching buffer.  Slot-level access
    /// requires the storage element types to be the compute precision, which
    /// is the default instantiation.
    template <int D, class MacroT = core::real_t, class PiT = core::real_t> class MomentStateLayer
    {
        static_assert(std::is_same_v<MacroT, core::real_t> && std::is_same_v<PiT, core::real_t>,
                      "MomentStateLayer slot access requires compute-precision storage");

      public:
        using layout = MomentLayout<D>;

        MomentStateLayer(MomentStorage<D, MacroT, PiT> &storage, int current_parity)
            : storage_(&storage), parity_(current_parity), generation_(storage.generation())
        {
        }

        core::Index num_nodes() const
        {
            return storage_->current().macro.num_nodes();
        }

        static constexpr int num_slots()
        {
            return layout::n_macro + layout::n_pi;
        }

        core::real_t read(core::Index i, int q, int parity) const
        {
            return slot_value(view_for(parity), i, q);
        }

        core::real_t &write(core::Index i, int q, int parity)
        {
            return slot_ref(view_for(parity), i, q);
        }

        MomentLayerView<D, MacroT, PiT> layer(int parity) const
        {
            return MomentLayerView<D, MacroT, PiT>(view_for(parity));
        }

        /// Flip the parity the adapter attributes to the current layer.  Called
        /// right after the storage swap so `layer(parity)` keeps selecting the
        /// buffer the scheme is reading; the call also re-syncs the generation
        /// the accessors check.
        void set_parity(int parity)
        {
            parity_ = parity;
            generation_ = storage_->generation();
        }

        /// True after the storage swapped (or restored) without the adapter
        /// being told.  A stale adapter would silently read the wrong layer, so
        /// accessors assert on it in builds with hot assertions and tests can
        /// query it directly.
        bool stale() const
        {
            return generation_ != storage_->generation();
        }

      private:
        MomentView<D, MacroT, PiT> view_for(int parity) const
        {
            LBM_HOT_ASSERT(generation_ == storage_->generation());
            MomentState<D, MacroT, PiT> &state =
                parity == parity_ ? storage_->current() : storage_->next();
            return MomentView<D, MacroT, PiT>(state);
        }

        static core::real_t slot_value(const MomentView<D, MacroT, PiT> &view, core::Index i, int q)
        {
            if (q < layout::n_macro)
                return view.macro_data()[static_cast<core::Index>(q) * view.macro_stride() + i];
            const int c = q - layout::n_macro;
            return view.pi_data()[static_cast<core::Index>(c) * view.pi_stride() + i];
        }

        static core::real_t &slot_ref(const MomentView<D, MacroT, PiT> &view, core::Index i, int q)
        {
            if (q < layout::n_macro)
                return const_cast<core::real_t &>(
                    view.macro_data()[static_cast<core::Index>(q) * view.macro_stride() + i]);
            const int c = q - layout::n_macro;
            return const_cast<core::real_t &>(
                view.pi_data()[static_cast<core::Index>(c) * view.pi_stride() + i]);
        }

        MomentStorage<D, MacroT, PiT> *storage_;
        int parity_;
        std::uint64_t generation_;
    };

} // namespace opencal::representation::moment
