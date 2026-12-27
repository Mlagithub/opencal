#pragma once
// ============================================================================
//  view.hpp — compute-side accessors for one MomentState
// ============================================================================
//
//  Loads convert storage -> compute precision and stores convert back, so
//  kernels never see the element type held in memory.
//
//  A view is pinned to the state passed at construction.  After swap(), build
//  a view from the new current() instead of reusing the old one: the old view
//  still addresses the buffer it was created from, which is now the next
//  layer.

#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/any_field_view.hpp>
#include <OpenCAL/domain/storage_codec.hpp>

#include <type_traits>

namespace opencal::representation::moment
{

    using core::Index;
    using core::real_t;

    template <int D, class MacroT = real_t, class PiT = real_t>
    class MomentView
    {
    public:
        using layout = MomentLayout<D>;
        using macro_codec_t = domain::ValueCodec<MacroT>;
        using pi_codec_t = domain::ValueCodec<PiT>;
        using macro_params_t = typename macro_codec_t::Params;
        using pi_params_t = typename pi_codec_t::Params;

        MomentView(MomentState<D, MacroT, PiT> &state,
                   const macro_params_t &macro_params = macro_params_t{},
                   const pi_params_t &pi_params = pi_params_t{})
            : macro_(state.macro.data()),
              pi_(state.pi.data()),
              macro_stride_(state.macro.padded_nodes()),
              pi_stride_(state.pi.padded_nodes()),
              num_nodes_(state.macro.num_nodes()),
              macro_params_(macro_params),
              pi_params_(pi_params)
        {
        }

        Index num_nodes() const { return num_nodes_; }

        real_t rho(Index i) const
        {
            return macro_codec_t::load(macro_[i], macro_params_);
        }

        real_t u(Index i, int d) const
        {
            return macro_codec_t::load(
                macro_[static_cast<Index>(d + 1) * macro_stride_ + i],
                macro_params_);
        }

        /// Component c of Pi (see MomentLayout::pi_index for the ordering).
        real_t pi(Index i, int c) const
        {
            return pi_codec_t::load(
                pi_[static_cast<Index>(c) * pi_stride_ + i],
                pi_params_);
        }

        /// Symmetric pair (a, b) of Pi.
        real_t pi(Index i, int a, int b) const
        {
            return pi(i, layout::pi_index(a, b));
        }

        /// Raw component-major storage handles for consumers that bind the
        /// moment state to a representation-neutral transfer or halo buffer.
        MacroT *macro_data()
        {
            return macro_;
        }
        const MacroT *macro_data() const
        {
            return macro_;
        }
        PiT *pi_data()
        {
            return pi_;
        }
        const PiT *pi_data() const
        {
            return pi_;
        }
        Index macro_stride() const
        {
            return macro_stride_;
        }
        Index pi_stride() const
        {
            return pi_stride_;
        }

        void set_rho(Index i, real_t v)
        {
            macro_[i] = macro_codec_t::store(v, macro_params_);
        }

        void set_u(Index i, int d, real_t v)
        {
            macro_[static_cast<Index>(d + 1) * macro_stride_ + i] =
                macro_codec_t::store(v, macro_params_);
        }

        void set_pi(Index i, int c, real_t v)
        {
            pi_[static_cast<Index>(c) * pi_stride_ + i] =
                pi_codec_t::store(v, pi_params_);
        }

        void set_pi(Index i, int a, int b, real_t v)
        {
            set_pi(i, layout::pi_index(a, b), v);
        }

        // ---- cold-path export surface ----
        // These members mirror MacroView so AnyFieldView can wrap a moment
        // view the same way it wraps a PDF or macroscopic view.  They are the
        // only place that names a component for output, which keeps the writer
        // independent of how the state is stored.

        /// rho, the D velocity components, then the independent Pi entries.
        static constexpr int num_components()
        {
            return layout::n_macro + layout::n_pi;
        }

        /// Raw pointer to component c.  Export needs compute-precision
        /// elements: a quantized Pi cannot be handed to a writer as real_t
        /// without decoding, so that combination is rejected at compile time
        /// rather than exporting garbage.
        const core::real_t *component_data(int c) const
        {
            static_assert(std::is_same_v<MacroT, core::real_t> &&
                              std::is_same_v<PiT, core::real_t>,
                          "exporting a moment view needs compute-precision "
                          "elements; decode quantized storage first");
            if (c < layout::n_macro)
                return macro_ + static_cast<Index>(c) * macro_stride_;
            return pi_ + static_cast<Index>(c - layout::n_macro) * pi_stride_;
        }

        /// Mutable counterpart of component_data(), for a kernel that writes a
        /// contiguous batch of nodes at once.  The same restriction applies:
        /// a batch write bypasses the accessor, so the element type must be
        /// compute precision.
        core::real_t *mutable_component_data(int c)
        {
            static_assert(std::is_same_v<MacroT, core::real_t> &&
                              std::is_same_v<PiT, core::real_t>,
                          "batched writes need compute-precision elements; "
                          "decode quantized storage first");
            if (c < layout::n_macro)
                return macro_ + static_cast<Index>(c) * macro_stride_;
            return pi_ + static_cast<Index>(c - layout::n_macro) * pi_stride_;
        }

        static const char *component_name(int c)
        {
            static const char *const macro_names[4] = {"rho", "ux", "uy", "uz"};
            static const char *const pi_names_2d[3] = {"pi_xx", "pi_xy",
                                                       "pi_yy"};
            static const char *const pi_names_3d[6] = {
                "pi_xx", "pi_xy", "pi_xz", "pi_yy", "pi_yz", "pi_zz"};

            if (c < 0)
                return "unknown";
            if (c < layout::n_macro)
                return macro_names[c];
            const int p = c - layout::n_macro;
            if (p >= layout::n_pi)
                return "unknown";
            if constexpr (D == 2)
                return pi_names_2d[p];
            else
                return pi_names_3d[p];
        }

        /// One vector group: components 1..D are the velocity.
        static constexpr int num_vec_groups() { return 1; }
        static domain::VecGroupInfo vec_group(int)
        {
            return {"Velocity", 1, 2, D == 3 ? 3 : -1};
        }

    private:
        MacroT *macro_; // component 0 = rho, components 1..D = velocity
        PiT *pi_;       // upper triangle of Pi
        Index macro_stride_;
        Index pi_stride_;
        Index num_nodes_;
        macro_params_t macro_params_;
        pi_params_t pi_params_;
    };

} // namespace opencal::representation::moment
