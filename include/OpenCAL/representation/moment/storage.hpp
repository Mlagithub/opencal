#pragma once
// ============================================================================
//  storage.hpp — LBM state as rho, u, Pi
// ============================================================================
//
//  A lattice site is described by three macroscopic quantities:
//    rho   density
//    u     velocity, D components
//    Pi    non-equilibrium part of the second moment
//
//  Pi is symmetric, so only its independent upper-triangle components are
//  stored.  The linear order is row by row —
//    D=2: xx, xy, yy
//    D=3: xx, xy, xz, yy, yz, zz
//  — and pi_index(i, j) is the single authority for that mapping, so no
//  consumer hard-codes an offset.
//
//  Two complete layers are owned at once because a step reads neighbour
//  values from the old layer while writing the new one; one layer would
//  overwrite data that has not been consumed yet.  The selection is exposed
//  only as current()/next()/swap(): a caller never names a layer by index,
//  so the step and its observers cannot drift onto opposite buffers.
//
//  Macro and Pi have independent element types.  Density and velocity stay in
//  compute precision while Pi may be quantized, which keeps the bandwidth
//  dominated part of the state compact.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/domain/storage_codec.hpp>

#include <cstdint>
#include <stdexcept>

namespace opencal::representation::moment
{

    using core::Index;
    using core::real_t;

    template <int D> struct MomentLayout
    {
        static_assert(D == 2 || D == 3, "MomentLayout supports D=2 or D=3");

        static constexpr int dim = D;
        static constexpr int n_u = D;
        /// rho followed by the D velocity components.
        static constexpr int n_macro = 1 + D;
        /// Independent components of a symmetric DxD tensor.
        static constexpr int n_pi = D * (D + 1) / 2;

        /// Linear index of the symmetric pair (i, j) in the stored triangle.
        /// Row-major: (0,0), (0,1), ..., (0,D-1), (1,1), ...
        static constexpr int pi_index(int i, int j)
        {
            if (i > j)
            {
                const int t = i;
                i = j;
                j = t;
            }
            return i * D - i * (i - 1) / 2 + (j - i);
        }
    };

    /// One complete time layer.
    template <int D, class MacroT, class PiT> struct MomentState
    {
        using layout = MomentLayout<D>;

        MomentState(Index num_nodes, Index align)
            : macro(num_nodes, layout::n_macro, MacroT{}, align),
              pi(num_nodes, layout::n_pi, PiT{}, align)
        {
        }

        domain::BasicFieldStorage<MacroT> macro; // rho, ux, uy[, uz]
        domain::BasicFieldStorage<PiT> pi;       // upper triangle of Pi
    };

    /// Double-buffered owner of the moment state.
    template <int D, class MacroT = real_t, class PiT = real_t> class MomentStorage
    {
      public:
        using layout = MomentLayout<D>;
        using state_t = MomentState<D, MacroT, PiT>;
        using macro_params_t = typename domain::ValueCodec<MacroT>::Params;
        using pi_params_t = typename domain::ValueCodec<PiT>::Params;

        explicit MomentStorage(Index num_nodes, Index align = 1)
            : states_{state_t(num_nodes, align), state_t(num_nodes, align)}
        {
        }

        /// Layer read by the current step.
        state_t &current()
        {
            return states_[current_];
        }
        const state_t &current() const
        {
            return states_[current_];
        }

        /// Layer written by the current step.
        state_t &next()
        {
            return states_[current_ ^ 1];
        }
        const state_t &next() const
        {
            return states_[current_ ^ 1];
        }

        /// Make the layer just written the one read by the next step.
        void swap()
        {
            current_ ^= 1;
            ++generation_;
        }

        /// Counts layer flips and restores.  An adapter that cached the layer
        /// it points at compares this value to detect that the storage moved
        /// underneath it instead of silently reading the other layer.
        std::uint64_t generation() const
        {
            return generation_;
        }

        /// Physical layer index, independent of which one is current.  Used by
        /// serialisation so a checkpoint always stores layer 0 then layer 1.
        state_t &state(int index)
        {
            return states_[index & 1];
        }
        const state_t &state(int index) const
        {
            return states_[index & 1];
        }

        int current_index() const
        {
            return current_;
        }

        void set_current_index(int index)
        {
            if (index != 0 && index != 1)
                throw std::invalid_argument("MomentStorage: layer index must be 0 or 1");
            if (current_ != index)
            {
                current_ = index;
                ++generation_;
            }
        }

        Index num_nodes() const
        {
            return states_[0].macro.num_nodes();
        }

        const macro_params_t &macro_params() const
        {
            return macro_params_;
        }
        void set_macro_params(const macro_params_t &p)
        {
            macro_params_ = p;
        }

        const pi_params_t &pi_params() const
        {
            return pi_params_;
        }
        void set_pi_params(const pi_params_t &p)
        {
            pi_params_ = p;
        }

      private:
        state_t states_[2];
        int current_ = 0;
        std::uint64_t generation_ = 0;
        macro_params_t macro_params_{};
        pi_params_t pi_params_{};
    };

} // namespace opencal::representation::moment
