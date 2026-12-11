#pragma once

#include <cstddef>
#include <utility>

namespace opencal
{
    namespace core
    {

        namespace detail
        {
            template <std::size_t... Is, class F>
            constexpr void static_for_impl(std::index_sequence<Is...>, F &&f)
            {
                (f(std::integral_constant<std::size_t, Is>{}), ...);
            }
        } // namespace detail

        /// Compile-time unrolled loop over [0, N).  The callable receives
        /// std::integral_constant<std::size_t, I>, so I can be used as a
        /// constant expression (and therefore folded) inside the body:
        ///
        ///     core::static_for<Q>([&](auto ic) {
        ///         constexpr int I = static_cast<int>(decltype(ic)::value);
        ///         ...  // c_at(I, d), w_at(I), ... are now constants
        ///     });
        template <std::size_t N, class F>
        constexpr void static_for(F &&f)
        {
            detail::static_for_impl(std::make_index_sequence<N>{},
                                    std::forward<F>(f));
        }

    } // namespace core
} // namespace opencal
