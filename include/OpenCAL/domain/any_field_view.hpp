#pragma once

#include <OpenCAL/core/types.hpp>

#include <type_traits>
#include <utility>

namespace opencal::domain
{

    namespace detail
    {
        template <typename T, typename = void> struct HasParityRead : std::false_type
        {
        };

        template <typename T>
        struct HasParityRead<T, std::void_t<decltype(std::declval<const T &>().read(
                                    std::declval<core::Index>(), 0, 0))>> : std::true_type
        {
        };
    } // namespace detail

    /**
     * @brief Vector component group descriptor.
     *
     * Produced by concrete View types (e.g. MacroView) and consumed by IO writers
     * so that velocity components are exported as a single 3-component VTK vector
     * rather than three separate scalars.
     */
    struct VecGroupInfo
    {
        const char *name; ///< e.g. "Velocity"
        int x_idx;        ///< component index for x
        int y_idx;        ///< component index for y
        int z_idx;        ///< component index for z, or -1 for 2D
    };

    /**
     * @brief Type-erased, non-owning view of ANY field — for IO cold paths only.
     */
    class AnyFieldView
    {
      public:
        template <typename ViewT>
        AnyFieldView(const ViewT &view)
            : num_nodes_(view.num_nodes()), num_components_(ViewT::num_components()),
              num_vec_groups_(ViewT::num_vec_groups()),
              data_fn_([](const void *p, int c) -> const core::real_t *
                       { return static_cast<const ViewT *>(p)->component_data(c); }),
              read_fn_(
                  [](const void *p, core::Index idx, int q, int parity) -> core::real_t
                  {
                      if constexpr (detail::HasParityRead<ViewT>::value)
                      {
                          return static_cast<const ViewT *>(p)->read(idx, q, parity);
                      }
                      else
                      {
                          (void)p;
                          (void)idx;
                          (void)q;
                          (void)parity;
                          return core::real_t(0);
                      }
                  }),
              name_fn_([](int c) -> const char * { return ViewT::component_name(c); }),
              vec_group_fn_([](const void *p, int g) -> VecGroupInfo
                            { return static_cast<const ViewT *>(p)->vec_group(g); }),
              ptr_(&view)
        {
        }

        core::Index num_nodes() const
        {
            return num_nodes_;
        }
        int num_components() const
        {
            return num_components_;
        }
        int num_vec_groups() const
        {
            return num_vec_groups_;
        }
        const core::real_t *data(int c) const
        {
            return data_fn_(ptr_, c);
        }
        core::real_t read(core::Index idx, int q, int parity) const
        {
            return read_fn_(ptr_, idx, q, parity);
        }
        const char *name(int c) const
        {
            return name_fn_(c);
        }
        VecGroupInfo vec_group(int g) const
        {
            return vec_group_fn_(ptr_, g);
        }

      private:
        core::Index num_nodes_;
        int num_components_;
        int num_vec_groups_;
        const core::real_t *(*data_fn_)(const void *, int);
        core::real_t (*read_fn_)(const void *, core::Index, int, int);
        const char *(*name_fn_)(int);
        VecGroupInfo (*vec_group_fn_)(const void *, int);
        const void *ptr_;
    };

} // namespace opencal::domain
