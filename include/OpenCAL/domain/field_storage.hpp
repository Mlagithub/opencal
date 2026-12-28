#pragma once
// ============================================================================
//  field_storage.hpp — owning storage for all field types (SoA)
// ============================================================================
//
//  Layout: component-major SoA — component c occupies
//    data[c * padded_stride] .. data[c * padded_stride + num_nodes - 1]
//
//  StorageT is the physical element type (double / float / int16_t); conversion
//  to compute precision happens at the accessor boundary, never inside formulas.
//
//  align pads each component row to a multiple of align elements so vector
//  loads stay aligned. align == 1 yields padded_stride == num_nodes.
//
//  FieldStorage names the default instantiation: compute precision, unpacked.

#include <OpenCAL/core/types.hpp>

#include <algorithm>
#include <memory>
#include <vector>

namespace opencal::domain
{

    template <class StorageT = core::real_t> class BasicFieldStorage
    {
      public:
        using storage_t = StorageT;

        BasicFieldStorage(core::Index num_nodes, core::Index num_components,
                          StorageT init = StorageT{}, core::Index align = 1)
            : num_nodes_(num_nodes), padded_nodes_(round_up(num_nodes, align)),
              num_components_(num_components), data_(padded_nodes_ * num_components, init)
        {
        }

        core::Index num_nodes() const
        {
            return num_nodes_;
        }
        /// Padded per-component stride (>= num_nodes(); equal when align == 1).
        core::Index padded_nodes() const
        {
            return padded_nodes_;
        }
        core::Index num_components() const
        {
            return num_components_;
        }

        /// Raw pointer to the flat buffer (component-major, padded stride).
        StorageT *data()
        {
            return data_.data();
        }
        const StorageT *data() const
        {
            return data_.data();
        }

        /// Pointer to the start of component c.
        StorageT *component(core::Index c)
        {
            return data() + c * padded_nodes_;
        }
        const StorageT *component(core::Index c) const
        {
            return data() + c * padded_nodes_;
        }

        void fill(StorageT val)
        {
            std::fill(data_.begin(), data_.end(), val);
        }
        void fill(core::Index c, StorageT val)
        {
            std::fill_n(component(c), padded_nodes_, val);
        }

      private:
        static core::Index round_up(core::Index n, core::Index a)
        {
            return (a <= 1) ? n : ((n + a - 1) / a) * a;
        }

        core::Index num_nodes_;
        core::Index padded_nodes_;
        core::Index num_components_;
        std::vector<StorageT> data_;
    };

    /// Default instantiation: compute precision, unpacked.
    using FieldStorage = BasicFieldStorage<core::real_t>;

    template <class StorageT> using FieldStorageT = BasicFieldStorage<StorageT>;

    template <class StorageT>
    std::shared_ptr<BasicFieldStorage<StorageT>> make_field_storage(core::Index num_nodes,
                                                                    core::Index num_components,
                                                                    core::Index align = 1)
    {
        return std::make_shared<BasicFieldStorage<StorageT>>(num_nodes, num_components, StorageT{},
                                                             align);
    }

} // namespace opencal::domain
