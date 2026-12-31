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
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <memory>
#include <new>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace opencal::domain
{

    /// Cache-line aligned allocator for SoA field storage buffers.
    template <class T, std::size_t Alignment = 64> class AlignedAllocator
    {
      public:
        using value_type = T;

        static_assert((Alignment & (Alignment - 1)) == 0, "Alignment must be a power of two");
        static_assert(Alignment >= alignof(T), "Alignment must satisfy alignof(T)");

        AlignedAllocator() noexcept = default;

        template <class U>
        constexpr AlignedAllocator(const AlignedAllocator<U, Alignment> &) noexcept
        {
        }

        template <class U> struct rebind
        {
            using other = AlignedAllocator<U, Alignment>;
        };

        [[nodiscard]] T *allocate(std::size_t count)
        {
            if (count == 0)
            {
                return nullptr;
            }
            if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            {
                throw std::bad_alloc();
            }
            const std::size_t bytes = count * sizeof(T);
            void *pointer = nullptr;
#if defined(_WIN32)
            pointer = _aligned_malloc(bytes, Alignment);
            if (pointer == nullptr)
            {
                throw std::bad_alloc();
            }
#else
            const std::size_t effective_align =
                Alignment < alignof(void *) ? alignof(void *) : Alignment;
            if (posix_memalign(&pointer, effective_align, bytes) != 0 || pointer == nullptr)
            {
                throw std::bad_alloc();
            }
#endif
            return static_cast<T *>(pointer);
        }

        void deallocate(T *pointer, std::size_t) noexcept
        {
            if (pointer == nullptr)
            {
                return;
            }
#if defined(_WIN32)
            _aligned_free(pointer);
#else
            std::free(pointer);
#endif
        }
    };

    template <class T, class U, std::size_t Alignment>
    constexpr bool operator==(const AlignedAllocator<T, Alignment> &,
                              const AlignedAllocator<U, Alignment> &) noexcept
    {
        return true;
    }

    template <class T, class U, std::size_t Alignment>
    constexpr bool operator!=(const AlignedAllocator<T, Alignment> &,
                              const AlignedAllocator<U, Alignment> &) noexcept
    {
        return false;
    }

    template <class StorageT = core::real_t> class BasicFieldStorage
    {
      public:
        using storage_t = StorageT;

        BasicFieldStorage(core::Index num_nodes, core::Index num_components,
                          StorageT init = StorageT{}, core::Index align = 32)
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
        std::vector<StorageT, AlignedAllocator<StorageT, 64>> data_;
    };

    /// Default instantiation: compute precision, unpacked.
    using FieldStorage = BasicFieldStorage<core::real_t>;

    template <class StorageT> using FieldStorageT = BasicFieldStorage<StorageT>;

    template <class StorageT>
    std::shared_ptr<BasicFieldStorage<StorageT>> make_field_storage(core::Index num_nodes,
                                                                    core::Index num_components,
                                                                    core::Index align = 32)
    {
        return std::make_shared<BasicFieldStorage<StorageT>>(num_nodes, num_components, StorageT{},
                                                             align);
    }

} // namespace opencal::domain
