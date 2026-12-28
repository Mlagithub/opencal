#pragma once
// ============================================================================
//  channel.hpp — typed per-node data bus + cold-path slot registry
// ============================================================================
//
//  Channel types are compile-time tags; their slot handles are allocated by
//  ChannelRegistry on the cold path so two couplings can never silently share
//  the same pointer slot.  ChannelStorage keeps the hot path as flat pointer
//  arrays indexed by integers: no map or string lookup is ever performed while
//  stepping.
//
//  Binding (cold path):
//    auto handle = block_registry.register_channel<channel::LambdaN<D>>("phase.lambda_n");
//    channels.bind_vector_in(handle, components);
//
//  Hot path:
//    channels.in_val<channel::OrderParameter>(idx)
//    channels.in_ptr<channel::LambdaN<D>>(d)[idx]
// ============================================================================

#include <OpenCAL/core/types.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace opencal::representation::pdf
{
    class MacroView;
}

namespace opencal::dynamics
{

    namespace channel
    {

        enum class ChannelKind : int
        {
            ScalarIn,
            VectorIn,
            ScalarOut,
            Macro,
        };

        inline constexpr int kMaxChannelScalars = 32;
        inline constexpr int kMaxChannelMacros = 4;

        // Compile-time channel tags.  They identify channel semantics only; the slot
        // assigned to each tag is decided at runtime by ChannelRegistry.
        // φ — order parameter output
        struct OrderParameter
        {
        };

        // λ n — Allen-Cahn sharpening flux
        template <int D> struct LambdaN
        {
            static constexpr int dim = D;
        };

        // ∇μ — Cahn-Hilliard potential gradient
        template <int D> struct GradMu
        {
            static constexpr int dim = D;
        };

        // cross-distribution MacroView reference
        struct AdvectionVelocity
        {
        };

        // m^(φC) — ZCS mass flux correction
        template <int D> struct MPhiC
        {
            static constexpr int dim = D;
        };

        // ∇ρ — ZCS density gradient
        template <int D> struct GradRho
        {
            static constexpr int dim = D;
        };

        enum class ChannelTagId : int
        {
            OrderParameter = 0,
            LambdaN,
            GradMu,
            AdvectionVelocity,
            MPhiC,
            GradRho,
            Count,
        };

        inline constexpr int kChannelTagCount = static_cast<int>(ChannelTagId::Count);

        // Per-tag metadata used by both registration and typed hot-path lookup.  The
        // tag index is a compile-time key into ChannelHandles; it is not a slot.
        template <typename Channel> struct ChannelTraits;

        template <> struct ChannelTraits<OrderParameter>
        {
            static constexpr int tag_index = static_cast<int>(ChannelTagId::OrderParameter);
            static constexpr int width = 1;
            static constexpr ChannelKind kind = ChannelKind::ScalarOut;
            static constexpr const char *type_name = "OrderParameter";
        };

        template <int D> struct ChannelTraits<LambdaN<D>>
        {
            static constexpr int tag_index = static_cast<int>(ChannelTagId::LambdaN);
            static constexpr int width = D;
            static constexpr ChannelKind kind = ChannelKind::VectorIn;
            static constexpr const char *type_name = "LambdaN";
        };

        template <int D> struct ChannelTraits<GradMu<D>>
        {
            static constexpr int tag_index = static_cast<int>(ChannelTagId::GradMu);
            static constexpr int width = D;
            static constexpr ChannelKind kind = ChannelKind::VectorIn;
            static constexpr const char *type_name = "GradMu";
        };

        template <> struct ChannelTraits<AdvectionVelocity>
        {
            static constexpr int tag_index = static_cast<int>(ChannelTagId::AdvectionVelocity);
            static constexpr int width = 1;
            static constexpr ChannelKind kind = ChannelKind::Macro;
            static constexpr const char *type_name = "AdvectionVelocity";
        };

        template <int D> struct ChannelTraits<MPhiC<D>>
        {
            static constexpr int tag_index = static_cast<int>(ChannelTagId::MPhiC);
            static constexpr int width = D;
            static constexpr ChannelKind kind = ChannelKind::VectorIn;
            static constexpr const char *type_name = "MPhiC";
        };

        template <int D> struct ChannelTraits<GradRho<D>>
        {
            static constexpr int tag_index = static_cast<int>(ChannelTagId::GradRho);
            static constexpr int width = D;
            static constexpr ChannelKind kind = ChannelKind::VectorIn;
            static constexpr const char *type_name = "GradRho";
        };

        // Cold-path handle returned by ChannelRegistry.  The slot is a flat integer
        // index into ChannelStorage's pointer arrays; the name is a diagnostic label
        // that must outlive the handle.
        struct ChannelHandle
        {
            int slot = -1;
            int width = 0;
            ChannelKind kind = ChannelKind::ScalarIn;
            int tag_index = -1;
            const char *name = "";
        };

        // Compile-time-indexed handle table stored in ChannelStorage.  Each known tag
        // resolves to its base slot with one array read, keeping the hot path free of
        // string or associative lookups.
        struct ChannelHandles
        {
            int tag_slots[kChannelTagCount];
        };

        inline constexpr ChannelHandles make_empty_channel_handles()
        {
            ChannelHandles handles{};
            for (int i = 0; i < kChannelTagCount; ++i)
                handles.tag_slots[i] = -1;
            return handles;
        }

        // Runtime slot table entry exposed for diagnostics and cold-path inspection.
        struct ChannelSlotEntry
        {
            int slot = -1;
            int field = 0;
            int width = 0;
            ChannelKind kind = ChannelKind::ScalarIn;
            int tag_index = -1;
            std::string type_name;
            std::string name;
        };

    } // namespace channel

    // ============================================================================
    //  ChannelRegistry — cold-path slot allocator and conflict validator
    // ============================================================================
    //
    //  Allocates a contiguous slot run per channel and rejects duplicate
    //  registrations of the same (tag, field) or duplicate instance names with
    //  ConfigValidationFailed naming both conflicting channels.  Slots are unique
    //  across every distribution sharing one registry (one registry per block), so
    //  channels from different couplings cannot overwrite each other.
    class ChannelRegistry
    {
      public:
        ChannelRegistry();

        template <typename Channel> channel::ChannelHandle register_channel(const char *name)
        {
            using Traits = channel::ChannelTraits<Channel>;
            return this->register_typed(Traits::type_name, name, Traits::kind, Traits::width,
                                        Traits::tag_index);
        }

        /// Register a channel instance without a compile-time tag.  Used for
        /// channels whose owning coupling is only known at runtime.
        channel::ChannelHandle register_instance(const char *name, channel::ChannelKind kind,
                                                 int width);

        /// Compile-time-indexed handle table for ChannelStorage typed accessors.
        channel::ChannelHandles handle_table() const
        {
            return handles_;
        }

        /// Named runtime slot table for cold-path validation and diagnostics.
        const std::vector<channel::ChannelSlotEntry> &runtime_table() const
        {
            return entries_;
        }

      private:
        channel::ChannelHandle register_typed(const char *type_name, const char *name,
                                              channel::ChannelKind kind, int width, int tag_index);

        channel::ChannelHandles handles_;
        std::vector<channel::ChannelSlotEntry> entries_;
        std::vector<int> tag_field_owner_;
        int next_input_slot_ = 0;
        int next_output_slot_ = 0;
        int next_macro_slot_ = 0;
    };

    // ============================================================================
    //  ChannelStorage — per-distribution typed data bus (hot path)
    // ============================================================================
    //
    //  Flat pointer arrays indexed by integer slot.  ChannelHandles maps a
    //  compile-time tag to its allocated base slot; binding records slot owner
    //  names on the cold path so a duplicate bind fails loudly instead of
    //  overwriting an earlier producer.
    struct ChannelStorage
    {
        static constexpr int MAX_SCALARS = channel::kMaxChannelScalars;
        static constexpr int MAX_MACROS = channel::kMaxChannelMacros;

        // ═════════════════════════════════════════════════════════════════
        //  Binding API (CPU-side setup, cold path only)
        // ═════════════════════════════════════════════════════════════════

        /// Bind a scalar input channel at the handle's slot.
        void bind_in(const channel::ChannelHandle &handle, const core::real_t *data);

        /// Bind a scalar output channel at the handle's slot.
        void bind_out(const channel::ChannelHandle &handle, core::real_t *data);

        /// Bind a vector input channel occupying width consecutive slots.
        void bind_vector_in(const channel::ChannelHandle &handle,
                            const core::real_t *const components[]);

        /// Bind a cross-distribution MacroView reference.
        void bind_macro(const channel::ChannelHandle &handle,
                        const opencal::representation::pdf::MacroView *view);

        /// Install a registry's compile-time handle table directly.
        void apply_handle_table(const channel::ChannelHandles &handles)
        {
            this->handles_ = handles;
        }

        // ═════════════════════════════════════════════════════════════════
        //  Hot-path accessors (inline, integer index only)
        // ═════════════════════════════════════════════════════════════════

        /// Read a scalar value at node idx. Returns 0 if channel not bound.
        template <typename Channel> OPENCAL_HOST_DEVICE core::real_t in_val(core::Index idx) const
        {
            const int base = this->tag_slot<Channel>();
            if (base < 0)
                return core::real_t(0);
            const core::real_t *ptr = this->scalars_in_[base];
            return ptr ? ptr[idx] : core::real_t(0);
        }

        /// Write a scalar value at node idx.
        template <typename Channel>
        OPENCAL_HOST_DEVICE void set_out(core::Index idx, core::real_t val) const
        {
            const int base = this->tag_slot<Channel>();
            if (base < 0)
                return;
            core::real_t *ptr = this->scalars_out_[base];
            if (ptr)
                ptr[idx] = val;
        }

        /// Get raw pointer for a scalar input channel.
        template <typename Channel> OPENCAL_HOST_DEVICE const core::real_t *in_ptr() const
        {
            const int base = this->tag_slot<Channel>();
            return base >= 0 ? this->scalars_in_[base] : nullptr;
        }

        /// Get raw pointer for the d-th component of a vector input channel.
        template <typename Channel> OPENCAL_HOST_DEVICE const core::real_t *in_ptr(int d) const
        {
            const int base = this->tag_slot<Channel>();
            return base >= 0 ? this->scalars_in_[base + d] : nullptr;
        }

        /// Get raw pointer for a scalar output channel.
        template <typename Channel> OPENCAL_HOST_DEVICE core::real_t *out_ptr() const
        {
            const int base = this->tag_slot<Channel>();
            return base >= 0 ? this->scalars_out_[base] : nullptr;
        }

        // ── Macro reference accessors (handle-based) ──

        OPENCAL_HOST_DEVICE const core::real_t *macro_rho_ptr(int h) const
        {
            return macros_rho_[h];
        }
        OPENCAL_HOST_DEVICE const core::real_t *macro_ux_ptr(int h) const
        {
            return macros_ux_[h];
        }
        OPENCAL_HOST_DEVICE const core::real_t *macro_uy_ptr(int h) const
        {
            return macros_uy_[h];
        }
        OPENCAL_HOST_DEVICE const core::real_t *macro_uz_ptr(int h) const
        {
            return macros_uz_[h];
        }

        // ═════════════════════════════════════════════════════════════════
        //  Storage
        // ═════════════════════════════════════════════════════════════════
        const core::real_t *scalars_in_[MAX_SCALARS] = {};
        core::real_t *scalars_out_[MAX_SCALARS] = {};
        const core::real_t *macros_rho_[MAX_MACROS] = {};
        const core::real_t *macros_ux_[MAX_MACROS] = {};
        const core::real_t *macros_uy_[MAX_MACROS] = {};
        const core::real_t *macros_uz_[MAX_MACROS] = {};

      private:
        template <typename Channel> OPENCAL_HOST_DEVICE int tag_slot() const
        {
            return this->handles_.tag_slots[channel::ChannelTraits<Channel>::tag_index];
        }

        channel::ChannelHandles handles_ = channel::make_empty_channel_handles();
        // Slot owner labels are cold-path diagnostics used to reject duplicate
        // binds with both conflicting names.
        const char *input_names_[MAX_SCALARS] = {};
        const char *output_names_[MAX_SCALARS] = {};
        const char *macro_names_[MAX_MACROS] = {};
    };

} // namespace opencal::dynamics
