// ============================================================================
//  channel.cpp — ChannelRegistry slot allocation and ChannelStorage binding
// ============================================================================

#include <OpenCAL/dynamics/channel.hpp>

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <string>

namespace opencal::dynamics
{

    namespace
    {

        const char *kind_name(channel::ChannelKind kind)
        {
            switch (kind)
            {
            case channel::ChannelKind::ScalarIn:
                return "scalar input";
            case channel::ChannelKind::VectorIn:
                return "vector input";
            case channel::ChannelKind::ScalarOut:
                return "scalar output";
            case channel::ChannelKind::Macro:
                return "macro reference";
            }
            return "unknown";
        }

        bool is_input_kind(channel::ChannelKind kind)
        {
            return kind == channel::ChannelKind::ScalarIn || kind == channel::ChannelKind::VectorIn;
        }

        std::string channel_label(const char *type_name, const char *name)
        {
            return std::string(type_name) + " ('" + name + "')";
        }

        void validate_slot_range(int slot, int width, int limit, const char *name,
                                 const char *context)
        {
            if (slot < 0 || width <= 0 || slot + width > limit)
            {
                throw ConfigValidationFailed(
                    context, std::string("channel '") + name + "' requests slots [" +
                                 std::to_string(slot) + ", " + std::to_string(slot + width) +
                                 ") but the storage limit is " + std::to_string(limit));
            }
        }

        void ensure_slot_free(const core::real_t *pointer, const char *existing_name,
                              const char *new_name, int slot, const char *context)
        {
            if (pointer == nullptr && existing_name == nullptr)
                return;
            throw ConfigValidationFailed(
                context, std::string("slot ") + std::to_string(slot) + " is already bound to '" +
                             (existing_name != nullptr ? existing_name : "<unnamed>") +
                             "'; conflicting binding '" + new_name + "'");
        }

    } // namespace

    ChannelRegistry::ChannelRegistry()
        : handles_(channel::make_empty_channel_handles()),
          tag_field_owner_(channel::kChannelTagCount * channel::kMaxChannelScalars, -1)
    {
    }

    channel::ChannelHandle ChannelRegistry::register_instance(const char *name,
                                                              channel::ChannelKind kind, int width)
    {
        return this->register_typed(name, name, kind, width, -1);
    }

    channel::ChannelHandle ChannelRegistry::register_typed(const char *type_name, const char *name,
                                                           channel::ChannelKind kind, int width,
                                                           int tag_index)
    {
        if (name == nullptr || name[0] == '\0')
        {
            throw ConfigValidationFailed("ChannelRegistry", std::string("channel ") + type_name +
                                                                " must carry a non-empty name");
        }
        if (width <= 0)
        {
            throw ConfigValidationFailed("ChannelRegistry",
                                         std::string("channel ") + channel_label(type_name, name) +
                                             " has invalid width " + std::to_string(width));
        }
        if (tag_index < -1 || tag_index >= channel::kChannelTagCount)
        {
            throw ConfigValidationFailed(
                "ChannelRegistry", std::string("channel ") + channel_label(type_name, name) +
                                       " has out-of-range tag index " + std::to_string(tag_index));
        }

        for (const auto &entry : entries_)
        {
            if (entry.name == name)
            {
                throw ConfigValidationFailed(
                    "ChannelRegistry",
                    "duplicate channel name: " +
                        channel_label(entry.type_name.c_str(), entry.name.c_str()) +
                        " conflicts with " + channel_label(type_name, name));
            }
        }

        if (tag_index >= 0)
        {
            for (int field = 0; field < width; ++field)
            {
                const int owner = tag_field_owner_[tag_index * channel::kMaxChannelScalars + field];
                if (owner >= 0)
                {
                    const auto &existing = entries_[static_cast<std::size_t>(owner)];
                    throw ConfigValidationFailed(
                        "ChannelRegistry",
                        "duplicate channel slot for " +
                            channel_label(existing.type_name.c_str(), existing.name.c_str()) +
                            " field " + std::to_string(field) + " conflicts with " +
                            channel_label(type_name, name));
                }
            }
        }

        int base_slot = -1;
        if (kind == channel::ChannelKind::ScalarOut)
        {
            if (next_output_slot_ + width > channel::kMaxChannelScalars)
            {
                throw ConfigValidationFailed(
                    "ChannelRegistry",
                    "output channel " + channel_label(type_name, name) + " needs " +
                        std::to_string(width) + " slots but only " +
                        std::to_string(channel::kMaxChannelScalars - next_output_slot_) + " of " +
                        std::to_string(channel::kMaxChannelScalars) + " remain");
            }
            base_slot = next_output_slot_;
            next_output_slot_ += width;
        }
        else if (kind == channel::ChannelKind::Macro)
        {
            if (width != 1)
            {
                throw ConfigValidationFailed(
                    "ChannelRegistry", "macro channel " + channel_label(type_name, name) +
                                           " must have width 1, got " + std::to_string(width));
            }
            if (next_macro_slot_ + width > channel::kMaxChannelMacros)
            {
                throw ConfigValidationFailed(
                    "ChannelRegistry",
                    "macro channel " + channel_label(type_name, name) + " exceeds the limit of " +
                        std::to_string(channel::kMaxChannelMacros) + " macro slots");
            }
            base_slot = next_macro_slot_;
            next_macro_slot_ += width;
        }
        else if (is_input_kind(kind))
        {
            if (next_input_slot_ + width > channel::kMaxChannelScalars)
            {
                throw ConfigValidationFailed(
                    "ChannelRegistry",
                    "input channel " + channel_label(type_name, name) + " needs " +
                        std::to_string(width) + " slots but only " +
                        std::to_string(channel::kMaxChannelScalars - next_input_slot_) + " of " +
                        std::to_string(channel::kMaxChannelScalars) + " remain");
            }
            base_slot = next_input_slot_;
            next_input_slot_ += width;
        }
        else
        {
            throw ConfigValidationFailed("ChannelRegistry",
                                         std::string("channel ") + channel_label(type_name, name) +
                                             " has unsupported kind " + kind_name(kind));
        }

        validate_slot_range(base_slot, width,
                            kind == channel::ChannelKind::Macro ? channel::kMaxChannelMacros
                                                                : channel::kMaxChannelScalars,
                            name, "ChannelRegistry");

        const int entry_index = static_cast<int>(entries_.size());
        for (int field = 0; field < width; ++field)
        {
            channel::ChannelSlotEntry entry;
            entry.slot = base_slot + field;
            entry.field = field;
            entry.width = width;
            entry.kind = kind;
            entry.tag_index = tag_index;
            entry.type_name = type_name;
            entry.name = name;
            entries_.push_back(std::move(entry));
            if (tag_index >= 0)
                tag_field_owner_[tag_index * channel::kMaxChannelScalars + field] =
                    entry_index + field;
        }
        if (tag_index >= 0)
            handles_.tag_slots[tag_index] = base_slot;

        channel::ChannelHandle handle;
        handle.slot = base_slot;
        handle.width = width;
        handle.kind = kind;
        handle.tag_index = tag_index;
        handle.name = name;
        return handle;
    }

    void ChannelStorage::bind_in(const channel::ChannelHandle &handle, const core::real_t *data)
    {
        if (handle.kind != channel::ChannelKind::ScalarIn)
        {
            throw ConfigValidationFailed(
                "ChannelStorage", std::string("bind_in expects a scalar input handle but got ") +
                                      kind_name(handle.kind) + " for '" + handle.name + "'");
        }
        validate_slot_range(handle.slot, 1, MAX_SCALARS, handle.name, "ChannelStorage");
        ensure_slot_free(scalars_in_[handle.slot], input_names_[handle.slot], handle.name,
                         handle.slot, "ChannelStorage");
        scalars_in_[handle.slot] = data;
        input_names_[handle.slot] = handle.name;
        if (handle.tag_index >= 0)
            handles_.tag_slots[handle.tag_index] = handle.slot;
    }

    void ChannelStorage::bind_out(const channel::ChannelHandle &handle, core::real_t *data)
    {
        if (handle.kind != channel::ChannelKind::ScalarOut)
        {
            throw ConfigValidationFailed(
                "ChannelStorage", std::string("bind_out expects a scalar output handle but got ") +
                                      kind_name(handle.kind) + " for '" + handle.name + "'");
        }
        validate_slot_range(handle.slot, 1, MAX_SCALARS, handle.name, "ChannelStorage");
        ensure_slot_free(scalars_out_[handle.slot], output_names_[handle.slot], handle.name,
                         handle.slot, "ChannelStorage");
        scalars_out_[handle.slot] = data;
        output_names_[handle.slot] = handle.name;
        if (handle.tag_index >= 0)
            handles_.tag_slots[handle.tag_index] = handle.slot;
    }

    void ChannelStorage::bind_vector_in(const channel::ChannelHandle &handle,
                                        const core::real_t *const components[])
    {
        if (handle.kind != channel::ChannelKind::VectorIn)
        {
            throw ConfigValidationFailed(
                "ChannelStorage",
                std::string("bind_vector_in expects a vector input handle but got ") +
                    kind_name(handle.kind) + " for '" + handle.name + "'");
        }
        validate_slot_range(handle.slot, handle.width, MAX_SCALARS, handle.name, "ChannelStorage");
        for (int field = 0; field < handle.width; ++field)
        {
            const int slot = handle.slot + field;
            ensure_slot_free(scalars_in_[slot], input_names_[slot], handle.name, slot,
                             "ChannelStorage");
        }
        for (int field = 0; field < handle.width; ++field)
        {
            const int slot = handle.slot + field;
            scalars_in_[slot] = components[field];
            input_names_[slot] = handle.name;
        }
        if (handle.tag_index >= 0)
            handles_.tag_slots[handle.tag_index] = handle.slot;
    }

    void ChannelStorage::bind_macro(const channel::ChannelHandle &handle,
                                    const opencal::representation::pdf::MacroView *view)
    {
        if (handle.kind != channel::ChannelKind::Macro)
        {
            throw ConfigValidationFailed("ChannelStorage",
                                         std::string("bind_macro expects a macro handle but got ") +
                                             kind_name(handle.kind) + " for '" + handle.name + "'");
        }
        validate_slot_range(handle.slot, 1, MAX_MACROS, handle.name, "ChannelStorage");
        if (view == nullptr)
        {
            throw ConfigValidationFailed("ChannelStorage",
                                         std::string("bind_macro received a null MacroView for '") +
                                             handle.name + "'");
        }
        ensure_slot_free(macros_rho_[handle.slot], macro_names_[handle.slot], handle.name,
                         handle.slot, "ChannelStorage");
        macros_rho_[handle.slot] = view->rho_data();
        macros_ux_[handle.slot] = view->ux_data();
        macros_uy_[handle.slot] = view->uy_data();
        macros_uz_[handle.slot] = view->uz_data();
        macro_names_[handle.slot] = handle.name;
        if (handle.tag_index >= 0)
            handles_.tag_slots[handle.tag_index] = handle.slot;
    }

} // namespace opencal::dynamics
