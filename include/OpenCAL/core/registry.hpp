#pragma once
// ============================================================================
//  registry.hpp — generic key -> builder registry
// ============================================================================
//
//  One container for every cold-path registry in the engine.  It only stores
//  and looks up builders; discovery, validation and error policy stay in the
//  callers.
//
//  Two instance forms:
//    Registry<...>::instance()        — the default instance
//    Registry<...>::instance<Tag>()   — one independent instance per Tag
//
//  The Tag form is what lets several registries share one Registry type
//  without sharing entries.

#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace opencal::core
{

    /// A composite key made of several parts.  `std::tuple` already provides the
    /// lexicographic ordering `Registry` needs, so registries never have to define
    /// their own key struct + `operator<`:
    ///
    ///   using ModelKey = core::Key<std::string, LatticeTag>;
    ///   using ModelRegistry =
    ///       core::Registry<ModelKey, std::unique_ptr<IPhysicsModel>, cfg::View>;
    template <class... Parts> using Key = std::tuple<Parts...>;

    template <class Key, class Value, class... Args> class Registry
    {
      public:
        using key_type = Key;
        using value_type = Value;
        using builder_t = std::function<Value(Args...)>;

        /// Default instance (the default registry instance).
        static Registry &instance()
        {
            static Registry registry;
            return registry;
        }

        /// Independent instance per Tag.  Tags must have external linkage, so
        /// define them at namespace scope in a header, never in an anonymous
        /// namespace.
        template <class Tag> static Registry &instance()
        {
            static Registry registry;
            return registry;
        }

        bool regist(Key key, builder_t builder)
        {
            return builders_.emplace(std::move(key), std::move(builder)).second;
        }

        bool contains(const Key &key) const
        {
            return builders_.find(key) != builders_.end();
        }

        /// Registers a ready-made value instead of a builder.  Useful for
        /// handlers that are invoked with their own runtime arguments.
        bool regist_value(Key key, Value value)
        {
            static_assert(std::is_copy_constructible_v<Value>,
                          "regist_value requires a copyable Value");
            return builders_
                .emplace(std::move(key), [v = std::move(value)](Args...) mutable { return v; })
                .second;
        }

        /// Registers or replaces a ready-made value.  Used by extension points that
        /// allow runtime replacement of a policy while keeping the same key.
        bool replace_value(Key key, Value value)
        {
            static_assert(std::is_copy_constructible_v<Value>,
                          "replace_value requires a copyable Value");
            builders_.insert_or_assign(std::move(key),
                                       [v = std::move(value)](Args...) mutable { return v; });
            return true;
        }

        /// Returns Value{} when the key is unknown, so callers can decide whether
        /// that is an error or a fallback.
        Value try_create(const Key &key, Args... args) const
        {
            auto it = builders_.find(key);
            if (it == builders_.end())
                return Value{};
            return it->second(std::forward<Args>(args)...);
        }

        /// Throws when the key is unknown.  Callers that need log/assert policy
        /// keep their own create() wrapper around try_create().
        Value create(const Key &key, Args... args) const
        {
            auto it = builders_.find(key);
            if (it == builders_.end())
                throw std::invalid_argument("Registry: unknown key");
            return it->second(std::forward<Args>(args)...);
        }

        std::vector<Key> keys() const
        {
            std::vector<Key> out;
            out.reserve(builders_.size());
            for (const auto &entry : builders_)
                out.push_back(entry.first);
            return out;
        }

        std::size_t size() const
        {
            return builders_.size();
        }

        /// Removes a runtime-registered entry; used by scoped test overrides.
        bool erase(const Key &key)
        {
            return builders_.erase(key) != 0;
        }

      private:
        std::map<Key, builder_t> builders_;
    };

    /// Registers ImplT into a Registry instance at static-init time.
    ///
    ///   static const core::Registrar<MyRegistry, Impl> _reg{
    ///       MyRegistry::instance<Tag>(), "Name"};
    ///
    template <class RegistryT, class ImplT> struct Registrar
    {
        Registrar(RegistryT &registry, typename RegistryT::key_type key)
        {
            registry.regist(
                std::move(key), [](auto &&...args) -> typename RegistryT::value_type
                { return std::make_unique<ImplT>(std::forward<decltype(args)>(args)...); });
        }
    };

    /// Registers a builder function into a Registry instance.
    template <class RegistryT, class BuilderT> struct FunctionRegistrar
    {
        FunctionRegistrar(RegistryT &registry, typename RegistryT::key_type key, BuilderT builder)
        {
            registry.regist(std::move(key), std::move(builder));
        }
    };

} // namespace opencal::core

// ============================================================================
//  Registration macros — static-init registration into a core::Registry
// ============================================================================

/// Registers a free function as a builder.
///
///   OPENCAL_REGISTER_BUILDER(registry(), Key{...}, build_impl, suffix);
#define OPENCAL_REGISTER_BUILDER(RegExpr, KeyExpr, BuilderFn, suffix)                              \
    static const opencal::core::FunctionRegistrar<std::remove_reference_t<decltype(RegExpr)>,      \
                                                  decltype(&BuilderFn)>                            \
        _reg_##suffix                                                                              \
    {                                                                                              \
        (RegExpr), (KeyExpr), &BuilderFn                                                           \
    }

/// Registers a ready-made value (for handler-style registries).
///
///   OPENCAL_REGISTER_VALUE(registry(), "Name", handler, suffix);
#define OPENCAL_REGISTER_VALUE(RegExpr, KeyExpr, ValueExpr, suffix)                                \
    static const bool _reg_value_##suffix = (RegExpr).regist_value((KeyExpr), (ValueExpr))

// ============================================================================
//  Component registration macros
// ============================================================================
//
//  A component is one builder in a
//      core::Registry<std::string, std::unique_ptr<Base>, Args...>
//  instance.  These macros only remove the boilerplate of spelling that type
//  in every translation unit; there is no factory class.

#define OPENCAL_UNWRAP_IMPL(...) __VA_ARGS__
#define OPENCAL_UNWRAP(x) OPENCAL_UNWRAP_IMPL x

/// The concrete registry type for one component interface and constructor
/// argument list.
#define OPENCAL_COMPONENT_REGISTRY(Base, ArgsTuple)                                                \
    opencal::core::Registry<std::string, std::unique_ptr<Base>, OPENCAL_UNWRAP(ArgsTuple)>

// OPENCAL_REGISTER(Base, Impl, Lat, ArgsTuple, RegName, suffix)
//
// Registers Impl<Lat> under RegName, constructing it with ArgsTuple.
// Write one line per lattice variant.
#define OPENCAL_REGISTER(Base, Impl, Lat, ArgsTuple, RegName, suffix)                              \
    static const opencal::core::Registrar<OPENCAL_COMPONENT_REGISTRY(Base, ArgsTuple), Impl<Lat>>  \
        _reg_##suffix                                                                              \
    {                                                                                              \
        OPENCAL_COMPONENT_REGISTRY(Base, ArgsTuple)::instance(), RegName                           \
    }

#define OPENCAL_REGISTER_PLAIN(Base, Impl, ArgsTuple, RegName, suffix)                             \
    static const opencal::core::Registrar<OPENCAL_COMPONENT_REGISTRY(Base, ArgsTuple), Impl>       \
        _reg_##suffix                                                                              \
    {                                                                                              \
        OPENCAL_COMPONENT_REGISTRY(Base, ArgsTuple)::instance(), RegName                           \
    }

// Keyed components select on an enum instead of a name string.  A miss then
// means the capability is missing rather than the name being misspelled, which
// is what lets a configuration be checked against a representation or backend
// before it runs.
//
// OPENCAL_REGISTER_KIND(KeyType, Base, Impl, Lat, ArgsTuple, Kind, suffix)
#define OPENCAL_REGISTER_KIND(KeyType, Base, Impl, Lat, ArgsTuple, Kind, suffix)                   \
    static const opencal::core::Registrar<                                                         \
        opencal::core::Registry<KeyType, std::unique_ptr<Base>, OPENCAL_UNWRAP(ArgsTuple)>,        \
        Impl<Lat>>                                                                                 \
        _reg_##suffix                                                                              \
    {                                                                                              \
        opencal::core::Registry<KeyType, std::unique_ptr<Base>,                                    \
                                OPENCAL_UNWRAP(ArgsTuple)>::instance(),                            \
            Kind                                                                                   \
    }

// For types with a default constructor; the observer is configured later.
#define OPENCAL_REGISTER_OBSERVER(Base, Impl, RegName, suffix)                                     \
    static const opencal::core::Registrar<                                                         \
        opencal::core::Registry<std::string, std::unique_ptr<Base>>, Impl>                         \
        _reg_##suffix                                                                              \
    {                                                                                              \
        opencal::core::Registry<std::string, std::unique_ptr<Base>>::instance(), RegName           \
    }
