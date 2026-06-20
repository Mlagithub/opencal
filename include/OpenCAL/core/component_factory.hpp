#pragma once

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/core/assert_policy.hpp>

namespace opencal::core {

template <typename AbstractType, typename... Args>
class ComponentFactory {
public:
    using Creator = std::function<std::unique_ptr<AbstractType>(Args...)>;

    static ComponentFactory& instance() {
        static ComponentFactory factory;
        return factory;
    }

    bool regist(const std::string& name, Creator creator) {
        return registry_.emplace(name, std::move(creator)).second;
    }

    std::unique_ptr<AbstractType> create(const std::string& name, Args... args) const {
        auto it = registry_.find(name);
        if (it == registry_.end()) {
            OPENCAL_ERROR("ComponentFactory: Component '", name, "' not found.");
            ASSERT_ENSURE(false, ConfigValidationFailed, "ComponentFactory", "Unknown component requested: " + name);
            return nullptr;
        }
        return it->second(std::forward<Args>(args)...);
    }

    std::vector<std::string> names() const {
        std::vector<std::string> ns;
        for (auto& [k, _] : registry_) ns.push_back(k);
        return ns;
    }

private:
    std::map<std::string, Creator> registry_;
};

// ============================================================================
//  ComponentRegistrar — static variable, constructor → auto-register
// ============================================================================
//  Usage (in header, at namespace scope):
//    static const ComponentRegistrar<IDynamics, ComposedDynamics<D2Q9, BgkCollision<D2Q9>>,
//        PdfView<D2Q9>&, MacroView&, real_t> _bgk_d2q9{ "BGK" };
//
//  Same pattern as ConfigRegistrar: one declaration, construct → registered.

template <typename AbstractType, typename ImplType, typename... Args>
struct ComponentRegistrar {
    ComponentRegistrar(const std::string& name) {
        ComponentFactory<AbstractType, Args...>::instance()
            .regist(name, [](Args... args) -> std::unique_ptr<AbstractType> {
                return std::make_unique<ImplType>(std::forward<Args>(args)...);
            });
    }
};

} // namespace opencal::core

// ============================================================================
//  Registration macros — one OPENCAL_REGISTER for all ComponentFactory types
// ============================================================================
//
//  OPENCAL_REGISTER(Base, Impl, Lat, ArgsTuple, RegName, suffix)
//    Base      = core::IDynamics | core::IBoundaryProcessor | core::IObserver
//    Impl      = ComposedDynamics  (bare template name, no <Lattice>)
//    Lat       = core::lattice::D2Q9
//    ArgsTuple = (PdfView<core::lattice::D2Q9>&, MacroView&, real_t)  ← parenthesized,
//                concrete types only — ArgsTuple is NOT a template, the Lat
//                formal parameter is NOT substituted inside it.
//    RegName   = "BGK"
//    suffix    = bgk_d2q9
//
//  Write one OPENCAL_REGISTER line per lattice variant.

#define OPENCAL_UNWRAP_IMPL(...) __VA_ARGS__
#define OPENCAL_UNWRAP(x)        OPENCAL_UNWRAP_IMPL x

#define OPENCAL_REGISTER(Base, Impl, Lat, ArgsTuple, RegName, suffix)          \
    static const opencal::core::ComponentRegistrar<Base, Impl<Lat>,             \
        OPENCAL_UNWRAP(ArgsTuple)> _reg_##suffix{ RegName }

// ============================================================================
//  OPENCAL_REGISTER_PLAIN — for non-template types (no Lattice parameter)
// ============================================================================
//  Usage:
//    OPENCAL_REGISTER_PLAIN(core::IObserver, opencal::observers::PointProbe,
//                           const core::ObserverConfig&, "PointProbe", point_probe)
//
//  Expands to:
//    static const core::ComponentRegistrar<core::IObserver,
//        opencal::observers::PointProbe, const core::ObserverConfig&>
//        _reg_point_probe{ "PointProbe" };

#define OPENCAL_REGISTER_PLAIN(Base, Impl, ArgsTuple, RegName, suffix)          \
    static const opencal::core::ComponentRegistrar<Base, Impl,                  \
        OPENCAL_UNWRAP(ArgsTuple)> _reg_##suffix{ RegName }

// ============================================================================
//  OPENCAL_REGISTER_OBSERVER — for types with a default constructor
// ============================================================================
//  Usage:
//    OPENCAL_REGISTER_OBSERVER(core::IObserver, opencal::observers::PointProbe,
//                                  "PointProbe", point_probe)
//
//  ComponentFactory<IObserver>::instance().create("PointProbe") invokes the
//  default constructor (no Args).  The observer is then configured via
//  IObserver::configure() (two-phase initialization).

#define OPENCAL_REGISTER_OBSERVER(Base, Impl, RegName, suffix)                 \
    static const opencal::core::ComponentRegistrar<Base, Impl>                  \
        _reg_##suffix{ RegName }
