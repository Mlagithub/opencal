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

} // namespace opencal::core
