#pragma once
// DEPRECATED: Boundary processor lifecycle is now managed directly by
// pipeline::Scheduler via add_boundary_sweep(). All boundary creation
// goes through ComponentFactory<IBoundaryProcessor, ...>::create().
// TODO: remove in next major cleanup.

#include <OpenCAL/core/interfaces/IBoundaryProcessor.hpp>
#include <memory>
#include <string>
#include <vector>
#include <map>

namespace opencal::boundaries {

/**
 * @brief Manages lifecycle and execution order of all boundary processors.
 *
 * Registers boundary conditions by category, resolves execution order
 * (inlet before outlet, moving wall after static wall), and invokes
 * them in the correct sequence during Phase B1.
 */
class BoundaryRegistry {
public:
    /// Register a boundary processor.
    void add(const std::string& name, std::shared_ptr<core::IBoundaryProcessor> bc) {
        entries_.push_back({name, std::move(bc)});
    }

    /// Apply all registered boundaries in registration order.
    void apply_all(int parity) {
        for (auto& e : entries_)
            e.processor->apply(parity);
    }

    /// Number of registered boundaries.
    size_t size() const { return entries_.size(); }

private:
    struct Entry {
        std::string name;
        std::shared_ptr<core::IBoundaryProcessor> processor;
    };
    std::vector<Entry> entries_;
};

} // namespace opencal::boundaries
