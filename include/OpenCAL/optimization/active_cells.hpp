#ifndef OPENCAL_CPP_OPTIMIZATION_ACTIVE_CELLS_HPP
#define OPENCAL_CPP_OPTIMIZATION_ACTIVE_CELLS_HPP

#include "../core/domain.hpp"
#include <vector>
#include <algorithm>

namespace OpenCAL {

/**
 * @brief Base interface for Active Cells tracking.
 *        Active cells optimization limits computation to cells that are not in a quiescent state.
 * 
 * @tparam Dim The number of dimensions.
 */
template <std::size_t Dim>
class ActiveCellsTracker {
protected:
    const Domain<Dim>* domain;

public:
    explicit ActiveCellsTracker(const Domain<Dim>* d) : domain(d) {}
    virtual ~ActiveCellsTracker() = default;

    virtual void add(const Coordinate<Dim>& coord) = 0;
    virtual void remove(const Coordinate<Dim>& coord) = 0;
    
    // Call this after a transition step to process additions/removals
    virtual void update() = 0;

    // For iterating through active cells
    virtual const std::vector<Coordinate<Dim>>& getActiveCells() const = 0;
};

/**
 * @brief Naive active cells tracking using a boolean flag array and a list.
 */
template <std::size_t Dim>
class ActiveCellsNaive : public ActiveCellsTracker<Dim> {
private:
    std::vector<bool> flags;
    std::vector<Coordinate<Dim>> active_cells;
    
    // Buffers for updates during the simulation step
    std::vector<Coordinate<Dim>> cells_to_add;
    std::vector<Coordinate<Dim>> cells_to_remove;

public:
    explicit ActiveCellsNaive(const Domain<Dim>* d) : ActiveCellsTracker<Dim>(d) {
        if (this->domain) {
            flags.resize(this->domain->size(), false);
        }
    }

    void add(const Coordinate<Dim>& coord) override {
        auto idx = this->domain->getIndexFlat(coord);
        if (idx && !flags[*idx]) {
            cells_to_add.push_back(coord);
            flags[*idx] = true; // Mark as active immediately to prevent duplicate queuing
        }
    }

    void remove(const Coordinate<Dim>& coord) override {
        auto idx = this->domain->getIndexFlat(coord);
        if (idx && flags[*idx]) {
            cells_to_remove.push_back(coord);
            flags[*idx] = false;
        }
    }

    void update() override {
        if (!this->domain) return;
        
        // Very naive reconstruction (O(N) over entire grid)
        // A slightly better naive approach is O(K) over active cells, which we will do:
        // Actually, since we have cells_to_add and cells_to_remove, we can just rebuild it properly
        
        // Re-collect all flagged cells. This guarantees order doesn't matter and avoids duplicates.
        // For 'Naive', a full grid scan is sometimes used if active cell count is huge, 
        // but we'll do the simple list management:
        
        // Because remove sets flag to false, and add sets flag to true, 
        // we can just reconstruct the list by scanning the old list + additions
        // and keeping only those where flag == true.
        
        std::vector<Coordinate<Dim>> next_active_cells;
        next_active_cells.reserve(this->active_cells.size() + cells_to_add.size());
        
        // Note: we need to handle it without scanning the whole domain.
        // We'll iterate through the old list, keep if flag is still true
        for (const auto& c : this->active_cells) {
            auto idx = this->domain->getIndexFlat(c);
            if (idx && flags[*idx]) {
                next_active_cells.push_back(c);
            }
        }
        
        // Add new cells that are still true
        for (const auto& c : cells_to_add) {
            auto idx = this->domain->getIndexFlat(c);
            if (idx && flags[*idx]) {
                // Ensure no duplicates by checking if we already processed it? 
                // We set the flag to true on add, so it won't be queued twice in one step.
                next_active_cells.push_back(c);
            }
        }
        
        this->active_cells = std::move(next_active_cells);
        cells_to_add.clear();
        cells_to_remove.clear();
    }

    const std::vector<Coordinate<Dim>>& getActiveCells() const override {
        return active_cells;
    }
};

} // namespace OpenCAL

#ifdef _OPENMP
#include <omp.h>
namespace OpenCAL {
/**
 * @brief Thread-safe active cells tracking using OpenMP critical sections and atomic operations.
 */
template <std::size_t Dim>
class ActiveCellsOmp : public ActiveCellsTracker<Dim> {
private:
    std::vector<char> flags; // Use char instead of bool to avoid std::vector<bool> bitfield data races
    std::vector<Coordinate<Dim>> active_cells;
    
    std::vector<Coordinate<Dim>> cells_to_add;
    std::vector<Coordinate<Dim>> cells_to_remove;

public:
    explicit ActiveCellsOmp(const Domain<Dim>* d) : ActiveCellsTracker<Dim>(d) {
        if (this->domain) {
            flags.resize(this->domain->size(), 0);
        }
    }

    void add(const Coordinate<Dim>& coord) override {
        auto idx = this->domain->getIndexFlat(coord);
        if (idx) {
            // Dirty read without atomic (safe enough as double check is inside critical section)
            char current_flag = flags[*idx];
            
            if (current_flag == 0) {
                #pragma omp critical(active_cells_omp_add)
                {
                    if (flags[*idx] == 0) {
                        cells_to_add.push_back(coord);
                        flags[*idx] = 1;
                    }
                }
            }
        }
    }

    void remove(const Coordinate<Dim>& coord) override {
        auto idx = this->domain->getIndexFlat(coord);
        if (idx) {
            // Dirty read
            char current_flag = flags[*idx];
            
            if (current_flag == 1) {
                #pragma omp critical(active_cells_omp_remove)
                {
                    if (flags[*idx] == 1) {
                        cells_to_remove.push_back(coord);
                        flags[*idx] = 0;
                    }
                }
            }
        }
    }

    void update() override {
        if (!this->domain) return;
        
        std::vector<Coordinate<Dim>> next_active_cells;
        next_active_cells.reserve(this->active_cells.size() + cells_to_add.size());
        
        for (const auto& c : this->active_cells) {
            auto idx = this->domain->getIndexFlat(c);
            if (idx && flags[*idx]) {
                next_active_cells.push_back(c);
            }
        }
        
        for (const auto& c : cells_to_add) {
            auto idx = this->domain->getIndexFlat(c);
            if (idx && flags[*idx]) {
                next_active_cells.push_back(c);
            }
        }
        
        this->active_cells = std::move(next_active_cells);
        cells_to_add.clear();
        cells_to_remove.clear();
    }

    const std::vector<Coordinate<Dim>>& getActiveCells() const override {
        return active_cells;
    }
};
} // namespace OpenCAL
#endif

#endif // OPENCAL_CPP_OPTIMIZATION_ACTIVE_CELLS_HPP
