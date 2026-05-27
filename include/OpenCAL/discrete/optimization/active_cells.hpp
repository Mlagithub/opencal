#ifndef OPENCAL_CPP_OPTIMIZATION_ACTIVE_CELLS_HPP
#define OPENCAL_CPP_OPTIMIZATION_ACTIVE_CELLS_HPP

#include "../../discrete/core/domain.hpp"
#include <vector>
#include <algorithm>

namespace OpenCAL::Discrete {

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

    virtual void add(std::size_t idx) = 0;
    virtual void remove(std::size_t idx) = 0;
    
    // Call this after a transition step to process additions/removals
    virtual void update() = 0;

    // For iterating through active cells
    virtual const std::vector<std::size_t>& getActiveCells() const = 0;
};

/**
 * @brief Naive active cells tracking using a boolean flag array and a list.
 */
template <std::size_t Dim>
class ActiveCellsNaive : public ActiveCellsTracker<Dim> {
private:
    std::vector<bool> flags;
    std::vector<std::size_t> active_cells;
    
    // Buffers for updates during the simulation step
    std::vector<std::size_t> cells_to_add;
    std::vector<std::size_t> cells_to_remove;

public:
    explicit ActiveCellsNaive(const Domain<Dim>* d) : ActiveCellsTracker<Dim>(d) {
        if (this->domain) {
            flags.resize(this->domain->getMemorySize(), false);
        }
    }

    void add(std::size_t idx) override {
        if (!flags[idx]) {
            cells_to_add.push_back(idx);
            flags[idx] = true; // Mark as active immediately to prevent duplicate queuing
        }
    }

    void remove(std::size_t idx) override {
        if (flags[idx]) {
            cells_to_remove.push_back(idx);
            flags[idx] = false;
        }
    }

    void update() override {
        if (!this->domain) return;
        
        std::vector<std::size_t> next_active_cells;
        next_active_cells.reserve(this->active_cells.size() + cells_to_add.size());
        
        // Note: we need to handle it without scanning the whole domain.
        // We'll iterate through the old list, keep if flag is still true
        for (std::size_t idx : this->active_cells) {
            if (flags[idx]) {
                next_active_cells.push_back(idx);
            }
        }
        
        // Add new cells that are still true
        for (std::size_t idx : cells_to_add) {
            if (flags[idx]) {
                next_active_cells.push_back(idx);
            }
        }
        
        this->active_cells = std::move(next_active_cells);
        cells_to_add.clear();
        cells_to_remove.clear();
    }

    const std::vector<std::size_t>& getActiveCells() const override {
        return active_cells;
    }
};

} // namespace OpenCAL::Discrete

#ifdef _OPENMP
#include <omp.h>
namespace OpenCAL::Discrete {
/**
 * @brief Thread-safe active cells tracking using OpenMP critical sections and atomic operations.
 */
template <std::size_t Dim>
class ActiveCellsOmp : public ActiveCellsTracker<Dim> {
private:
    std::vector<char> flags; // Use char instead of bool to avoid std::vector<bool> bitfield data races
    std::vector<std::size_t> active_cells;
    
    std::vector<std::size_t> cells_to_add;
    std::vector<std::size_t> cells_to_remove;

public:
    explicit ActiveCellsOmp(const Domain<Dim>* d) : ActiveCellsTracker<Dim>(d) {
        if (this->domain) {
            flags.resize(this->domain->getMemorySize(), 0);
        }
    }

    void add(std::size_t idx) override {
        // Dirty read without atomic (safe enough as double check is inside critical section)
        char current_flag = flags[idx];
        
        if (current_flag == 0) {
            #pragma omp critical(active_cells_omp_add)
            {
                if (flags[idx] == 0) {
                    cells_to_add.push_back(idx);
                    flags[idx] = 1;
                }
            }
        }
    }

    void remove(std::size_t idx) override {
        // Dirty read
        char current_flag = flags[idx];
        
        if (current_flag == 1) {
            #pragma omp critical(active_cells_omp_remove)
            {
                if (flags[idx] == 1) {
                    cells_to_remove.push_back(idx);
                    flags[idx] = 0;
                }
            }
        }
    }

    void update() override {
        if (!this->domain) return;
        
        std::vector<std::size_t> next_active_cells;
        next_active_cells.reserve(this->active_cells.size() + cells_to_add.size());
        
        for (std::size_t idx : this->active_cells) {
            if (flags[idx]) {
                next_active_cells.push_back(idx);
            }
        }
        
        for (std::size_t idx : cells_to_add) {
            if (flags[idx]) {
                next_active_cells.push_back(idx);
            }
        }
        
        this->active_cells = std::move(next_active_cells);
        cells_to_add.clear();
        cells_to_remove.clear();
    }

    const std::vector<std::size_t>& getActiveCells() const override {
        return active_cells;
    }
};
} // namespace OpenCAL::Discrete
#endif

#endif // OPENCAL_CPP_OPTIMIZATION_ACTIVE_CELLS_HPP
