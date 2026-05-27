#ifndef OPENCAL_CPP_CORE_SUBSTATE_HPP
#define OPENCAL_CPP_CORE_SUBSTATE_HPP

#include "domain.hpp"
#include <vector>
#include <stdexcept>
#include <memory>

namespace OpenCAL::Discrete {

/**
 * @brief Represents a state layer (substate) for the cellular automaton.
 *        Maintains double-buffering (current and next states) to avoid read-write conflicts.
 * 
 * @tparam T The data type of the substate (e.g., int, double, byte).
 * @tparam Dim The number of dimensions.
 */
template <typename T, std::size_t Dim>
class Substate {
private:
    std::vector<T> current_buffer;
    std::vector<T> next_buffer;
    const Domain<Dim>* domain; // Unowned pointer to the domain

public:
    /**
     * @brief Construct a new Substate.
     * 
     * @param d Pointer to the domain defining the size of the cellular space.
     */
    explicit Substate(const Domain<Dim>* d) : domain(d) {
        if (!domain) {
            throw std::invalid_argument("Domain cannot be null");
        }
        current_buffer.resize(domain->getMemorySize());
        next_buffer.resize(domain->getMemorySize());
    }

    /**
     * @brief Initialize all cells in both current and next buffers with a given value.
     */
    void init(const T& value) {
        std::fill(current_buffer.begin(), current_buffer.end(), value);
        std::fill(next_buffer.begin(), next_buffer.end(), value);
    }

    /**
     * @brief Initialize the value of a specific cell in both current and next buffers.
     *        This function is slow as it requires index lookup. Intended for setup.
     */
    void init(const Coordinate<Dim>& coord, const T& value) {
        auto idx = domain->getIndexFlat(coord);
        if (idx) {
            current_buffer[*idx] = value;
            next_buffer[*idx] = value;
        } else {
            throw std::out_of_range("Coordinate out of bounds during initialization");
        }
    }

    /**
     * @brief Retrieves the value from the 'current' buffer.
     */
    const T& get(std::size_t flat_index) const {
        return current_buffer[flat_index];
    }

    /**
     * @brief Writes a value to the 'next' buffer.
     */
    void set(std::size_t flat_index, const T& value) {
        next_buffer[flat_index] = value;
    }

    /**
     * @brief Unsafe write to 'current' buffer. Useful for specific setup scenarios.
     */
    void setCurrentUnsafe(std::size_t flat_index, const T& value) {
        current_buffer[flat_index] = value;
    }

    /**
     * @brief Swaps 'next' buffer into 'current' buffer (efficient move assignment or pointer swap).
     *        This effectively completes one simulation step for this substate.
     */
    void update() {
        // Swap buffers. Next becomes current, and current becomes the new next (whose data will be overwritten).
        std::swap(current_buffer, next_buffer);
    }

    /**
     * @brief Synchronizes the boundary halo regions (Ghost Cells).
     */
    void syncBoundaries(BoundaryCondition bc) {
        if (bc == BoundaryCondition::Flat) return;
        if (bc == BoundaryCondition::Toroidal) {
            std::size_t mem_size = domain->getMemorySize();
            for (std::size_t i = 0; i < mem_size; ++i) {
                auto coord = domain->getCoord(i);
                bool is_halo = false;
                Coordinate<Dim> wrapped_coord;
                for (std::size_t d = 0; d < Dim; ++d) {
                    if (coord[d] < 0 || coord[d] >= domain->getExtent(d)) {
                        is_halo = true;
                    }
                    int wrapped_val = coord[d] % domain->getExtent(d);
                    if (wrapped_val < 0) wrapped_val += domain->getExtent(d);
                    wrapped_coord[d] = wrapped_val;
                }
                
                if (is_halo) {
                    auto phys_idx = domain->getIndexFlat(wrapped_coord);
                    if (phys_idx) {
                        current_buffer[i] = current_buffer[*phys_idx];
                    }
                }
            }
        }
    }

    // Direct access to buffers if needed by optimization layers or kernel implementations
    const std::vector<T>& getCurrentBuffer() const { return current_buffer; }
    std::vector<T>& getNextBuffer() { return next_buffer; }
};

} // namespace OpenCAL::Discrete

#endif // OPENCAL_CPP_CORE_SUBSTATE_HPP
