#ifndef OPENCAL_CPP_UTILS_IO_HPP
#define OPENCAL_CPP_UTILS_IO_HPP

#include "../discrete/core/substate.hpp"
#include "../discrete/core/domain.hpp"
#include <fstream>
#include <sstream>
#include <string>
#include <stdexcept>

namespace OpenCAL {
using namespace OpenCAL::Discrete;

/**
 * @brief Load a 2D substate from a space-separated text file.
 *        The file has ROWS lines, each containing COLS space-separated values.
 *        Values are loaded into both current and next buffers.
 */
template <typename T>
void loadSubstate2D(Substate<T, 2>& substate, const Domain<2>& domain, const std::string& filepath) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filepath);
    }

    int rows = domain.getExtent(0);
    int cols = domain.getExtent(1);

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            T value;
            if (!(file >> value)) {
                throw std::runtime_error("Unexpected end of file or bad format at (" +
                    std::to_string(i) + ", " + std::to_string(j) + ") in " + filepath);
            }
            auto idx = domain.getIndexFlat(Coordinate<2>(i, j));
            if (idx) {
                substate.setCurrentUnsafe(*idx, value);
                substate.set(*idx, value); // also set next buffer
            }
        }
    }
}

/**
 * @brief Save a 2D substate to a space-separated text file.
 */
template <typename T>
void saveSubstate2D(const Substate<T, 2>& substate, const Domain<2>& domain, const std::string& filepath) {
    std::ofstream file(filepath);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file for writing: " + filepath);
    }

    int rows = domain.getExtent(0);
    int cols = domain.getExtent(1);

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            auto idx = domain.getIndexFlat(Coordinate<2>(i, j));
            if (idx) {
                file << substate.get(*idx);
            }
            if (j < cols - 1) file << " ";
        }
        file << "\n";
    }
}

} // namespace OpenCAL

#endif // OPENCAL_CPP_UTILS_IO_HPP
