#pragma once

#include <OpenCAL/core/types.hpp>

namespace opencal::communication {

/**
 * @brief Coordinates domain decomposition topologies across parallel processes.
 */
class Decomposition {
public:
    Decomposition(int rank, int size, core::Index nx, core::Index ny, core::Index nz = 1)
        : rank_(rank), size_(size), nx_(nx), ny_(ny), nz_(nz) {}

    int rank() const { return rank_; }
    int size() const { return size_; }

private:
    [[maybe_unused]] int rank_;
    [[maybe_unused]] int size_;
    [[maybe_unused]] core::Index nx_, ny_, nz_;
};

} // namespace opencal::communication
