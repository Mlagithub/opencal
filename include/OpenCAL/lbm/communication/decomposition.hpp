#pragma once

#include <OpenCAL/lbm/core/types.hpp>

namespace opencal::lbm::communication {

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
    int rank_;
    int size_;
    core::Index nx_, ny_, nz_;
};

} // namespace opencal::lbm::communication
