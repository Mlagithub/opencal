#pragma once

#include <OpenCAL/lbm/core/types.hpp>

namespace opencal::lbm::domain {

/**
 * @brief Represents a single uniform block in a multi-block domain.
 */
class BlockDomain {
public:
    BlockDomain(core::Index block_id, core::Index nx, core::Index ny, core::Index nz = 1)
        : block_id_(block_id), nx_(nx), ny_(ny), nz_(nz) {}

    core::Index block_id() const { return block_id_; }
    core::Index nx() const { return nx_; }
    core::Index ny() const { return ny_; }
    core::Index nz() const { return nz_; }

private:
    core::Index block_id_;
    core::Index nx_, ny_, nz_;
};

} // namespace opencal::lbm::domain
