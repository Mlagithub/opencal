#pragma once

#include <OpenCAL/core/types.hpp>
#include <span>

namespace opencal::lbm::backend {

struct Cuda {
    static_assert(sizeof(core::real_t) == 0,
        "CUDA backend is not yet implemented. "
        "Use CpuSerial or CpuOmp for now.");
};

} // namespace opencal::lbm::backend
