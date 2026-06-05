#pragma once

#include <OpenCAL/core/types.hpp>
#include <span>

namespace opencal::lbm::backend {

struct Hip {
    static_assert(sizeof(core::real_t) == 0,
        "HIP backend is not yet implemented. "
        "Use CpuSerial or CpuOmp for now.");
};

} // namespace opencal::lbm::backend
