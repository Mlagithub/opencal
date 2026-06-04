#pragma once

// Backward compatibility redirect: IObserver has moved to core/interfaces/IObserver.hpp
// (Constraint C: all extension point interfaces must be centralized in core/interfaces/).
#include <OpenCAL/core/interfaces/IObserver.hpp>

namespace opencal::lbm::observers {
    using opencal::lbm::core::IObserver;
}
