#pragma once

// Backward compatibility redirect: IObserver has moved to core/interfaces/IObserver.hpp
// (Constraint C: all extension point interfaces must be centralized in core/interfaces/).
#include <OpenCAL/core/interfaces/IObserver.hpp>

namespace opencal::observers {
    using opencal::core::IObserver;
}
