#pragma once
// Forwarding header: the CPU execution policy now lives in core/ so dynamics
// headers can use it without depending on backend/.  Keep this path for
// existing callers.
#include <OpenCAL/core/cpu_serial.hpp>
