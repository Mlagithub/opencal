#pragma once

#include <OpenCAL/core/config.hpp>

#include <configweave/config.h>

namespace opencal {

/**
 * @brief Parse the engine-independent part of a case into the thin Config.
 *
 * Fills grid, execution controls and backend.  Components that own their own
 * parameters (initial conditions, observers, boundaries, physics) read them
 * from `Config::root` later, so nothing is mirrored here.
 */
void apply_case_setup(Config &config, cfg::View root_view);

} // namespace opencal
