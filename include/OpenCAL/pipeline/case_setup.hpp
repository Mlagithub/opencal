#pragma once

#include <OpenCAL/pipeline/simulation.hpp>

#include <string>

namespace opencal {

/**
 * @brief Engine-independent part of a case parsed directly into the spec.
 *
 * The parser fills grid, execution controls and initial conditions on the
 * SimulationSpec; there is no intermediate copy.
 */
std::vector<InitialConditionSpec> parse_initial_conditions(cfg::View root_view);

void apply_case_setup(SimulationSpec &spec, cfg::View root_view);

} // namespace opencal
