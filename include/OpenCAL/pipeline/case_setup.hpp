#pragma once

#include <OpenCAL/pipeline/simulation.hpp>

#include <string>

namespace opencal {

/**
 * @brief Engine-independent part of a case: geometry grid, run controls and
 *        the initial-condition specification.
 *
 * Everything here is derived from the YAML view without touching storage or
 * physics models, so both the PDF and the moment engines can consume it.
 */
struct CaseSetup {
    std::string name;
    GridSpec grid;
    ExecutionSpec execution;
    ComponentSpec init{"Equilibrium", cfg::View{nullptr}};
};

CaseSetup build_case_setup(cfg::View root_view, const std::string& name);

} // namespace opencal
