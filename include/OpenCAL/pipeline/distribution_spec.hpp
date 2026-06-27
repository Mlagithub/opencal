#pragma once
// ============================================================================
//  distribution_spec.hpp — DistributionSpec & CouplingSpec declaration types
// ============================================================================

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/core/config_utils.hpp>  // ParamValue, param_get

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace opencal {

// Re-export for backward compatibility (defined in core/config_utils.hpp)
using core::ParamValue;
using core::param_get;

// ============================================================================
//  DistributionSpec — model's declaration of one LBM distribution
// ============================================================================
//  Pure data — no factory functions.  PdfView / dynamics creation is handled
//  by LatticeFactory.

struct DistributionSpec {
    std::string name;
    LatticeTag lattice;
    bool has_macro_fields = false;
    bool has_force_field  = false;
    std::vector<std::string> scalar_fields;   // e.g. {"temperature"} or {"Bx","By","Bz"}
    std::string collision_type = "BGK";
    double tau   = 0.8;
    double rho_init = 1.0;
    std::map<std::string, ParamValue> sgs_params{};  // SGS model constants (Cs, Cw, ...)
};

// ============================================================================
//  CouplingSpec — model's declaration of one inter-distribution coupling
// ============================================================================

struct CouplingSpec {
    std::string type;                         // "Pseudopotential" | "Boussinesq" | …
    std::vector<int> sources;                 // distribution indices
    std::vector<int> targets;                 // distribution indices
    std::map<std::string, ParamValue> params;
};

} // namespace opencal
