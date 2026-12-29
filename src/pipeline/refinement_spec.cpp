// ============================================================================
//  refinement_spec.cpp — static refinement configuration parsing
// ============================================================================

#include <OpenCAL/boundaries/boundary_kind.hpp>
#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/domain/domain_decomposer.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/representation_capabilities.hpp>

#include <configweave/config.h>
#include <paramweave/parameter.h>

#include "compile_context.hpp"
#include "compile_phases.hpp"

namespace opencal
{
    bool parse_refinement_spec(CompileContext &ctx, domain::RefinementSpec &out)
    {
        if (!ctx.root.lookup(paramweave::DomainRefinementKey::path))
            return false;
        auto min_cfg = paramweave::get_if_present<paramweave::DomainRefinementMinKey>(ctx.root);
        auto max_cfg = paramweave::get_if_present<paramweave::DomainRefinementMaxKey>(ctx.root);
        if (!min_cfg || !max_cfg)
            return false;
        // 组合约束一次查表、一次汇总：能力矩阵描述当前实现支持的加密形态，
        // 每条不满足都写进同一个错误，避免用户改一处撞下一处。
        const RepresentationCapability &capability =
            representation_capability(ctx.spec.representation);
        std::vector<std::string> errors;
        const auto add_error = [&errors](std::string message)
        { errors.push_back(std::move(message)); };

        if (!capability.static_refinement)
            add_error("static two-level refinement is not supported for the selected "
                      "representation");
        if (ctx.spec.backend == BackendKind::Cuda && !capability.refinement_on_cuda)
            add_error("static two-level refinement is not available on the Cuda backend");
        if (ctx.model.definition().blocks.size() >
            static_cast<std::size_t>(capability.refinement_max_distributions))
            add_error("static two-level refinement supports single-distribution models only");
        if ((ctx.spec.checkpoint.enabled || ctx.spec.checkpoint.restart) &&
            !capability.refinement_with_checkpoint)
            add_error("periodic checkpointing and restart are not supported for static "
                      "two-level refinement yet");
        // Open and moving boundaries are not coupled to the static hierarchy
        // yet: accepting them would silently produce a solution that differs
        // from the uniform grid, so reject the combination before any block
        // is allocated.  Only a uniform constant body force (Physics.BodyForce)
        // is validated: each level receives the lattice-unit force matching
        // its spacing, covered by the constant-force equivalence regression
        // test.  Model-specific couplings generate spatially varying forces
        // or extra scalar fields and are not validated with refinement.
        if (!ctx.model.coupling_specs().empty() && !capability.refinement_with_coupling)
            add_error("model couplings (non-uniform forces or extra scalar fields) are not "
                      "supported with static two-level refinement; only the uniform "
                      "Physics.BodyForce is validated");
        ASSERT_ENSURE(ctx.prep.has_value(), ConfigValidationFailed, "Domain.Refinement",
                      "preprocessing metadata is required to validate boundaries");
        for (const auto &zd : ctx.prep->zones)
        {
            if (zd.boundary_kind.empty())
                continue;
            BoundaryKind kind;
            try
            {
                kind = boundaries::parse_boundary_kind(zd.boundary_kind);
            }
            catch (const std::invalid_argument &)
            {
                add_error("unknown boundary '" + zd.boundary_kind + "' on zone '" + zd.name +
                          "' with static two-level refinement");
                continue;
            }
            if (!refinement_supports_boundary(capability, kind))
                add_error("static two-level refinement does not support boundary '" +
                          zd.boundary_kind + "' on zone '" + zd.name + "'; only " +
                          (capability.refinement_boundaries != nullptr
                               ? capability.refinement_boundaries
                               : "none") +
                          " are validated");
        }
        const auto min_v = core::Vector<core::real_t, 3>::from_config(*min_cfg);
        const auto max_v = core::Vector<core::real_t, 3>::from_config(*max_cfg);
        const int ratio = static_cast<int>(
            paramweave::get_or_default<paramweave::DomainRefinementRatioKey>(ctx.root));
        if (ratio != capability.refinement_ratio)
            add_error("only refinement ratio " + std::to_string(capability.refinement_ratio) +
                      " is supported");
        if (!errors.empty())
        {
            std::string message = "Domain.Refinement: ";
            for (const std::string &error : errors)
                message += error + "; ";
            ASSERT_ENSURE(false, ConfigValidationFailed, "Domain.Refinement", message);
        }

        const auto &grid = ctx.global_domain;
        for (int axis = 0; axis < 3; ++axis)
        {
            if (grid.Nx == 1 && axis == 0)
            {
                out.coarse_min[axis] = 0;
                out.coarse_max[axis] = 1;
                continue;
            }
            const core::Index extent = axis == 0 ? grid.Nx : axis == 1 ? grid.Ny : grid.Nz;
            if (extent <= 1)
            {
                out.coarse_min[axis] = 0;
                out.coarse_max[axis] = 1;
                continue;
            }
            const double spacing = static_cast<double>(grid.dx[axis]);
            const double origin = static_cast<double>(grid.domain_min[axis]);
            const double lower = (static_cast<double>(min_v[axis]) - origin) / spacing;
            const double upper = (static_cast<double>(max_v[axis]) - origin) / spacing;
            const int coarse_lower = static_cast<int>(std::llround(lower));
            const int coarse_upper = static_cast<int>(std::llround(upper));
            ASSERT_ENSURE(std::abs(lower - static_cast<double>(coarse_lower)) < 1e-3 &&
                              std::abs(upper - static_cast<double>(coarse_upper)) < 1e-3,
                          ConfigValidationFailed, "Domain.Refinement",
                          "refinement box must align with the base grid lines on every axis");
            ASSERT_ENSURE(coarse_lower >= 0 && coarse_upper <= static_cast<int>(extent) &&
                              coarse_lower < coarse_upper,
                          ConfigValidationFailed, "Domain.Refinement",
                          "refinement box must be a non-empty region inside the domain");
            out.coarse_min[axis] = coarse_lower;
            out.coarse_max[axis] = coarse_upper;
        }

        const auto coefficients = ctx.model.transport(ctx.spec);
        ASSERT_ENSURE(coefficients.has_value(), ConfigValidationFailed, "Domain.Refinement",
                      "the model does not expose transport coefficients for refinement");
        const double tau_coarse = static_cast<double>(coefficients->tau());
        const double tau_fine = 0.5 + 2.0 * (tau_coarse - 0.5);
        ASSERT_ENSURE(tau_coarse > 0.5 && tau_coarse < 2.0 && tau_fine > 0.5 && tau_fine < 2.0,
                      ConfigValidationFailed, "Domain.Refinement",
                      "refined relaxation time is outside the stable range (0.5, 2)");
        ctx.fine_omega = static_cast<core::real_t>(1.0 / tau_fine);
        out.enabled = true;
        out.ratio = ratio;
        return true;
    }
} // namespace opencal
