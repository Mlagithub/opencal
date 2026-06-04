#pragma once

#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <vector>
#include <string>

namespace opencal::lbm::observers {

/**
 * @brief Monitors mass flow rate ṁ = ∫ ρ u·n dA across a specified plane.
 *
 * For the simplest 2D case, sums ρ·ux over a yz-plane (constant x).
 * Critical for detecting mass conservation violations in open-boundary flows.
 *
 * Output CSV: Step, MassFlowRate
 */
class MassFlowRate : public CsvTimeSeriesObserver {
public:
    /**
     * @param macro       Macroscopic field.
     * @param flag_field  Flag field (to filter boundary-type nodes).
     * @param plane_nodes Indices of nodes on the measurement plane.
     * @param normal_dir  Normal direction: 0=x, 1=y, 2=z.
     * @param interval    Sample every N steps.
     * @param filepath    Output CSV.
     */
    MassFlowRate(const domain::MacroField& macro,
                 const domain::FlagField& flag_field,
                 std::vector<core::Index> plane_nodes,
                 int normal_dir,
                 core::Index interval,
                 const std::string& filepath)
        : CsvTimeSeriesObserver(filepath, interval, {"MassFlowRate"}),
          macro_(macro), flag_field_(flag_field),
          plane_nodes_(std::move(plane_nodes)), normal_dir_(normal_dir)
    {}

protected:
    std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override {
        core::real_t mfr = 0.0;

        for (core::Index idx : plane_nodes_) {
            if (flag_field_.get_flag(idx) != core::NodeFlag::FLUID) continue;

            core::real_t rho = macro_.rho(idx);
            core::real_t u_n = 0.0;
            if (normal_dir_ == 0) u_n = macro_.ux(idx);
            else if (normal_dir_ == 1) u_n = macro_.uy(idx);
            else u_n = macro_.uz(idx);

            mfr += rho * u_n;
        }

        return {mfr};
    }

private:
    const domain::MacroField& macro_;
    const domain::FlagField& flag_field_;
    std::vector<core::Index> plane_nodes_;
    int normal_dir_;
};

} // namespace opencal::lbm::observers
