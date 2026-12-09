#pragma once
// ============================================================================
//  field_snapshot_observer.hpp — interval-based VTK field snapshots
// ============================================================================
//
//  Historically the run loop wrote `field_step_*.vti` itself, tied to
//  Execution.LogInterval.  This observer owns the same cadence so the run loop
//  only drives steps and observers stay the single observation channel.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/observers/observer_output.hpp>

#include <string>
#include <utility>

namespace opencal {
struct SimulationAssembly;
}

namespace opencal::pipeline {
struct ObserverFactoryArgs;
}

namespace opencal::observers {

class FieldSnapshotObserver : public ObserverBase {
public:
    FieldSnapshotObserver(core::Index interval, std::string output_dir)
        : out_(std::move(output_dir)) {
        set_interval(interval);
        out_.register_vti("field");
    }

    void configure_impl(const pipeline::ObserverFactoryArgs& args) override;

    /// Snapshot k is the state after k + 1 updates.  The driver publishes the
    /// committed step count, so k = step - 1; step 0 is the initial state.
    bool should_execute(core::Index step) const override;

    void process(core::Index step, int parity) const override;

private:
    mutable ObserverOutput out_;
    const SimulationAssembly* sim_ = nullptr;
};

} // namespace opencal::observers
