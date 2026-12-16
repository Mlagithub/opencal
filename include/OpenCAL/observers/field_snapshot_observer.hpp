#pragma once
// ============================================================================
//  field_snapshot_observer.hpp — interval-based VTK field snapshots
// ============================================================================
//
//  VTK snapshots are a normal observer: configured through Execution.Observers
//  (type "FieldSnapshot") and driven by its own interval.  The run loop only
//  drives steps, so observers stay the single observation channel.

#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/observers/observer_base.hpp>
#include <OpenCAL/observers/observer_output.hpp>

#include <memory>
#include <string>
#include <utility>

namespace opencal {
struct SimulationAssembly;
namespace observers {
class IObservationServices;
}
}

namespace opencal::pipeline {
struct ObserverFactoryArgs;
}

namespace opencal::observers {

class FieldSnapshotObserver : public ObserverBase {
public:
    FieldSnapshotObserver() = default;

    void configure_impl(const pipeline::ObserverFactoryArgs& args) override;

    /// Snapshots are numbered by the completed step count: 1..MaxSteps.
    /// A step of 0 is the initial state and is not written.
    bool should_execute(core::Index step) const override;

    void process(core::Index step, int parity) const override;

    /// 快照自己按块遍历本地块（或经 services 取力矩宏观场），不依赖
    /// “本 rank 只有一块”的假设。
    bool supports(const IObservationServices& services) const override;

private:
    mutable std::unique_ptr<ObserverOutput> out_;
    const SimulationAssembly* sim_ = nullptr;
    /// Representation capability used for block-independent snapshots (moment).
    const observers::IObservationServices* services_ = nullptr;
    /// Physical spacing reported in the VTK header.
    core::real_t dx_ = 1, dy_ = 1, dz_ = 1;
    /// Zero-padding width, derived from Execution.MaxSteps.
    int index_width_ = 8;
};

} // namespace opencal::observers

// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver,
                          opencal::observers::FieldSnapshotObserver,
                          "FieldSnapshot", field_snapshot);
