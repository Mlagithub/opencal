#include <OpenCAL/observers/field_snapshot_observer.hpp>

#include <OpenCAL/pipeline/observer_factory_args.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

namespace opencal::observers {

void FieldSnapshotObserver::configure_impl(const pipeline::ObserverFactoryArgs& args) {
    sim_ = &args.sim;
}

bool FieldSnapshotObserver::should_execute(core::Index step) const {
    if (step == 0 || interval() == 0)
        return false;
    return (step - 1) % interval() == 0;
}

void FieldSnapshotObserver::process(core::Index step, int /*parity*/) const {
    if (sim_ == nullptr || sim_->distributions.empty())
        return;
    // VTK snapshots read the PDF macro strip today; a moment block has no
    // macro_view, matching the previous run-loop behaviour.
    if (!sim_->distributions[0].macro_view)
        return;
    out_.write_vti_snapshot("field", *sim_, step - 1);
}

} // namespace opencal::observers
