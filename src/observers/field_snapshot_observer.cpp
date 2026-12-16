#include <OpenCAL/observers/field_snapshot_observer.hpp>

#include <OpenCAL/observers/observation_services.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <vector>

namespace opencal::observers {

void FieldSnapshotObserver::configure_impl(const pipeline::ObserverFactoryArgs& args) {
    sim_ = &args.sim;
    services_ = &args.services;
    dx_ = args.run_config.grid.dx[0];
    dy_ = args.run_config.grid.dx[1];
    dz_ = args.run_config.grid.dx[2];

    // Filename padding follows the simulation length: 500 steps -> 3 digits,
    // 10000 steps -> 5 digits.
    int64_t span = args.run_config.max_steps;
    index_width_ = 1;
    while (span >= 10) {
        span /= 10;
        ++index_width_;
    }
    out_ = std::make_unique<ObserverOutput>(args.output_dir);
    out_->register_vti("field");
}

bool FieldSnapshotObserver::should_execute(core::Index step) const {
    if (step == 0 || interval() == 0)
        return false;
    return step % interval() == 0;
}

void FieldSnapshotObserver::process(core::Index step, int /*parity*/) const {
    if (!out_ || services_ == nullptr)
        return;

    // The moment engine has no distribution list: its macro state is exposed
    // through the observation services, exactly like any other observer reads
    // it.  PDF keeps the assembly overload so MPI ranks still produce the PVTI
    // manifest and the shared global extent.
    if (services_->moment() != nullptr) {
        const auto macro = services_->macro();
        if (!macro)
            return;
        std::vector<domain::AnyFieldView> fields{macro->field()};
        out_->write_vti_snapshot("field", *macro, step,
                                 dx_, dy_, dz_, fields, index_width_);
        return;
    }

    if (sim_ == nullptr || sim_->block().distributions.empty())
        return;
    // VTK snapshots read the PDF macro strip.
    if (!sim_->block().distributions[0].macro_view)
        return;
    out_->write_vti_snapshot("field", *sim_, step, dx_, dy_, dz_,
                             index_width_);
}

} // namespace opencal::observers
