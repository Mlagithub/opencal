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
    // 快照体积大，写法交给后台队列；队列为空时 ObserverOutput 同步写。
    out_->set_export_queue(args.sim.io_queue.get());
    out_->register_vti("field");
}

bool FieldSnapshotObserver::should_execute(core::Index step) const {
    if (step == 0 || interval() == 0)
        return false;
    return step % interval() == 0;
}

bool FieldSnapshotObserver::supports(
    const IObservationServices& /*services*/) const
{
    // 快照不是“单个宏观场”的消费者：PDF 走逐块路径，力矩表示经 services
    // 取当前层。能力探测不该因为一个 rank 持有多块而把它判为不支持。
    return true;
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
        // 力矩引擎整块推进，没有逐块宏观场；块号仍取自装配，命名规则与 PDF
        // 路径同源，分解后改用多块引擎时不会退回同名覆盖。
        const core::Index block_id =
            (sim_ != nullptr && !sim_->blocks.empty())
                ? sim_->blocks.front().block_id()
                : 0;
        const bool multi = sim_ != nullptr &&
                           naming::multi_block_output(*sim_);
        std::vector<domain::AnyFieldView> fields{macro->field()};
        out_->write_vti_snapshot("field", *macro, step,
                                 dx_, dy_, dz_, fields, index_width_,
                                 naming::local_key(block_id, multi));
        return;
    }

    if (sim_ == nullptr || sim_->blocks.empty() ||
        sim_->blocks.front().distributions.empty())
        return;
    // VTK snapshots read the PDF macro strip; the assembly overload writes one
    // piece per local block.
    if (!sim_->blocks.front().distributions[0].macro_view)
        return;
    out_->write_vti_snapshot("field", *sim_, step, dx_, dy_, dz_,
                             index_width_);
}

} // namespace opencal::observers
