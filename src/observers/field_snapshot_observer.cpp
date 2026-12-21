#include <OpenCAL/observers/field_snapshot_observer.hpp>

#include <OpenCAL/observers/observation_services.hpp>
#include <OpenCAL/pipeline/observation.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <vector>

namespace opencal::observers {

void FieldSnapshotObserver::configure_impl(const pipeline::ObserverFactoryArgs& args) {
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
    // 快照体积大，写法交给交付入口（未绑定时同步写）；通道与失败策略由
    // 产物类别决定，观察器不再持有执行器。
    out_ = std::make_unique<ObserverOutput>(args.output_dir,
                                            args.sim.export_sink());
    out_->register_vti("field");

    // 宏观入口与附加字段在配置期绑定，快照本身不再持有服务指针。
    targets_ = make_sample_targets(args.sim, args.services);
    output_base_ = naming::local_key(0, naming::multi_block_output(args.sim));

    // PVTI 的全局拓扑只取一次：分解在观测器配置后不再变化。
    layout_ = SnapshotLayout{};
    layout_.global = global_dims(args.sim);
    if (!args.sim.mpi_blocks.empty()) {
        const auto& bd = args.sim.mpi_blocks.front().block;
        layout_.halo = {bd.halo_x(), bd.halo_y(), bd.halo_z()};
    } else if (!args.sim.blocks.empty()) {
        const auto& bd = args.sim.blocks.front().info.block;
        layout_.halo = {bd.halo_x(), bd.halo_y(), bd.halo_z()};
    }
    for (const auto& block : args.sim.mpi_blocks) {
        SnapshotLayout::Piece piece;
        piece.key = naming::key_for_block(output_base_, block.block_id());
        piece.key.rank = block.owner_rank;
        const auto bounds = block.block.global_bounds();
        piece.x0 = bounds.x0;
        piece.x1 = bounds.x1;
        piece.y0 = bounds.y0;
        piece.y1 = bounds.y1;
        piece.z0 = bounds.z0;
        piece.z1 = bounds.z1;
        layout_.pieces.push_back(piece);
    }
}

bool FieldSnapshotObserver::should_execute(core::Index step) const {
    if (step == 0 || interval() == 0)
        return false;
    return step % interval() == 0;
}

bool FieldSnapshotObserver::supports(
    const IObservationServices& /*services*/) const
{
    // 快照不是“单个宏观场”的消费者：每块各写一片，力矩表示给出一个目标。
    // 能力探测不该因为一个 rank 持有多块而把它判为不支持。
    return true;
}

void FieldSnapshotObserver::process(core::Index step, int /*parity*/) const {
    if (!out_ || targets_.empty())
        return;

    std::vector<PieceSpec> pieces;
    std::vector<std::vector<SnapshotField>> extras;
    for (const auto& target : targets_) {
        const auto macro = live_macro(target);
        if (!macro)
            continue;
        const core::Index block_id =
            target.block != nullptr ? target.block->block_id() : core::Index(0);
        pieces.push_back({*macro, naming::key_for_block(output_base_, block_id)});

        std::vector<SnapshotField> fields;
        if (target.extras) {
            for (const auto& entry : target.extras())
                fields.push_back({entry.second, entry.first});
        }
        extras.push_back(std::move(fields));
    }
    if (pieces.empty())
        return;

    out_->write_vti_snapshot("field", pieces, step, dx_, dy_, dz_, extras,
                            layout_, index_width_);
}

} // namespace opencal::observers
