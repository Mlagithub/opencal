#include <OpenCAL/observers/field_snapshot_observer.hpp>

#include <OpenCAL/assembly/observer_factory_args.hpp>
#include <OpenCAL/assembly/simulation_assembly.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/observers/observation_services.hpp>

#include <vector>

namespace opencal::observers
{

    void FieldSnapshotObserver::configure_impl(const pipeline::ObserverFactoryArgs &args)
    {
        spacing_x_ = args.run_config.grid.dx[0];
        spacing_y_ = args.run_config.grid.dx[1];
        spacing_z_ = args.run_config.grid.dx[2];

        // Filename padding follows the simulation length: 500 steps -> 3 digits,
        // 10000 steps -> 5 digits.
        int64_t span = args.run_config.max_steps;
        index_width_ = 1;
        while (span >= 10)
        {
            span /= 10;
            ++index_width_;
        }
        // 快照体积大，写法交给交付入口（未绑定时同步写）；通道与失败策略由
        // 产物类别决定，观察器不再持有执行器。
        out_ = std::make_unique<ObserverOutput>(args.output_dir, args.sim.export_sink());
        out_->register_vti("field");

        // 宏观入口与附加字段在配置期绑定，快照本身不再持有服务指针。
        targets_ = make_sample_targets(args.sim, args.services);
        output_base_ = naming::local_key(0, naming::level_multi_block(args.sim));
        composite_ = args.sim.fine_level != nullptr && !args.sim.fine_level->blocks.empty();
        if (composite_)
        {
            out_->register_vti("field_fine");
            fine_output_base_ =
                naming::local_key(0, naming::level_multi_block(*args.sim.fine_level));
        }

        // PVTI 的全局拓扑只取一次：分解在观测器配置后不再变化。
        auto build_layout = [&](const SimulationAssembly &part, const GridSpec &grid,
                                const std::vector<communication::MpiBlockInfo> &mpi_blocks,
                                const naming::PieceKey &base)
        {
            SnapshotLayout layout;
            const domain::GridGeometry global_grid(grid);
            layout.global = global_grid.box();
            if (!mpi_blocks.empty())
            {
                const auto &first_block = mpi_blocks.front().block;
                layout.halo = {first_block.halo_x(), first_block.halo_y(), first_block.halo_z()};
                for (const auto &block : mpi_blocks)
                {
                    const auto &block_domain = block.block;
                    ASSERT_ENSURE(block_domain.nx() > 0 && block_domain.ny() > 0 &&
                                      block_domain.nz() > 0,
                                  ConfigValidationFailed, "FieldSnapshotObserver",
                                  "snapshot block " + std::to_string(block_domain.block_id()) +
                                      " has an empty local extent");
                    ASSERT_ENSURE(block_domain.halo_x() == layout.halo.x &&
                                      block_domain.halo_y() == layout.halo.y &&
                                      block_domain.halo_z() == layout.halo.z,
                                  ConfigValidationFailed, "FieldSnapshotObserver",
                                  "snapshot blocks must share one halo width; block " +
                                      std::to_string(block_domain.block_id()) +
                                      " disagrees with block " +
                                      std::to_string(first_block.block_id()));
                    SnapshotLayout::Piece piece;
                    piece.key = naming::key_for_block(base, block.block_id());
                    piece.key.rank = block.owner_rank;
                    const domain::BlockGeometry geometry(block.block, global_grid);
                    piece.bounds = geometry.global_memory_box();
                    layout.pieces.push_back(piece);
                }
            }
            else if (!part.blocks.empty())
            {
                const auto &block_domain = part.blocks.front().info.block;
                layout.halo = {block_domain.halo_x(), block_domain.halo_y(), block_domain.halo_z()};
            }
            return layout;
        };
        layout_ = build_layout(args.sim, args.sim.global_domain, args.sim.mpi_blocks, output_base_);
        if (composite_)
            fine_layout_ = build_layout(*args.sim.fine_level, args.sim.fine_level->global_domain,
                                        args.sim.fine_level->mpi_blocks, fine_output_base_);
    }

    bool FieldSnapshotObserver::should_execute(core::Index step) const
    {
        if (step == 0 || interval() == 0)
            return false;
        return step % interval() == 0;
    }

    bool FieldSnapshotObserver::supports(const IObservationServices & /*services*/) const
    {
        // 快照不是“单个宏观场”的消费者：每块各写一片，力矩表示给出一个目标。
        // 能力探测不该因为一个 rank 持有多块而把它判为不支持。
        return true;
    }

    void FieldSnapshotObserver::process(core::Index step, int /*parity*/) const
    {
        if (!out_)
            return;

        std::vector<PieceSpec> coarse_pieces;
        std::vector<std::vector<SnapshotField>> coarse_extras;
        std::vector<PieceSpec> fine_pieces;
        std::vector<std::vector<SnapshotField>> fine_extras;
        const SamplingView sampling;
        for (const auto &target : targets_)
        {
            const auto macro = sampling.live_macro(target);
            if (!macro)
                continue;
            const auto field = sampling.live_field_snapshot(target);
            const domain::MacroFieldView primary =
                field ? domain::MacroFieldView(*field, macro->nx(), macro->ny(), macro->nz())
                      : *macro;
            const core::Index block_id =
                target.block != nullptr ? target.block->block_id() : core::Index(0);
            std::vector<SnapshotField> fields;
            if (target.extras)
            {
                for (const auto &entry : target.extras())
                    fields.push_back({entry.second, entry.first});
            }
            if (target.refinement_level > 0)
            {
                fine_pieces.push_back(
                    {primary, naming::key_for_block(fine_output_base_, block_id)});
                fine_extras.push_back(std::move(fields));
            }
            else
            {
                coarse_pieces.push_back({primary, naming::key_for_block(output_base_, block_id)});
                coarse_extras.push_back(std::move(fields));
            }
        }
        const bool distributed_layout =
            !layout_.pieces.empty() && layout_.pieces.front().key.distributed;
        if (!coarse_pieces.empty() || distributed_layout)
            out_->write_vti_snapshot("field", coarse_pieces, step, spacing_x_, spacing_y_,
                                     spacing_z_, coarse_extras, layout_, index_width_);
        if (!fine_pieces.empty() || (composite_ && !fine_layout_.pieces.empty()))
        {
            const double fine_spacing_x = static_cast<double>(spacing_x_) * 0.5;
            const double fine_spacing_y = static_cast<double>(spacing_y_) * 0.5;
            const double fine_spacing_z = static_cast<double>(spacing_z_) * 0.5;
            out_->write_vti_snapshot("field_fine", fine_pieces, step, fine_spacing_x,
                                     fine_spacing_y, fine_spacing_z, fine_extras, fine_layout_,
                                     index_width_);
        }
    }

} // namespace opencal::observers
