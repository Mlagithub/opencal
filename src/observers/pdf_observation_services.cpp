#include <OpenCAL/observers/pdf_observation_services.hpp>

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/interfaces/IStepScheme.hpp>
#include <OpenCAL/io/state_codec_pdf.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

namespace opencal::observers
{

    namespace
    {
        std::vector<std::unique_ptr<PdfMacroSnapshot>> make_snapshots(SimulationAssembly &sim)
        {
            std::vector<std::unique_ptr<PdfMacroSnapshot>> snapshots;
            for (const auto &block : sim.blocks)
                for (const auto &distribution : block.distributions)
                {
                    if (!distribution.macro_view)
                        continue;
                    const auto &view = *distribution.macro_view;
                    snapshots.push_back(std::make_unique<PdfMacroSnapshot>(
                        view.num_nodes(), view.nx(), view.ny(), view.nz()));
                }
            return snapshots;
        }
    } // namespace

    PdfObservationServices::PdfObservationServices(SimulationAssembly &sim)
        : SnapshotServiceBase<PdfMacroSnapshot>(make_snapshots(sim)), sim_(sim)
    {
        slots_.resize(sim.blocks.size());
        std::size_t next = 0;
        for (std::size_t block = 0; block < sim.blocks.size(); ++block)
        {
            const auto &distributions = sim.blocks[block].distributions;
            slots_[block].assign(distributions.size(), std::nullopt);
            for (std::size_t distribution = 0; distribution < distributions.size(); ++distribution)
            {
                if (distributions[distribution].macro_view)
                {
                    slots_[block][distribution] = next++;
                    slot_refs_.push_back(SlotRef{block, distribution});
                }
            }
        }
    }

    std::optional<std::size_t> PdfObservationServices::slot_of(MacroRef where) const
    {
        if (where.block >= slots_.size())
            return std::nullopt;
        if (where.distribution >= slots_[where.block].size())
            return std::nullopt;
        return slots_[where.block][where.distribution];
    }

    core::Index PdfObservationServices::current_step() const
    {
        // 没有 scheme 的装配（单测/构造期）没有时钟：固定在 0 步，靠
        // state_restored() 或重建快照对象来失效，不把每次查询都当成新步。
        return sim_.scheme ? sim_.scheme->step_index() : 0;
    }

    int PdfObservationServices::current_parity() const
    {
        return sim_.scheme ? sim_.scheme->current_parity() : 0;
    }

    void PdfObservationServices::rebuild_slot(std::size_t slot, core::Index step, int parity) const
    {
        const SlotRef &ref = slot_refs_[slot];
        const auto &distribution = sim_.blocks[ref.block].distributions[ref.distribution];
        if (!distribution.macro_view)
            return;
        const auto &source = *distribution.macro_view;
        auto &snapshot = *snapshots_[slot];
        auto &view = snapshot.prepare();
        const core::Index num_nodes = source.num_nodes();
        for (core::Index i = 0; i < num_nodes; ++i)
        {
            view.rho(i) = source.rho(i);
            view.ux(i) = source.ux(i);
            view.uy(i) = source.uy(i);
            view.uz(i) = source.uz(i);
        }
        // 与力矩表示同一份快照契约：halo 节点不是当前步的物理场，快照显式写
        // 零，避免采样目标包含 halo 时两种表示给出不同结果。
        const domain::BlockDomain block_domain = sim_.blocks[ref.block].domain();
        if (block_domain.halo_x() > 0 || block_domain.halo_y() > 0 || block_domain.halo_z() > 0)
        {
            const core::Index nx = block_domain.nx();
            const core::Index ny = block_domain.ny();
            const core::Index nz = block_domain.nz();
            for (core::Index z = 0; z < nz; ++z)
                for (core::Index y = 0; y < ny; ++y)
                    for (core::Index x = 0; x < nx; ++x)
                    {
                        const bool inner =
                            x >= block_domain.inner_x_begin() && x < block_domain.inner_x_end() &&
                            y >= block_domain.inner_y_begin() && y < block_domain.inner_y_end() &&
                            z >= block_domain.inner_z_begin() && z < block_domain.inner_z_end();
                        if (inner)
                            continue;
                        const core::Index i = x + nx * (y + ny * z);
                        view.rho(i) = core::real_t(0);
                        view.ux(i) = core::real_t(0);
                        view.uy(i) = core::real_t(0);
                        view.uz(i) = core::real_t(0);
                    }
        }
        mark_slot(slot, step, parity);
    }

    std::size_t PdfObservationServices::macro_view_builds() const
    {
        std::size_t built = 0;
        for (const auto &snapshot : snapshots_)
            built += snapshot->view_constructions();
        return built;
    }

    std::optional<domain::AnyFieldView> PdfObservationServices::field_snapshot(MacroRef where) const
    {
        if (where.block >= sim_.blocks.size())
            return std::nullopt;
        auto &block = sim_.blocks[where.block];
        if (where.distribution >= block.distributions.size())
            return std::nullopt;
        auto &distribution = block.distributions[where.distribution];
        if (!distribution.macro_view)
            return std::nullopt;
        std::optional<domain::AnyFieldView> result;
        dispatch_by_lattice(distribution.lattice_tag,
                            [&](auto lat)
                            {
                                using lattice_type = typename decltype(lat)::type;
                                io::PdfStateCodec<lattice_type> codec(*distribution.macro_view);
                                result = codec.field_snapshot();
                            });
        return result;
    }

} // namespace opencal::observers
