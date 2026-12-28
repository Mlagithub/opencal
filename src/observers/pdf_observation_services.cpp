#include <OpenCAL/observers/pdf_observation_services.hpp>

#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/io/state_codec_pdf.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

namespace opencal::observers
{

    PdfObservationServices::PdfObservationServices(SimulationAssembly &sim) : sim_(sim)
    {
    }

    std::optional<domain::MacroFieldView> PdfObservationServices::macro(MacroRef where) const
    {
        if (where.block >= sim_.blocks.size())
            return std::nullopt;
        if (where.distribution >= sim_.blocks[where.block].distributions.size())
            return std::nullopt;
        return cached_view(where);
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

    std::optional<domain::MacroFieldView> PdfObservationServices::cached_view(MacroRef where) const
    {
        // 缓存前提：装配完成后块列表与每个块的分布表只做原地数值更新，不重新
        // 排布或替换对象——视图指向的是 MacroView 对象本身。槽位数量变化说明
        // 前提被破坏，此时丢弃该块的缓存并重取，绝不沿用旧视图。
        if (views_.size() != sim_.blocks.size())
        {
            views_.clear();
            views_.resize(sim_.blocks.size());
        }

        const auto &distributions = sim_.blocks[where.block].distributions;
        auto &per_block = views_[where.block];
        if (per_block.size() != distributions.size())
            per_block.assign(distributions.size(), std::nullopt);

        auto &cached = per_block[where.distribution];
        if (!cached)
        {
            cached = distributions[where.distribution].macro_field();
            if (cached)
                ++view_builds_;
        }
        return cached;
    }

} // namespace opencal::observers
