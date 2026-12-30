#include <OpenCAL/backend/cpu_omp.hpp>
#include <OpenCAL/backend/cpu_serial.hpp>
#include <OpenCAL/config/lbm_keys.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/domain/grid_classifier.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/representation/pdf/streaming.hpp>

#include <paramweave/parameter.h>

#include <utility>

#include "pdf_builder_internal.hpp"

namespace opencal
{
    void compile_pdf_classification(CompileContext &ctx)
    {
        auto &s = ctx.spec;
        auto &sim = ctx.sim;
        ctx.pdf_stream_partitions.assign(sim.blocks.size(), nullptr);

        const std::string traversal_name =
            paramweave::get_or_default<paramweave::ExecutionInneroutertraversalorderKey>(ctx.root);
        domain::NodeTraversalOrder traversal_order = domain::NodeTraversalOrder::RowMajor;
        if (traversal_name == "RowMajor")
            traversal_order = domain::NodeTraversalOrder::RowMajor;
        else if (traversal_name == "MortonTile")
            traversal_order = domain::NodeTraversalOrder::MortonTile;
        else
            ASSERT_ENSURE(false, ConfigValidationFailed, "Execution.InnerOuterTraversalOrder",
                          "unsupported node traversal order '" + traversal_name +
                              "'; valid values: RowMajor, MortonTile");

        // 分类、内外点切分与索引表都是块内的量：每块各自算一次。
        for (std::size_t block_ordinal = 0; block_ordinal < sim.blocks.size(); ++block_ordinal)
        {
            ctx.select_block(block_ordinal);

            auto &blk = ctx.block();
            OPENCAL_INFO("GridClassifier: classifying ", blk.num_nodes(), " nodes of block ",
                         static_cast<long long>(blk.block_id()), "...");

            // ── Stage 1: classify every allocated node ──
            // BlockDomain is the single source of truth for local dimensions, halos,
            // offsets, and per_* — no separate GridSpec or MpiBlockInfo needed.
            domain::BlockDomain classify_block = blk.domain();
            auto classify_result = domain::GridClassifier::classify_points(
                classify_block, *blk.flag_field, ctx.global_domain);

            // Stage 2: split FLUID nodes into inner / outer
            if (!blk.distributions.empty())
            {
                dispatch_by_lattice(blk.distributions[0].lattice_tag,
                                    [&](auto lat)
                                    {
                                        using L = typename decltype(lat)::type;
                                        // 内存坐标是本地块（含 halo）的布局，不是全局网格。
                                        domain::GridClassifier::build_inner_outer<L>(
                                            classify_result, blk.nx, blk.ny, blk.nz,
                                            traversal_order);
                                    });
            }

            if (!blk.distributions.empty())
            {
                dispatch_by_lattice(
                    blk.distributions[0].lattice_tag,
                    [&](auto lat)
                    {
                        using L = typename decltype(lat)::type;
                        ctx.pdf_stream_partitions[block_ordinal] =
                            std::make_shared<opencal::representation::pdf::PdfStreamPartition>(
                                opencal::representation::pdf::make_stream_partition<L>(
                                    classify_result.index_lists, blk.nx, blk.ny, blk.nz));
                    });

                // 每个分布按自己的格子方向建链接表；同格子的分布共享同一份。
                std::vector<std::pair<LatticeTag, std::shared_ptr<domain::LinkTable>>> tables;
                for (auto &d : blk.distributions)
                {
                    std::shared_ptr<domain::LinkTable> table;
                    for (const auto &existing : tables)
                        if (existing.first == d.lattice_tag)
                            table = existing.second;
                    if (!table)
                    {
                        dispatch_by_lattice(d.lattice_tag,
                                            [&](auto lat)
                                            {
                                                using L = typename decltype(lat)::type;
                                                domain::GridClassifier::build_links<L>(
                                                    classify_result, classify_block,
                                                    ctx.global_domain);
                                            });
                        table = std::make_shared<domain::LinkTable>(
                            std::move(classify_result.link_table));
                        tables.emplace_back(d.lattice_tag, table);
                    }
                    d.link_table = table;
                }
            }

            // ── Transfer results to the block ──
            blk.flag_field =
                std::make_shared<domain::FlagField>(std::move(classify_result.flag_field));
            blk.index_lists =
                std::make_shared<domain::IndexLists>(std::move(classify_result.index_lists));
        }
        ctx.select_block(0);

        // 物理面包络不需要、也不能被填充：它没有发送方，唯一正确的用法是在碰撞
        // 拉取时按壁面闭合处理。曾经用“从相邻流体单元抄一份”的启发式填充补齐它，
        // 但那条规则与单 rank 的数组边界反弹在边/角上不等价，于是同一个算例在
        // 1 rank 与 2 rank 下走两套离散。
    }

} // namespace opencal
