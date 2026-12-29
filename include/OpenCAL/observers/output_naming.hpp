#pragma once
// ============================================================================
//  output_naming.hpp — observers 输出文件名的唯一拼装点
// ============================================================================
//
//  快照 piece、时间平均字段与性能日志都在同一份分解上产出文件。名称必须满足
//  两条互相独立的约束：
//
//    1. 同一进程里不同块不能写到同一个文件；
//    2. 同一算例在不同运行间不能因为「某个块恰好没有自有区节点」而改名。
//
//  把这两条写成多处各自判断，会让快照、时间平均与性能日志对同一块给出不同
//  的名字（PVTI 清单引用不到实际文件），或者在空块出现时整体换一套命名。这里
//  集中实现一次，调用方只负责提供块的拓扑身份，不再自己拼后缀。
//
//  范围是 observers 目录内的输出：io/checkpoint 的检查点文件名仍由它自己拼
//  `_r<rank>`，不在本实现的统一范围内。
//
//  与旧命名相比的迁移范围：
//    - 串行运行（含 mpiexec -n 1）名字完全不变；
//    - 多 rank 的 VTI piece 由 `_<rank>` 改为 `_r<rank>`；
//    - 多 rank 的性能日志由 `perf.csv` 改为 `perf_r<rank>.csv`；
//    - 一个 rank 持有多块时，时间平均由 `block<id>_<name>` 改为 `<name>_b<id>`。
//  多 rank 的逐 rank 后缀与 CSV 侧既有规则一致，后处理只需按 `_r<rank>` 与
//  可选的 `_b<block>` 解析，具体模式同时写入运行的元数据。

#include <OpenCAL/communication/mpi_block_info.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <cstddef>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace opencal::observers::naming
{

    /// 一个输出文件在分解视角下的身份。
    ///
    /// distributed 与 multi_block 是两个独立的维度：前者决定文件名里有没有 rank，
    /// 后者决定有没有块号。串行运行两者都为 false，文件名与未分解时完全一致。
    struct PieceKey
    {
        int rank = 0;
        core::Index block_id = 0;
        bool distributed = false;
        bool multi_block = false;
    };

    /// 文件名后缀 `_r<rank>[_b<block>]`；未分解时为空的运行返回空串。
    inline std::string suffix(const PieceKey &key)
    {
        std::string out;
        if (key.distributed)
            out += "_r" + std::to_string(key.rank);
        if (key.multi_block)
            out += "_b" + std::to_string(key.block_id);
        return out;
    }

    /// 快照 piece 的词干：`<channel>_step_<step>[_r<rank>][_b<block>]`。
    ///
    /// 步号按 index_width 补零；补零宽度由算例的总步数决定，调用方已算好。
    inline std::string piece_stem(const std::string &channel, core::Index step, int index_width,
                                  const PieceKey &key)
    {
        std::ostringstream name;
        name << channel << "_step_" << std::setw(index_width) << std::setfill('0') << step
             << suffix(key);
        return name.str();
    }

    /// 在扩展名前插入 rank 与块号：`name.csv` → `name_r0_b3.csv`。
    ///
    /// 只在最后一段路径里找扩展名：目录名里的点不是扩展名分隔符，插到那里会
    /// 把文件写进一个不存在的目录。没有扩展名时直接追加。
    inline std::string tagged_path(const std::string &path, const PieceKey &key)
    {
        const std::string tag = suffix(key);
        if (tag.empty())
            return path;
        const auto slash = path.find_last_of("/\\");
        const auto dot = path.find_last_of('.');
        if (dot == std::string::npos || (slash != std::string::npos && dot < slash))
            return path + tag;
        return path.substr(0, dot) + tag + path.substr(dot);
    }

    /// 本进程输出的块键：rank 取自 MPI 环境，块号与多块标记由调用方给出。
    ///
    /// 多块标记必须来自分解拓扑而不是「本 rank 有数据的块数」：空块也占一个名字，
    /// 否则同一算例在空块出现与否时产出两套文件名。
    inline PieceKey local_key(core::Index block_id, bool multi_block)
    {
        auto &mpi = communication::MpiGuard::instance();
        PieceKey key;
        key.rank = mpi.enabled() ? mpi.rank() : 0;
        key.block_id = block_id;
        key.distributed = mpi.enabled();
        key.multi_block = multi_block;
        return key;
    }

    /// 把布局基准换成某个块的键：rank 与多块标记保持不变，只替换块号。
    inline PieceKey key_for_block(const PieceKey &base, core::Index block_id)
    {
        PieceKey key = base;
        key.block_id = block_id;
        return key;
    }

    /// 分解后是否存在「一个 rank 持有多个块」。
    ///
    /// 判定用全部块（含没有任何自有区节点的块），并覆盖整个分解而不只看本 rank：
    /// 只有当所有 rank 对「文件名要不要带块号」得出同一结论时，PVTI 清单的引用
    /// 才与本 rank 写出的文件对得上。串行运行时本地块列表同样参与判定，本进程
    /// 持有多块也不会互相覆盖。
    /// Whether the blocks of one level share a channel and therefore need a
    /// block suffix to stay distinct.  Ignores the refinement level: a
    /// composite grid writes its coarse and fine blocks to different snapshot
    /// channels, so the presence of a fine level alone must not rename the
    /// coarse files.
    inline bool level_multi_block(const SimulationAssembly &sim)
    {
        if (sim.blocks.size() > 1)
            return true;
        std::unordered_map<int, int> per_rank;
        for (const auto &block : sim.mpi_blocks)
            if (++per_rank[block.owner_rank] > 1)
                return true;
        return false;
    }

    inline bool multi_block_output(const SimulationAssembly &sim)
    {
        if (level_multi_block(sim))
            return true;
        // A composite grid carries two levels with distinct block ids: outputs
        // that mix both levels in one channel (e.g. time-averaged fields) need
        // the block suffix even when each level has a single block.
        if (sim.fine_level &&
            (!sim.fine_level->blocks.empty() || !sim.fine_level->mpi_blocks.empty()))
            return true;
        return false;
    }

    /// 约定说明写进运行的元数据，后处理可据此解析出实际文件名。
    inline constexpr std::string_view kPiecePattern =
        "<channel>_step_<step>[_r<rank>][_b<block>].vti";
    inline constexpr std::string_view kTimeAveragedPattern =
        "<prefix><field>[_r<rank>][_b<block>].csv";
    inline constexpr std::string_view kPerformancePattern = "<name>[_r<rank>].csv";

} // namespace opencal::observers::naming
