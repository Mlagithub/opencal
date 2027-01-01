#pragma once

#include <OpenCAL/assembly/observer_factory_args.hpp>
#include <OpenCAL/assembly/simulation_assembly.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/io/export_sink.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/csv_time_series.hpp>
#include <OpenCAL/observers/output_naming.hpp>

#include <cmath>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

namespace opencal::observers
{

    /**
     * @brief Time-averaged field observer for RANS statistics.
     *
     * Accumulates first and second moments of velocity and density over
     * a user-specified averaging window, producing the following statistics:
     *
     *   - Mean velocity:           u_bar_alpha = <u_alpha>
     *   - Mean density:            rho_bar   = <rho>
     *   - Reynolds stresses:       R_{alpha beta} = <u'_alpha u'_beta>
     *   - Turbulent kinetic energy: k = (1/2) R_{alpha alpha}
     *   - Mean pressure:           p_bar = cs^2 rho_bar
     *
     * The observer runs online (no post-processing needed).  每块各自累计、各自
     * 输出字段文件（文件名带块号），时间序列里的总量则是全归约后的值。
     */
    class TimeAveragedField : public CsvTimeSeriesObserver
    {
      public:
        TimeAveragedField() = default;

        /// Two-phase init: extracts per-block views, start_step, interval,
        /// output_path from args.
        void configure_impl(const pipeline::ObserverFactoryArgs &args) override;

        /// 冻结累加器并把每块的三个统计文件交给 IO 队列。由仿真在排空队列之前
        /// 显式调用；析构不再做 IO，重复调用无副作用。
        void finalize() override;

        /// Number of samples taken so far.
        core::Index sample_count() const
        {
            return sample_count_;
        }

        /// 程序化配置：直接注入采样目标与前缀，跳过 YAML 与装配阶段。
        /// 目标里的节点表与宏观入口由调用方准备，累加器按目标外接盒分配。
        void configure_direct(std::vector<SampleTarget> targets, std::string prefix);

        /// 用装配拓扑推导输出命名与块号；可重复调用刷新布局。
        void configure_output_layout(const SimulationAssembly &sim,
                                     const IObservationServices &services);

        std::size_t output_block_count() const
        {
            return accumulators_.size();
        }

        std::string output_file_name(std::size_t index, const char *name) const
        {
            return block_file(index, name);
        }

      protected:
        std::vector<core::real_t> compute(core::Index step, int /*parity*/) const override;

      private:
        /// 一块的累加器：只覆盖该块自有区的节点。
        struct BlockAccumulator
        {
            SampleTarget target;
            std::vector<core::real_t> mean_ux, mean_uy, mean_uz, mean_rho;
            std::vector<core::real_t> Ruu, Rvv, Rww, Ruv, Ruw, Rvw;
        };

        void allocate_accumulators();

        /// 每块一个文件；块号是否进入文件名由分解拓扑决定，单块运行保持既有布局。
        std::string block_file(std::size_t index, const char *name) const;

        mutable std::vector<BlockAccumulator> accumulators_;
        /// 与 accumulators_ 一一对应的块号：没有块的采样目标记为 0。
        std::vector<core::Index> block_ids_;
        /// 输出身份的 rank / distributed / multi_block：块号逐块取自 block_ids_。
        naming::PieceKey output_base_;
        /// 收尾文件的交付入口；未绑定时同步写。
        io::ExportSink sink_;
        core::Index start_step_ = 0;
        std::string prefix_;

        mutable core::Index sample_count_ = 0;
        /// 最后一个采样步，收尾任务的失败日志用它定位。
        mutable core::Index last_step_ = 0;
        /// 上一次「块缺视图」告警的步号：同一步内多个块只提示一次。
        mutable std::optional<core::Index> warned_step_;
        bool finalized_ = false;
    };

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::TimeAveragedField,
                          "TimeAveragedField", time_averaged_field);
