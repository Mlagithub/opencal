#pragma once

#include <OpenCAL/assembly/observer_factory_args.hpp>
#include <OpenCAL/assembly/simulation_assembly.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>
#include <OpenCAL/observers/block_sampling.hpp>
#include <OpenCAL/observers/csv_time_series.hpp>

#include <fstream>
#include <optional>
#include <string>
#include <vector>

namespace opencal::observers
{

    class CuttingPlane : public CsvTimeSeriesObserver
    {
      public:
        CuttingPlane() = default;

        /// Two-phase init: extracts per-block views, plane_axis, plane_pos,
        /// interval, output_path.
        void configure_impl(const pipeline::ObserverFactoryArgs &args) override;

        core::Index num_plane_nodes() const;

        /// 程序化配置：直接给定平面参数、全局轴长与采样目标，跳过装配阶段。
        void configure_direct(int axis, core::Index pos, core::Index axis_extent,
                              std::vector<SampleTarget> targets);

      protected:
        std::vector<core::real_t> compute(core::Index /*step*/, int /*parity*/) const override;

      private:
        static std::vector<std::string> build_columns()
        {
            return {"AvgRho", "MaxU"};
        }

        /// 用全局轴长度建立切面节点表。长度必须来自全局域而不是本 rank 的块：
        /// 各 rank 各自截断位置会让同一个平面在分解下被拼成两个不同的平面。
        void build_indices(core::Index axis_extent);

        std::vector<SampleTarget> targets_;
        int plane_axis_ = 2;
        core::Index plane_pos_ = 0;
        /// 上一次「块缺视图」告警的步号：同一步内多个块只提示一次。
        mutable std::optional<core::Index> warned_step_ = std::nullopt;
    };

} // namespace opencal::observers
// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::CuttingPlane,
                          "CuttingPlane", cutting_plane);
