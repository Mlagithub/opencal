#pragma once

#include <OpenCAL/observers/observation_services.hpp>

#include <cstddef>
#include <optional>
#include <vector>

namespace opencal
{

    struct SimulationAssembly;

    namespace observers
    {

        /// PDF capability provider: exposes the shared macro views.
        ///
        /// 本入口只读取已发布的当前步数据：PDF 的宿主宏观场由推进管线在每个观测点
        /// 之前写好，这里不做设备同步，也不重建视图。
        class PdfObservationServices final : public IObservationServices
        {
          public:
            explicit PdfObservationServices(SimulationAssembly &sim);

            std::optional<domain::MacroFieldView> macro(MacroRef where = {}) const override;

            std::optional<domain::AnyFieldView> field_snapshot(MacroRef where = {}) const override;

            /// 已构造并缓存的宏观视图个数：同一（块, 分布）只构造一次，命中缓存
            /// 不再增加。
            std::size_t macro_view_builds() const
            {
                return view_builds_;
            }

          private:
            std::optional<domain::MacroFieldView> cached_view(MacroRef where) const;

            SimulationAssembly &sim_;
            /// [块][分布] 的视图缓存：视图对象在装配后地址稳定、内容随步更新，
            /// 构造一次即可，避免每次采样按名字重查组件。
            mutable std::vector<std::vector<std::optional<domain::MacroFieldView>>> views_;
            mutable std::size_t view_builds_ = 0;
        };

    } // namespace observers
} // namespace opencal
