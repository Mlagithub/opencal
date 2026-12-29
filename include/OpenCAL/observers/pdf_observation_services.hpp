#pragma once

#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/observers/macro_snapshot.hpp>
#include <OpenCAL/observers/observation_services.hpp>
#include <OpenCAL/observers/snapshot_service_base.hpp>

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace opencal
{

    struct SimulationAssembly;

    namespace observers
    {

        /// Private layer backing a PDF macro snapshot: rho, ux, uy, uz.
        struct PdfMacroSnapshotState : domain::FieldStorage
        {
            PdfMacroSnapshotState(core::Index nodes, core::Index /*align*/)
                : domain::FieldStorage(nodes, 4)
            {
            }
        };

        using PdfMacroSnapshot = MacroSnapshot<PdfMacroSnapshotState, MacroSnapshotView>;

        /// PDF capability provider: macro snapshots rebuilt from the distribution
        /// macro views at most once per (step, parity).
        class PdfObservationServices final : public SnapshotServiceBase<PdfMacroSnapshot>
        {
          public:
            explicit PdfObservationServices(SimulationAssembly &sim);

            /// 表示状态导出的字段视图（场快照输出用），与 `macro()` 不同：它
            /// 返回的是活动宏观场的实时视图而非步标记副本，两者在同一观察步内
            /// 读到的数值相同，但前者不缓存、后者按 (step, parity) 缓存。
            std::optional<domain::AnyFieldView> field_snapshot(MacroRef where = {}) const override;

            /// 宏观快照视图对象被构造的次数：每个（块, 分布）在首次重建时构造
            /// 一次，之后重建复用同一视图。缓存失效时这个计数会增长。
            std::size_t macro_view_builds() const;

          protected:
            std::optional<std::size_t> slot_of(MacroRef where) const override;
            core::Index current_step() const override;
            int current_parity() const override;
            void sync_host() const override
            {
            }
            void rebuild_slot(std::size_t slot, core::Index step, int parity) const override;

          private:
            /// 扁平快照下标对应的（块, 分布），按构造顺序排列。
            struct SlotRef
            {
                std::size_t block = 0;
                std::size_t distribution = 0;
            };

            SimulationAssembly &sim_;
            /// [块][分布] → 扁平快照下标；没有宏观场的分布为空。
            std::vector<std::vector<std::optional<std::size_t>>> slots_;
            std::vector<SlotRef> slot_refs_;
        };

    } // namespace observers
} // namespace opencal
