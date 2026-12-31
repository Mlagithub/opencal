#pragma once
// ============================================================================
//  moment_builder_support.hpp — shared cold-path helpers for the moment builder
// ============================================================================

#include <OpenCAL/boundaries/zone_nodes.hpp>
#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/interfaces/ISweep.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>

#include <algorithm>
#include <functional>
#include <string>
#include <type_traits>
#include <vector>

namespace opencal::pipeline
{
    namespace moment_detail
    {
        /// Report a local validation failure only after every rank has reported
        /// whether its own validation passed, so one rank cannot throw while the
        /// others continue into a collective.
        inline void agree_local_error(bool use_mpi, const char *context,
                                      const std::string &local_error)
        {
            if (use_mpi)
            {
                const bool all_ok = communication::global_land(local_error.empty());
                if (!all_ok)
                    ASSERT_ENSURE(false, ConfigValidationFailed, context,
                                  local_error.empty() ? "local validation failed on another rank"
                                                      : local_error);
            }
            else if (!local_error.empty())
            {
                ASSERT_ENSURE(false, ConfigValidationFailed, context, local_error);
            }
        }

        /// Run one local validation action, then agree on its outcome across ranks.
        template <class Action>
        void validate_symmetrically(bool use_mpi, const char *context, Action &&action)
        {
            std::string local_error;
            try
            {
                action();
            }
            catch (const std::exception &error)
            {
                local_error = error.what();
            }
            agree_local_error(use_mpi, context, local_error);
        }

        /// Global flat indices of the local blocks' owned inner cells carrying the
        /// requested flag, sorted so a multi-block rank sees the same order as the
        /// single global node list it replaces.
        inline std::vector<core::Index> collect_local_zone_nodes(
            const SimulationAssembly &assembly, const domain::GridGeometry &global_geometry,
            NodeFlag flag_type)
        {
            std::vector<core::Index> nodes;
            for (const auto &block_state : assembly.blocks)
            {
                if (!block_state.flag_field || !block_state.index_lists)
                    continue;
                const domain::BlockDomain block_domain = block_state.domain();
                const domain::BlockGeometry geometry(block_domain, global_geometry);
                // 节点集合与 PDF 侧同一份选择实现（分类器按 flag 维护的索引表），
                // 这里只把本地内存下标换算成本 rank 的全局格点下标。
                for (const core::Index local_index :
                     boundaries::select_zone_nodes(*block_state.index_lists, flag_type))
                {
                    const core::LatticeIndex memory_cell = geometry.from_memory_index(local_index);
                    if (!geometry.contains_inner_memory(memory_cell))
                        continue;
                    const core::LatticeIndex global_cell = geometry.to_global(memory_cell);
                    if (!global_geometry.box().contains(global_cell))
                        continue;
                    nodes.push_back(global_geometry.flat_index(global_cell));
                }
            }
            std::sort(nodes.begin(), nodes.end());
            nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
            return nodes;
        }

        inline dynamics::CouplingKind coupling_kind_of(const CouplingSpec &spec)
        {
            return std::visit(
                [](const auto &value) -> dynamics::CouplingKind
                {
                    using T = std::decay_t<decltype(value)>;
                    if constexpr (std::is_same_v<T, PseudopotentialCoupling>)
                        return dynamics::CouplingKind::Pseudopotential;
                    else if constexpr (std::is_same_v<T, BoussinesqCoupling>)
                        return dynamics::CouplingKind::Boussinesq;
                    else
                        return dynamics::CouplingKind::PhaseField;
                },
                spec);
        }

        /// Small sweep that runs one cold-path action at a scheduled phase.
        class FunctionSweep final : public core::ISweep
        {
          public:
            explicit FunctionSweep(std::function<void()> action) : action_(std::move(action))
            {
            }

            void execute(const core::StepContext & /*context*/) override
            {
                if (action_)
                    action_();
            }

          private:
            std::function<void()> action_;
        };
    } // namespace moment_detail
} // namespace opencal::pipeline
