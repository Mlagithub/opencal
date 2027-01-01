#pragma once
// ============================================================================
//  auto_regrid.hpp — automatic dynamic-AMR driver for the Simulation loop
// ============================================================================
//
//  Connects the dynamic OctreeForest / RegridPipeline to the simulation time
//  loop:
//    - every `interval` committed steps the marker function is evaluated on
//      the active leaves;
//    - `run_scalar_regrid_cycle` performs split/merge, 2:1 balancing, SFC
//      rebalance and conservative payload transfer;
//    - when the topology changed, the rebuild hook materializes the new leaf
//      blocks and rebuilds the assembly/state from the transferred payloads.
//
//  The driver is transport-injected (send/rank callbacks) so it runs both in
//  serial unit tests and over MPI point-to-point links.

#include <OpenCAL/domain/block_forest.hpp>
#include <OpenCAL/domain/octree_forest.hpp>
#include <OpenCAL/domain/regrid_pipeline.hpp>

#include <cstddef>
#include <functional>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace opencal::pipeline
{
    struct AutoRegridConfig
    {
        core::Index interval = 0; ///< 0 disables automatic regridding
        int dimension = 2;
        int root_nx = 1;
        int root_ny = 1;
        int root_nz = 1;
        bool periodic_x = false;
        bool periodic_y = false;
        bool periodic_z = false;
    };

    class AutoRegridDriver
    {
      public:
        using MarkerFn = std::function<domain::RegridMarker(const domain::OctreeNodeKey &)>;
        using WeightFn = std::function<double(const domain::OctreeNodeKey &)>;
        using RebuildFn = std::function<bool(const domain::RegridCycleResult &)>;
        using SendFn = std::function<void(int destination_rank, domain::BlockId,
                                          const domain::BlockScalarField &)>;
        using RecvFn = std::function<domain::BlockScalarField(int source_rank, domain::BlockId)>;

        AutoRegridDriver(const AutoRegridConfig &config, MarkerFn marker, WeightFn weight,
                         RebuildFn rebuild, int rank_count, int my_rank, SendFn send_fn,
                         RecvFn recv_fn)
            : config_(config), marker_(std::move(marker)), weight_(std::move(weight)),
              rebuild_(std::move(rebuild)), rank_count_(rank_count), my_rank_(my_rank),
              send_(std::move(send_fn)), recv_(std::move(recv_fn)),
              forest_(config.dimension, static_cast<std::uint32_t>(config.root_nx),
                      static_cast<std::uint32_t>(config.root_ny),
                      static_cast<std::uint32_t>(std::max(config.root_nz, 1)), config.periodic_x,
                      config.periodic_y, config.periodic_z)
        {
        }

        const AutoRegridConfig &config() const noexcept
        {
            return config_;
        }
        domain::OctreeForest &forest() noexcept
        {
            return forest_;
        }
        const domain::OctreeForest &forest() const noexcept
        {
            return forest_;
        }

        /// Per-leaf scalar payload used to exercise conservative transfer.
        /// A caller can seed leaf fields; unseeded leaves get a constant field.
        void set_payload(domain::BlockId block_id, domain::BlockScalarField field)
        {
            payloads_[block_id] = std::move(field);
        }
        const std::unordered_map<domain::BlockId, domain::BlockScalarField, domain::BlockIdHash> &
        payloads() const noexcept
        {
            return payloads_;
        }

        bool enabled() const noexcept
        {
            return config_.interval > 0 && static_cast<bool>(marker_);
        }

        /// Evaluate the automatic regrid cadence at a committed global step.
        /// Returns true when a topology change was applied in this call.
        bool tick(core::Index step)
        {
            if (!enabled() || step == 0 || config_.interval <= 0 || step % config_.interval != 0)
                return false;
            return force_cycle();
        }

        /// Run one regrid cycle immediately (used by the cadence and by tests).
        bool force_cycle()
        {
            if (!marker_)
                return false;
            // Populate default constant payloads for newly created leaves after a
            // previous cycle so payload migration covers every active leaf.
            for (const auto &key : forest_.sfc_ordered_leaves())
            {
                const auto *leaf = forest_.find(key);
                if (leaf == nullptr)
                    continue;
                if (payloads_.find(leaf->block_id) == payloads_.end())
                {
                    domain::BlockScalarField field;
                    field.nx = 2;
                    field.ny = 2;
                    field.nz = config_.dimension >= 3 ? 2 : 1;
                    field.data.assign(static_cast<std::size_t>(field.nx) * field.ny * field.nz,
                                      core::real_t(1));
                    payloads_.emplace(leaf->block_id, std::move(field));
                }
            }
            const std::size_t before_leaves = forest_.num_leaves();
            auto result = domain::run_scalar_regrid_cycle(forest_, marker_, rank_count_,
                                                          weight_ ? weight_ : default_weight(),
                                                          my_rank_, payloads_, send_, recv_);
            const bool changed = forest_.num_leaves() != before_leaves ||
                                 !result.regrid.splits.empty() || !result.regrid.merges.empty();
            last_rebuild_ok_ = true;
            if (changed && rebuild_)
                last_rebuild_ok_ = rebuild_(result);
            ++cycles_;
            last_ = result;
            return changed;
        }

        std::size_t cycles() const noexcept
        {
            return cycles_;
        }
        const domain::RegridCycleResult &last_result() const noexcept
        {
            return last_;
        }
        bool last_rebuild_ok() const noexcept
        {
            return last_rebuild_ok_;
        }

      private:
        static WeightFn default_weight()
        {
            return [](const domain::OctreeNodeKey &) { return 1.0; };
        }

        AutoRegridConfig config_;
        MarkerFn marker_;
        WeightFn weight_;
        RebuildFn rebuild_;
        int rank_count_ = 1;
        int my_rank_ = 0;
        SendFn send_;
        RecvFn recv_;
        domain::OctreeForest forest_;
        std::unordered_map<domain::BlockId, domain::BlockScalarField, domain::BlockIdHash>
            payloads_;
        domain::RegridCycleResult last_;
        std::size_t cycles_ = 0;
        bool last_rebuild_ok_ = true;
    };

} // namespace opencal::pipeline
