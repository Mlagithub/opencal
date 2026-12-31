#include <OpenCAL/domain/octree_forest.hpp>

#include <algorithm>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <unordered_set>

namespace opencal::domain
{
    namespace
    {
        std::uint64_t split_bits_3d(std::uint32_t value) noexcept
        {
            std::uint64_t x = static_cast<std::uint64_t>(value & 0x3FFu);
            x = (x | (x << 16)) & 0x030000FFULL;
            x = (x | (x << 8)) & 0x0300F00FULL;
            x = (x | (x << 4)) & 0x030C30C3ULL;
            x = (x | (x << 2)) & 0x09249249ULL;
            return x;
        }

        void face_offset(core::FaceDirection direction, int &ox, int &oy, int &oz) noexcept
        {
            const core::LatticeIndex off = core::offset(direction);
            ox = off.x;
            oy = off.y;
            oz = off.z;
        }
    } // namespace

    std::uint64_t OctreeNodeKey::morton_code() const noexcept
    {
        // Shift coordinates to the finest resolution (kMaxOctreeLevel) so that
        // keys across different refinement levels share one monotone SFC order.
        const std::uint32_t shift =
            static_cast<std::uint32_t>(level < kMaxOctreeLevel ? kMaxOctreeLevel - level : 0);
        const std::uint64_t local_morton =
            split_bits_3d(x << shift) | (split_bits_3d(y << shift) << 1) |
            (split_bits_3d(z << shift) << 2);
        return (static_cast<std::uint64_t>(root_index) << 30) | local_morton;
    }

    OctreeNodeKey OctreeNodeKey::parent() const noexcept
    {
        return OctreeNodeKey{root_index, static_cast<std::uint8_t>(level > 0 ? level - 1 : 0),
                             x >> 1, y >> 1, z >> 1};
    }

    OctreeNodeKey OctreeNodeKey::child(int child_index, int dimension) const noexcept
    {
        const std::uint32_t cx = static_cast<std::uint32_t>(child_index & 1);
        const std::uint32_t cy = static_cast<std::uint32_t>((child_index >> 1) & 1);
        const std::uint32_t cz =
            dimension >= 3 ? static_cast<std::uint32_t>((child_index >> 2) & 1) : 0u;
        return OctreeNodeKey{root_index, static_cast<std::uint8_t>(level + 1), (x << 1) | cx,
                             (y << 1) | cy, dimension >= 3 ? ((z << 1) | cz) : 0u};
    }

    std::size_t OctreeNodeKeyHash::operator()(const OctreeNodeKey &key) const noexcept
    {
        std::size_t h = std::hash<std::uint64_t>{}(key.morton_code());
        h ^= std::hash<std::uint32_t>{}(key.level) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }

    OctreeForest::OctreeForest(int dimension, std::uint32_t root_nx, std::uint32_t root_ny,
                               std::uint32_t root_nz, bool periodic_x, bool periodic_y,
                               bool periodic_z)
        : dimension_(dimension), root_nx_(root_nx), root_ny_(root_ny),
          root_nz_(dimension >= 3 ? root_nz : 1u), periodic_{periodic_x, periodic_y, periodic_z}
    {
        if (dimension_ != 2 && dimension_ != 3)
            throw std::invalid_argument("OctreeForest: dimension must be 2 or 3");
        if (root_nx_ == 0 || root_ny_ == 0 || root_nz_ == 0)
            throw std::invalid_argument("OctreeForest: root extents must be positive");

        for (std::uint32_t rz = 0; rz < root_nz_; ++rz)
        {
            for (std::uint32_t ry = 0; ry < root_ny_; ++ry)
            {
                for (std::uint32_t rx = 0; rx < root_nx_; ++rx)
                {
                    const OctreeNodeKey key{root_index(rx, ry, rz), 0, 0, 0, 0};
                    const BlockId id(next_block_id_++);
                    leaves_.emplace(key, LeafEntry{id, 0});
                    id_to_key_.emplace(id, key);
                }
            }
        }
    }

    std::uint32_t OctreeForest::root_index(std::uint32_t rx, std::uint32_t ry,
                                           std::uint32_t rz) const noexcept
    {
        return rx + root_nx_ * (ry + root_ny_ * rz);
    }

    void OctreeForest::decode_root(std::uint32_t root, std::uint32_t &rx, std::uint32_t &ry,
                                   std::uint32_t &rz) const noexcept
    {
        rx = root % root_nx_;
        const std::uint32_t rem = root / root_nx_;
        ry = rem % root_ny_;
        rz = rem / root_ny_;
    }

    std::vector<core::FaceDirection> OctreeForest::active_directions() const
    {
        if (dimension_ == 2)
            return {core::FaceDirection::XNeg, core::FaceDirection::XPos,
                    core::FaceDirection::YNeg, core::FaceDirection::YPos};
        return {core::FaceDirection::XNeg, core::FaceDirection::XPos,
                core::FaceDirection::YNeg, core::FaceDirection::YPos,
                core::FaceDirection::ZNeg, core::FaceDirection::ZPos};
    }

    int OctreeForest::max_level() const noexcept
    {
        int best = 0;
        for (const auto &entry : leaves_)
            best = std::max(best, static_cast<int>(entry.first.level));
        return best;
    }

    const OctreeForest::LeafEntry *OctreeForest::find(const OctreeNodeKey &key) const noexcept
    {
        auto it = leaves_.find(key);
        return (it != leaves_.end()) ? &it->second : nullptr;
    }

    OctreeForest::LeafEntry *OctreeForest::find(const OctreeNodeKey &key) noexcept
    {
        auto it = leaves_.find(key);
        return (it != leaves_.end()) ? &it->second : nullptr;
    }

    const OctreeNodeKey *OctreeForest::key_of(BlockId block_id) const noexcept
    {
        auto it = id_to_key_.find(block_id);
        return (it != id_to_key_.end()) ? &it->second : nullptr;
    }

    std::vector<OctreeNodeKey> OctreeForest::sfc_ordered_leaves() const
    {
        std::vector<OctreeNodeKey> ordered;
        ordered.reserve(leaves_.size());
        for (const auto &entry : leaves_)
            ordered.push_back(entry.first);
        std::sort(ordered.begin(), ordered.end(),
                  [](const OctreeNodeKey &a, const OctreeNodeKey &b)
                  {
                      const std::uint64_t ma = a.morton_code();
                      const std::uint64_t mb = b.morton_code();
                      if (ma != mb)
                          return ma < mb;
                      return a.level < b.level;
                  });
        return ordered;
    }

    bool OctreeForest::same_level_neighbor_key(const OctreeNodeKey &key,
                                               core::FaceDirection direction,
                                               OctreeNodeKey &out_neighbor) const noexcept
    {
        int ox = 0;
        int oy = 0;
        int oz = 0;
        face_offset(direction, ox, oy, oz);
        if (dimension_ == 2 && oz != 0)
            return false;

        const std::int64_t span = std::int64_t{1} << key.level;
        std::uint32_t rx = 0;
        std::uint32_t ry = 0;
        std::uint32_t rz = 0;
        decode_root(key.root_index, rx, ry, rz);

        auto shift_axis = [&](std::uint32_t coord, std::uint32_t &root_coord,
                              std::uint32_t root_extent, int delta, bool periodic) -> std::uint32_t
        {
            std::int64_t next = static_cast<std::int64_t>(coord) + delta;
            std::int64_t next_root = static_cast<std::int64_t>(root_coord);
            if (next < 0)
            {
                next += span;
                --next_root;
            }
            else if (next >= span)
            {
                next -= span;
                ++next_root;
            }
            if (next_root < 0)
            {
                if (!periodic)
                    return UINT32_MAX;
                next_root += static_cast<std::int64_t>(root_extent);
            }
            else if (next_root >= static_cast<std::int64_t>(root_extent))
            {
                if (!periodic)
                    return UINT32_MAX;
                next_root -= static_cast<std::int64_t>(root_extent);
            }
            root_coord = static_cast<std::uint32_t>(next_root);
            return static_cast<std::uint32_t>(next);
        };

        const std::uint32_t nx = shift_axis(key.x, rx, root_nx_, ox, periodic_[0]);
        if (nx == UINT32_MAX)
            return false;
        const std::uint32_t ny = shift_axis(key.y, ry, root_ny_, oy, periodic_[1]);
        if (ny == UINT32_MAX)
            return false;
        const std::uint32_t nz =
            dimension_ >= 3 ? shift_axis(key.z, rz, root_nz_, oz, periodic_[2]) : 0u;
        if (nz == UINT32_MAX)
            return false;

        out_neighbor = OctreeNodeKey{root_index(rx, ry, rz), key.level, nx, ny, nz};
        return true;
    }

    OctreeNeighborRelation OctreeForest::resolve_face_neighbor(const OctreeNodeKey &key,
                                                               core::FaceDirection direction) const
    {
        OctreeNeighborRelation rel;
        OctreeNodeKey same_key{};
        if (!same_level_neighbor_key(key, direction, same_key))
            return rel;

        if (leaves_.count(same_key) != 0)
        {
            rel.kind = OctreeNeighborKind::SameLevel;
            rel.neighbors.push_back(same_key);
            return rel;
        }

        // Check coarser parent (under 2:1 balance, this covers all coarser faces).
        if (same_key.level > 0)
        {
            const OctreeNodeKey coarse = same_key.parent();
            if (leaves_.count(coarse) != 0)
            {
                rel.kind = OctreeNeighborKind::FinerToCoarser;
                rel.neighbors.push_back(coarse);
                return rel;
            }
        }

        // Check finer children touching the shared face.
        int ox = 0;
        int oy = 0;
        int oz = 0;
        face_offset(direction, ox, oy, oz);
        const int num_children = children_per_node();
        for (int c = 0; c < num_children; ++c)
        {
            const int cx = c & 1;
            const int cy = (c >> 1) & 1;
            const int cz = (c >> 2) & 1;
            if ((ox < 0 && cx != 1) || (ox > 0 && cx != 0))
                continue;
            if ((oy < 0 && cy != 1) || (oy > 0 && cy != 0))
                continue;
            if (dimension_ >= 3 && ((oz < 0 && cz != 1) || (oz > 0 && cz != 0)))
                continue;
            const OctreeNodeKey child_key = same_key.child(c, dimension_);
            if (leaves_.count(child_key) != 0)
                rel.neighbors.push_back(child_key);
        }
        if (!rel.neighbors.empty())
            rel.kind = OctreeNeighborKind::CoarserToFiner;
        return rel;
    }

    bool OctreeForest::refine_leaf(const OctreeNodeKey &key)
    {
        auto it = leaves_.find(key);
        if (it == leaves_.end() || key.level >= kMaxOctreeLevel)
            return false;

        const int owner_rank = it->second.rank;
        const BlockId old_id = it->second.block_id;
        leaves_.erase(it);
        id_to_key_.erase(old_id);

        const int count = children_per_node();
        for (int c = 0; c < count; ++c)
        {
            const OctreeNodeKey child_key = key.child(c, dimension_);
            const BlockId child_id(next_block_id_++);
            leaves_.emplace(child_key, LeafEntry{child_id, owner_rank});
            id_to_key_.emplace(child_id, child_key);
        }
        return true;
    }

    bool OctreeForest::coarsen_siblings(const OctreeNodeKey &parent_key)
    {
        if (parent_key.level >= kMaxOctreeLevel || leaves_.count(parent_key) != 0)
            return false;

        const int count = children_per_node();
        int owner_rank = 0;
        for (int c = 0; c < count; ++c)
        {
            auto it = leaves_.find(parent_key.child(c, dimension_));
            if (it == leaves_.end())
                return false;
            if (c == 0)
                owner_rank = it->second.rank;
        }

        for (int c = 0; c < count; ++c)
        {
            const OctreeNodeKey child_key = parent_key.child(c, dimension_);
            auto it = leaves_.find(child_key);
            id_to_key_.erase(it->second.block_id);
            leaves_.erase(it);
        }

        const BlockId parent_id(next_block_id_++);
        leaves_.emplace(parent_key, LeafEntry{parent_id, owner_rank});
        id_to_key_.emplace(parent_id, parent_key);
        return true;
    }

    std::size_t OctreeForest::balance_2to1()
    {
        std::size_t splits = 0;
        const auto dirs = active_directions();
        std::queue<OctreeNodeKey> worklist;
        for (const auto &entry : leaves_)
            worklist.push(entry.first);

        while (!worklist.empty())
        {
            const OctreeNodeKey current = worklist.front();
            worklist.pop();
            if (leaves_.count(current) == 0 || current.level < 2)
                continue;

            // Any active neighbor coarser by >= 2 levels must be refined so the
            // jump across the shared face drops by at least one level.
            const OctreeNodeKey parent_key = current.parent();
            for (const auto dir : dirs)
            {
                OctreeNodeKey parent_neighbor{};
                if (!same_level_neighbor_key(parent_key, dir, parent_neighbor))
                    continue;

                // Walk upward to find an active leaf strictly coarser than parent_key.
                OctreeNodeKey ancestor = parent_neighbor;
                while (ancestor.level > 0)
                {
                    ancestor = ancestor.parent();
                    if (leaves_.count(ancestor) != 0)
                    {
                        if (refine_leaf(ancestor))
                        {
                            ++splits;
                            const int count = children_per_node();
                            for (int c = 0; c < count; ++c)
                                worklist.push(ancestor.child(c, dimension_));
                            worklist.push(current);
                        }
                        break;
                    }
                }
            }
        }
        return splits;
    }

    bool OctreeForest::is_balanced_2to1() const
    {
        const auto dirs = active_directions();
        for (const auto &entry : leaves_)
        {
            const OctreeNodeKey &key = entry.first;
            if (key.level < 2)
                continue;
            const OctreeNodeKey parent_key = key.parent();
            for (const auto dir : dirs)
            {
                OctreeNodeKey parent_neighbor{};
                if (!same_level_neighbor_key(parent_key, dir, parent_neighbor))
                    continue;
                OctreeNodeKey ancestor = parent_neighbor;
                while (ancestor.level > 0)
                {
                    ancestor = ancestor.parent();
                    if (leaves_.count(ancestor) != 0)
                        return false;
                }
            }
        }
        return true;
    }

    RegridPlan OctreeForest::regrid(
        const std::function<RegridMarker(const OctreeNodeKey &)> &marker)
    {
        RegridPlan plan;
        std::vector<OctreeNodeKey> to_refine;
        std::unordered_set<OctreeNodeKey, OctreeNodeKeyHash> coarsen_candidates;
        const auto dirs = active_directions();

        for (const auto &entry : leaves_)
        {
            const OctreeNodeKey &key = entry.first;
            const RegridMarker mark = marker(key);
            if (mark == RegridMarker::Refine && key.level < kMaxOctreeLevel)
                to_refine.push_back(key);
            else if (mark == RegridMarker::Coarsen && key.level > 0)
                coarsen_candidates.insert(key);
        }

        // Apply requested refinements first so 2:1 balance sees the new levels.
        for (const auto &key : to_refine)
        {
            auto it = leaves_.find(key);
            if (it == leaves_.end())
                continue;
            OctreeSplitEvent ev;
            ev.parent_key = key;
            ev.parent_block = it->second.block_id;
            if (refine_leaf(key))
            {
                const int count = children_per_node();
                for (int c = 0; c < count; ++c)
                {
                    const OctreeNodeKey ck = key.child(c, dimension_);
                    ev.child_keys.push_back(ck);
                    ev.child_blocks.push_back(leaves_.at(ck).block_id);
                }
                plan.splits.push_back(std::move(ev));
            }
        }

        // Enforce 2:1 balance and record all cascade splits.
        bool changed = true;
        while (changed)
        {
            changed = false;
            std::vector<OctreeNodeKey> snapshot;
            snapshot.reserve(leaves_.size());
            for (const auto &entry : leaves_)
                snapshot.push_back(entry.first);
            for (const auto &key : snapshot)
            {
                if (leaves_.count(key) == 0 || key.level < 2)
                    continue;
                const OctreeNodeKey parent_key = key.parent();
                for (const auto dir : dirs)
                {
                    OctreeNodeKey parent_neighbor{};
                    if (!same_level_neighbor_key(parent_key, dir, parent_neighbor))
                        continue;
                    OctreeNodeKey ancestor = parent_neighbor;
                    while (ancestor.level > 0)
                    {
                        ancestor = ancestor.parent();
                        auto ait = leaves_.find(ancestor);
                        if (ait == leaves_.end())
                            continue;
                        OctreeSplitEvent ev;
                        ev.parent_key = ancestor;
                        ev.parent_block = ait->second.block_id;
                        if (refine_leaf(ancestor))
                        {
                            const int count = children_per_node();
                            for (int c = 0; c < count; ++c)
                            {
                                const OctreeNodeKey ck = ancestor.child(c, dimension_);
                                ev.child_keys.push_back(ck);
                                ev.child_blocks.push_back(leaves_.at(ck).block_id);
                            }
                            plan.splits.push_back(std::move(ev));
                            changed = true;
                        }
                        break;
                    }
                }
            }
        }

        // Coarsen sibling groups only when every sibling requested coarsen and
        // merging preserves the 2:1 balance invariant.
        std::unordered_set<OctreeNodeKey, OctreeNodeKeyHash> checked_parents;
        const int count = children_per_node();
        for (const auto &ck : coarsen_candidates)
        {
            const OctreeNodeKey parent_key = ck.parent();
            if (!checked_parents.insert(parent_key).second)
                continue;
            bool all_ready = true;
            for (int c = 0; c < count; ++c)
            {
                const OctreeNodeKey sib = parent_key.child(c, dimension_);
                if (coarsen_candidates.count(sib) == 0 || leaves_.count(sib) == 0)
                {
                    all_ready = false;
                    break;
                }
            }
            if (!all_ready)
                continue;

            OctreeMergeEvent ev;
            ev.parent_key = parent_key;
            for (int c = 0; c < count; ++c)
            {
                const OctreeNodeKey sib = parent_key.child(c, dimension_);
                ev.child_keys.push_back(sib);
                ev.child_blocks.push_back(leaves_.at(sib).block_id);
            }
            if (coarsen_siblings(parent_key))
            {
                if (!is_balanced_2to1())
                {
                    // Roll back coarsen to preserve strict 2:1 balance.
                    refine_leaf(parent_key);
                    continue;
                }
                ev.parent_block = leaves_.at(parent_key).block_id;
                plan.merges.push_back(std::move(ev));
            }
        }

        return plan;
    }

    MigrationPlan OctreeForest::rebalance_sfc(
        int num_ranks, const std::function<double(const OctreeNodeKey &)> &weight_fn)
    {
        MigrationPlan plan;
        if (num_ranks <= 0)
            throw std::invalid_argument("OctreeForest::rebalance_sfc: num_ranks must be positive");

        const std::vector<OctreeNodeKey> ordered = sfc_ordered_leaves();
        std::vector<double> weights;
        weights.reserve(ordered.size());
        double total_weight = 0.0;
        for (const auto &key : ordered)
        {
            const double w = std::max(0.0, weight_fn ? weight_fn(key) : 1.0);
            weights.push_back(w);
            total_weight += w;
        }

        plan.rank_loads.assign(static_cast<std::size_t>(num_ranks), 0.0);
        const double target = total_weight / static_cast<double>(num_ranks);
        double prefix = 0.0;
        int current_rank = 0;

        for (std::size_t i = 0; i < ordered.size(); ++i)
        {
            // Advance to next rank when adding half of this leaf crosses target.
            while (current_rank + 1 < num_ranks &&
                   prefix + 0.5 * weights[i] > target * static_cast<double>(current_rank + 1))
            {
                ++current_rank;
            }
            LeafEntry &entry = leaves_.at(ordered[i]);
            if (entry.rank != current_rank)
            {
                plan.moves.push_back(BlockMigration{entry.block_id, ordered[i], entry.rank,
                                                    current_rank});
                entry.rank = current_rank;
            }
            plan.rank_loads[static_cast<std::size_t>(current_rank)] += weights[i];
            prefix += weights[i];
        }

        if (target > 0.0)
        {
            const double max_load =
                *std::max_element(plan.rank_loads.begin(), plan.rank_loads.end());
            plan.imbalance_ratio = (max_load - target) / target;
        }
        return plan;
    }

} // namespace opencal::domain
