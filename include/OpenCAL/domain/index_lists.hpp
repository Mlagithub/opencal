#pragma once

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/geometry_data/node_flags.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/io/logger.hpp>
#include <array>
#include <unordered_set>
#include <vector>

namespace opencal::domain {

/**
 * @brief Organizes lattice node indices into contiguous lists grouped by
 *        NodeFlag, enabling data-driven branchless execution.
 *
 * FLUID nodes are further split into inner (all Q neighbors in-bounds)
 * and outer (some neighbors out-of-bounds) lists so the Scheduler can
 * route them to the fast (NeighborOffsets) and safe (neighbor_index)
 * collision paths respectively.
 *
 * The internal storage is std::array<vector<Index>, NodeFlag::COUNT>,
 * automatically sized at compile time via the COUNT sentinel.
 */
class IndexLists {
public:
  static constexpr size_t NUM_FLAGS =
      static_cast<size_t>(core::NodeFlag::COUNT);

  IndexLists() {
    for (auto &list : lists_by_flag_) {
      list.clear();
    }
  }

  // =========================================================================
  // Population
  // =========================================================================

  /**
   * @brief Register a node under a specific flag type.
   *
   * A node may appear in multiple lists (e.g. a corner node that is
   * both FLUID and adjacent to a boundary).  Callers should add it
   * to each relevant list.
   */
  void add_node(core::Index idx, core::NodeFlag flag) {
    auto id = static_cast<size_t>(flag);
    ASSERT_INDEX_IN(id, NUM_FLAGS);
    lists_by_flag_[id].push_back(idx);
  }

  // =========================================================================
  // Query
  // =========================================================================

  /// Get the list of all nodes with the given flag.
  core::span<const core::Index> get_nodes(core::NodeFlag flag) const {
    auto id = static_cast<size_t>(flag);
    ASSERT_INDEX_IN(id, NUM_FLAGS);
    const auto& vec = lists_by_flag_[id];
    return {vec.data(), vec.size()};
  }

  /// Convenience: all FLUID nodes (inner + outer).
  core::span<const core::Index> fluid() const {
    return get_nodes(core::NodeFlag::FLUID);
  }

  /// Convenience: all solid bounce-back nodes.
  core::span<const core::Index> solid_bounce_back() const {
    return get_nodes(core::NodeFlag::SOLID_BOUNCE_BACK);
  }

  /// Convenience: velocity inlet nodes.
  core::span<const core::Index> inlet_velocity() const {
    return get_nodes(core::NodeFlag::INLET_VELOCITY);
  }

  /// Convenience: outlet nodes.
  core::span<const core::Index> outlet() const {
    return get_nodes(core::NodeFlag::OUTLET);
  }

  // =========================================================================
  // Inner / outer fluid split
  // =========================================================================

  /**
   * @brief Split the FLUID list into inner (all Q neighbors in-bounds)
   *        and outer (some neighbors out-of-bounds) sub-lists.
   *
   * Must be called once after all nodes have been added, and before
   * the Scheduler starts consuming the lists.  Requires grid dimensions.
   *
   * Complexity: O(|FLUID| × Q).  For typical 3D blocks, |FLUID| is
   * ~90% of N³ and this is a cold-path initialization cost.
   */
  void build_inner_outer(core::Index /*Nx*/, core::Index /*Ny*/, core::Index /*Nz*/) {
    inner_list_.clear();
    outer_list_.clear();

    // We need Lattice direction info.  Since this is a non-template class,
    // we use a helper that the caller invokes per Lattice type.
    // For now, reserve space and provide a template build method.
    inner_list_.reserve(
        lists_by_flag_[static_cast<size_t>(core::NodeFlag::FLUID)].size());
    outer_list_.reserve(
        lists_by_flag_[static_cast<size_t>(core::NodeFlag::FLUID)].size() / 10);
  }

  /**
   * @brief Template method: split FLUID nodes using lattice direction info.
   *
   * Call as: index_lists.build_inner_outer<D2Q9>(Nx, Ny);
   */
  template <typename Lattice>
  void build_inner_outer_lattice(core::Index Nx, core::Index Ny,
                                 core::Index Nz = 1) {
    inner_list_.clear();
    outer_list_.clear();

    const auto &fluid =
        lists_by_flag_[static_cast<size_t>(core::NodeFlag::FLUID)];
    inner_list_.reserve(fluid.size());
    outer_list_.reserve(fluid.size() / 10);

    for (core::Index idx : fluid) {
      bool all_in_bounds = true;

      // D-parameterized coordinate decomposition (row-major)
      core::Index coords[3] = {};
      core::Index rem = idx;
      core::Index N_dims[] = {Nx, Ny, Nz};
      for (int d = 0; d < Lattice::D; ++d) {
        coords[d] = rem % N_dims[d];
        rem /= N_dims[d];
      }

      for (int i = 0; i < Lattice::Q; ++i) {
        int N_dims_arr[] = {static_cast<int>(Nx), static_cast<int>(Ny),
                            static_cast<int>(Nz)};
        for (int d = 0; d < Lattice::D; ++d) {
          int nc = static_cast<int>(coords[d]) + Lattice::c[i][d];
          if (nc < 0 || nc >= N_dims_arr[d]) {
            all_in_bounds = false;
            break;
          }
        }
        if (!all_in_bounds)
          break;
      }

      if (all_in_bounds) {
        inner_list_.push_back(idx);
      } else {
        outer_list_.push_back(idx);
      }
    }

    OPENCAL_INFO_ALL("IndexLists inner/outer split: ", inner_list_.size(),
                     " inner nodes, ", outer_list_.size(),
                     " outer nodes (Total FLUID: ", fluid.size(), ")");
  }

  /// Inner FLUID nodes: all Q neighbors guaranteed in-bounds.
  core::span<const core::Index> inner_nodes() const { return {inner_list_.data(), inner_list_.size()}; }

  /// Outer FLUID nodes: at least one neighbor out of bounds.
  core::span<const core::Index> outer_nodes() const { return {outer_list_.data(), outer_list_.size()}; }

  // =========================================================================
  // Management
  // =========================================================================

  /// Directly set the inner / outer lists (used by GridClassifier::build_inner_outer).
  void set_inner_outer(std::vector<core::Index> inner,
                       std::vector<core::Index> outer) {
      inner_list_ = std::move(inner);
      outer_list_ = std::move(outer);
  }

  /// Move specified nodes from the inner list to the outer list.
  /// Used when MPI ghost layers invalidate the "all neighbours
  /// in-bounds" assumption for cells adjacent to the decomposition
  /// boundary — they must run in B3 (outer, after halo_end) rather
  /// than B2 (inner, before halo_end).
  void reclassify_inner_to_outer(core::span<const core::Index> nodes) {
    if (nodes.empty()) return;
    // Build a fast-lookup set from the span
    std::unordered_set<core::Index> to_move(nodes.begin(), nodes.end());
    std::vector<core::Index> new_inner;
    new_inner.reserve(inner_list_.size());
    for (auto idx : inner_list_) {
      if (to_move.count(idx))
        outer_list_.push_back(idx);
      else
        new_inner.push_back(idx);
    }
    inner_list_ = std::move(new_inner);
  }

  /// Clear all lists.
  void clear() {
    for (auto &list : lists_by_flag_) {
      list.clear();
    }
    inner_list_.clear();
    outer_list_.clear();
  }

private:
  /// Per-NodeFlag index lists.  Size fixed at compile time via COUNT.
  std::array<std::vector<core::Index>, NUM_FLAGS> lists_by_flag_;

  /// Inner / outer FLUID split (populated by build_inner_outer_lattice).
  std::vector<core::Index> inner_list_;
  std::vector<core::Index> outer_list_;
};

} // namespace opencal::domain
