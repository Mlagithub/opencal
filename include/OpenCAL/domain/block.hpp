#pragma once

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/config.hpp>
#include <OpenCAL/core/face_direction.hpp>
#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/domain/neighbor_offsets.hpp>

#include <array>
#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

namespace opencal::domain
{

    /**
     * @brief A single uniform grid block — the fundamental topological unit of
     *        the LBM domain.
     *
     * BlockDomain owns the local grid dimensions, halo thickness, global offset,
     * AMR level, periodicity flags and face roles.  Coordinate conversion and
     * global/periodic mapping are provided by BlockGeometry and GridGeometry.
     *
     * This is a host-side object.  GPU kernels receive POD parameters derived
     * from the geometry, not the block itself.
     */
    class BlockDomain
    {
      public:
        // =========================================================================
        //  Constructors
        // =========================================================================

        /// Default constructor — identity block (1×1×1, no halo).
        BlockDomain() : block_id_(0), nx_(1), ny_(1), nz_(1), halo_x_(0), halo_y_(0), halo_z_(0)
        {
        }

        /// Uniform-halo constructor：三轴同一厚度。减小 nz 或对 2D 块请用逐轴构造器，
        /// 否则默认厚度与 nz=1 的组合会超出局部尺寸上限。
        BlockDomain(core::Index block_id, core::Index nx, core::Index ny, core::Index nz = 1,
                    int halo_radius = 1)
            : block_id_(block_id), nx_(nx), ny_(ny), nz_(nz), halo_x_(halo_radius),
              halo_y_(halo_radius), halo_z_(halo_radius)
        {
            validate_invariants();
        }

        /// Per-dimension halo constructor — axes that are NOT decomposed get
        /// halo=0 so that inner_begin/end span the full local range.
        BlockDomain(core::Index block_id, core::Index nx, core::Index ny, core::Index nz, int hx,
                    int hy, int hz)
            : block_id_(block_id), nx_(nx), ny_(ny), nz_(nz), halo_x_(hx), halo_y_(hy), halo_z_(hz)
        {
            validate_invariants();
        }

        /// Full constructor — all topological parameters.
        BlockDomain(core::Index block_id, core::Index nx, core::Index ny, core::Index nz, int hx,
                    int hy, int hz, core::Index off_x, core::Index off_y, core::Index off_z,
                    int level = 0, bool per_x = false, bool per_y = false, bool per_z = false)
            : block_id_(block_id), nx_(nx), ny_(ny), nz_(nz), halo_x_(hx), halo_y_(hy), halo_z_(hz),
              off_x_(off_x), off_y_(off_y), off_z_(off_z), level_(level), per_x_(per_x),
              per_y_(per_y), per_z_(per_z)
        {
            validate_invariants();
        }

        // =========================================================================
        //  Identity
        // =========================================================================

        core::Index block_id() const
        {
            return block_id_;
        }
        int level() const
        {
            return level_;
        }

        // =========================================================================
        //  Grid dimensions (local, including halo layers)
        // =========================================================================

        core::Index nx() const
        {
            return nx_;
        }
        core::Index ny() const
        {
            return ny_;
        }
        core::Index nz() const
        {
            return nz_;
        }
        core::Index total_nodes() const
        {
            return nx_ * ny_ * nz_;
        }

        // =========================================================================
        //  Ghost layer (per-axis)
        // =========================================================================

        int halo_x() const
        {
            return halo_x_;
        }
        int halo_y() const
        {
            return halo_y_;
        }
        int halo_z() const
        {
            return halo_z_;
        }
        /// Uniform access: max across axes (backward compat).
        int halo_radius() const
        {
            return (halo_x_ > halo_y_ && halo_x_ > halo_z_)
                       ? halo_x_
                       : (halo_y_ > halo_z_ ? halo_y_ : halo_z_);
        }

        // =========================================================================
        //  Global position
        // =========================================================================

        core::Index off_x() const
        {
            return off_x_;
        }
        core::Index off_y() const
        {
            return off_y_;
        }
        core::Index off_z() const
        {
            return off_z_;
        }

        // =========================================================================
        //  Periodicity
        // =========================================================================

        bool per_x() const
        {
            return per_x_;
        }
        bool per_y() const
        {
            return per_y_;
        }
        bool per_z() const
        {
            return per_z_;
        }

        // =========================================================================
        //  Face roles — the six faces, each either Communication or Physical
        // =========================================================================

        /// 这一面究竟“和另一个块/自己相接”还是“物理域的边”。
        /// 拓扑只回答“有没有邻居块”，而“物理域的边”在每个 rank 上都独立成立，
        /// 所以角色必须显式记录：周期面即使没有跨 rank 邻居（单块周期域）也是
        /// 通信面，只是发送方是自己；物理面永远不会有发送方。
        enum class FaceRole : std::uint8_t
        {
            Physical = 0,
            Communication = 1
        };

        FaceRole face_role(core::FaceDirection direction) const
        {
            const std::uint8_t bit = face_bit(direction);
            return (face_comm_mask_ & bit) ? FaceRole::Communication : FaceRole::Physical;
        }

        bool is_communication_face(core::FaceDirection direction) const
        {
            return face_role(direction) == FaceRole::Communication;
        }

        void set_face_role(core::FaceDirection direction, FaceRole role)
        {
            const std::uint8_t bit = face_bit(direction);
            if (role == FaceRole::Communication)
                face_comm_mask_ = static_cast<std::uint8_t>(face_comm_mask_ | bit);
            else
                face_comm_mask_ =
                    static_cast<std::uint8_t>(face_comm_mask_ & static_cast<std::uint8_t>(~bit));
        }

        // =========================================================================
        //  Interior node ranges (physical nodes, excluding halo)
        // =========================================================================

        core::Index inner_x_begin() const
        {
            return halo_x_;
        }
        core::Index inner_x_end() const
        {
            return nx_ - halo_x_;
        }
        core::Index inner_y_begin() const
        {
            return halo_y_;
        }
        core::Index inner_y_end() const
        {
            return ny_ - halo_y_;
        }
        core::Index inner_z_begin() const
        {
            return halo_z_;
        }
        core::Index inner_z_end() const
        {
            return nz_ - halo_z_;
        }

        core::Index num_inner_nodes() const
        {
            return (inner_x_end() - inner_x_begin()) * (inner_y_end() - inner_y_begin()) *
                   (inner_z_end() - inner_z_begin());
        }

        /// Physical grid dimensions (excluding halo).
        core::Index Nx_phys() const
        {
            return nx_ - 2 * halo_x_;
        }
        core::Index Ny_phys() const
        {
            return ny_ - 2 * halo_y_;
        }
        core::Index Nz_phys() const
        {
            return nz_ - 2 * halo_z_;
        }

        /// Face layer ranges in local memory coordinates for a face direction.
        /// The send box holds the inner layer and the receive box the matching
        /// halo layer, both half-open and expressed with LatticeBox.
        struct FaceExtent
        {
            core::LatticeBox send_box;
            core::LatticeBox recv_box;
        };

        FaceExtent face_extent(core::FaceDirection direction) const
        {
            return face_extent(core::offset(direction));
        }

        /// General lattice offset variant used by halo topology detection for
        /// diagonal directions, where more than one axis may shrink at once.
        FaceExtent face_extent(const core::LatticeIndex &delta) const
        {
            core::LatticeBox send_box{
                {static_cast<int>(inner_x_begin()), static_cast<int>(inner_y_begin()),
                 static_cast<int>(inner_z_begin())},
                {static_cast<int>(inner_x_end()), static_cast<int>(inner_y_end()),
                 static_cast<int>(inner_z_end())}};
            core::LatticeBox recv_box = send_box;
            const int offset_x = delta.x;
            const int offset_y = delta.y;
            const int offset_z = delta.z;
            if (halo_x_ > 0)
            {
                if (offset_x > 0)
                {
                    send_box.lo.x = static_cast<int>(inner_x_end()) - 1;
                    send_box.hi.x = static_cast<int>(inner_x_end());
                    recv_box.lo.x = static_cast<int>(inner_x_end());
                    recv_box.hi.x = static_cast<int>(inner_x_end()) + 1;
                }
                else if (offset_x < 0)
                {
                    send_box.lo.x = static_cast<int>(inner_x_begin());
                    send_box.hi.x = static_cast<int>(inner_x_begin()) + 1;
                    recv_box.lo.x = static_cast<int>(inner_x_begin()) - 1;
                    recv_box.hi.x = static_cast<int>(inner_x_begin());
                }
            }
            if (halo_y_ > 0)
            {
                if (offset_y > 0)
                {
                    send_box.lo.y = static_cast<int>(inner_y_end()) - 1;
                    send_box.hi.y = static_cast<int>(inner_y_end());
                    recv_box.lo.y = static_cast<int>(inner_y_end());
                    recv_box.hi.y = static_cast<int>(inner_y_end()) + 1;
                }
                else if (offset_y < 0)
                {
                    send_box.lo.y = static_cast<int>(inner_y_begin());
                    send_box.hi.y = static_cast<int>(inner_y_begin()) + 1;
                    recv_box.lo.y = static_cast<int>(inner_y_begin()) - 1;
                    recv_box.hi.y = static_cast<int>(inner_y_begin());
                }
            }
            if (halo_z_ > 0)
            {
                if (offset_z > 0)
                {
                    send_box.lo.z = static_cast<int>(inner_z_end()) - 1;
                    send_box.hi.z = static_cast<int>(inner_z_end());
                    recv_box.lo.z = static_cast<int>(inner_z_end());
                    recv_box.hi.z = static_cast<int>(inner_z_end()) + 1;
                }
                else if (offset_z < 0)
                {
                    send_box.lo.z = static_cast<int>(inner_z_begin());
                    send_box.hi.z = static_cast<int>(inner_z_begin()) + 1;
                    recv_box.lo.z = static_cast<int>(inner_z_begin()) - 1;
                    recv_box.hi.z = static_cast<int>(inner_z_begin());
                }
            }
            return FaceExtent{send_box, recv_box};
        }

        // =========================================================================
        //  Setters (for deferred initialisation by DomainDecomposer)
        // =========================================================================

        void set_global_offset(core::Index ox, core::Index oy, core::Index oz)
        {
            off_x_ = ox;
            off_y_ = oy;
            off_z_ = oz;
        }
        void set_level(int lvl)
        {
            level_ = lvl;
        }
        void set_periodicity(bool px, bool py, bool pz)
        {
            per_x_ = px;
            per_y_ = py;
            per_z_ = pz;
        }

        // =========================================================================
        //  Template methods — neighbour lookup & offsets
        // =========================================================================

        /**
         * @brief Get the neighbour of `idx` along Lattice direction `dir`.
         *
         * 邻居查找统一委托给按块网格构造的 GridGeometry：周期轴按块周期
         * 回绕，非周期轴越界返回空。
         *
         * @tparam Lattice  Lattice descriptor (D2Q9, D3Q19, …).
         */
        template <typename Lattice>
        std::optional<core::Index> neighbor(core::Index idx, int dir) const;

        /**
         * @brief Precompute gather offsets for inner-node fast path.
         *
         * Cold-path initialisation — call once, reuse across time steps.
         */
        template <typename Lattice> NeighborOffsets<Lattice> precompute_offsets() const;

        /**
         * @brief Check whether all Q Lattice neighbours of `idx` are in-bounds.
         *
         * An inner node can safely use the precomputed-offset fast path.
         */
        template <typename Lattice> bool is_inner(core::Index idx) const;

      private:
        static std::uint8_t face_bit(core::FaceDirection direction)
        {
            ASSERT_ENSURE(
                core::is_valid_face_direction(direction), ConfigValidationFailed, "BlockDomain",
                "invalid face direction value " + std::to_string(static_cast<unsigned>(direction)));
            return static_cast<std::uint8_t>(1u << static_cast<unsigned>(direction));
        }

        void validate_invariants() const
        {
            ASSERT_ENSURE(nx_ > 0 && ny_ > 0 && nz_ > 0, ConfigValidationFailed, "BlockDomain",
                          "block " + std::to_string(block_id_) +
                              " dimensions must be positive (got " + std::to_string(nx_) + " x " +
                              std::to_string(ny_) + " x " + std::to_string(nz_) + ")");
            ASSERT_ENSURE(
                halo_x_ >= 0 && halo_y_ >= 0 && halo_z_ >= 0, ConfigValidationFailed, "BlockDomain",
                "block " + std::to_string(block_id_) + " halo thickness must be non-negative");
            ASSERT_ENSURE(static_cast<std::int64_t>(2) * halo_x_ <= nx_ &&
                              static_cast<std::int64_t>(2) * halo_y_ <= ny_ &&
                              static_cast<std::int64_t>(2) * halo_z_ <= nz_,
                          ConfigValidationFailed, "BlockDomain",
                          "block " + std::to_string(block_id_) +
                              " halo thickness exceeds its local dimensions");
            constexpr core::Index kMaxIndex = std::numeric_limits<core::Index>::max();
            ASSERT_ENSURE(nx_ <= kMaxIndex / ny_, ConfigValidationFailed, "BlockDomain",
                          "block " + std::to_string(block_id_) +
                              " node count overflows the storage index (Nx * Ny)");
            const core::Index xy = nx_ * ny_;
            ASSERT_ENSURE(nz_ <= kMaxIndex / xy, ConfigValidationFailed, "BlockDomain",
                          "block " + std::to_string(block_id_) +
                              " node count overflows the storage index (Nx * Ny * Nz)");
        }

        core::Index block_id_;
        core::Index nx_, ny_, nz_;
        int halo_x_, halo_y_, halo_z_;

        core::Index off_x_ = 0, off_y_ = 0, off_z_ = 0;
        int level_ = 0;
        bool per_x_ = false, per_y_ = false, per_z_ = false;
        /// 六面各自的角色，位序与 core::FaceDirection 一致。默认 Physical：没有
        /// 任何邻居信息时把边界当成物理域边，比当成通信面安全（不会等一个永远不来的消息）。
        std::uint8_t face_comm_mask_ = 0;
    };

} // namespace opencal::domain

// =============================================================================
//  Template method implementations
// =============================================================================

namespace opencal::domain
{

    // ── Member neighbour ──

    template <typename Lattice>
    std::optional<core::Index> BlockDomain::neighbor(core::Index idx, int dir) const
    {
        return GridGeometry(nx_, ny_, nz_, per_x_, per_y_, per_z_)
            .neighbor_index<Lattice>(idx, dir);
    }

    // ── Precompute offsets ──

    template <typename Lattice> NeighborOffsets<Lattice> BlockDomain::precompute_offsets() const
    {
        return NeighborOffsets<Lattice>::compute(nx_, ny_, nz_);
    }

    // ── Inner check (uses the grid neighbour lookup for bounds checking) ──

    template <typename Lattice> bool BlockDomain::is_inner(core::Index idx) const
    {
        const GridGeometry geometry(nx_, ny_, nz_, per_x_, per_y_, per_z_);
        for (int dir = 0; dir < Lattice::Q; ++dir)
        {
            if (!geometry.neighbor_index<Lattice>(idx, dir).has_value())
                return false;
        }
        return true;
    }

} // namespace opencal::domain
