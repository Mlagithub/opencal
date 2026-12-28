#pragma once
// ============================================================================
//  moment_relaxation_kernel.hpp — lattice-agnostic CPU update on (rho, u, Pi)
// ============================================================================
//
//  The update is split so geometry never sits inside the node loop:
//
//    stage_i_collide   node-local: cache the relaxed Pi and the relaxation
//                      rate actually used at the node (subgrid model included)
//    stage_ii_gather   geometry-free: tile the grid into bricks, rebuild the
//                      post-collision values needed by a brick into a fixed
//                      scratch, then pull fluid neighbours into the next state
//
//  The rebuild is separated from the pull because the post-collision value of
//  a node is the same whichever direction it is later streamed in.  Fusing the
//  two evaluates every node once per direction, which is what made the
//  third-order term dominate the step.
//
//  The cut-link wall pass lives in boundaries/moment/cut_link_wall.hpp, which
//  walks the cut links once, rebuilds the bounced value on each link from the
//  state cached here and adds its moment contribution to the provisional
//  target.
//
//  Moments are linear in the distributions, so a wall contribution is added
//  directly to (rho, rho*u, Pi) and no distribution is stored.  The half-way
//  staircase condition is the q = 1/2 case of the same correction, so both
//  wall models share one path, and momentum exchange on the same links gives
//  the wall force used for drag and lift.
//
//  Every lattice direction is written through Lattice::c_at / w_at / opp_at
//  and every tensor component through MomentLayout::pi_index, so the same
//  code serves D2Q9, D3Q19 and D3Q27 without per-dimension branches.
//
//  A node on a non-periodic face is a prescribed boundary: the gather leaves
//  it alone and a boundary layer refills it after the wall pass.  Periodic
//  faces wrap instead.  On a single block the faces of the grid are the
//  domain faces, so the owned set follows from the periodic flags.  A
//  halo-padded block instead needs the domain boundary to be expressed in
//  global coordinates, because its local faces are halo cells; the owned set
//  is therefore supplied explicitly when a block has halos, while the
//  periodic flags keep describing only the wrap inside the block.

#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/math/tensor.hpp>
#include <OpenCAL/core/static_for.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/block_transform.hpp>

#include <OpenCAL/backend/executor.hpp>
#include <OpenCAL/dynamics/moment_collision_operator.hpp>
#include <OpenCAL/dynamics/moment_math.hpp>
#include <OpenCAL/dynamics/rules/bgk_rule.hpp>
#include <OpenCAL/dynamics/rules/force_rule.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace opencal::dynamics::relaxation
{

#if defined(__AVX2__)
    /// One AVX2 register holding `width` cells that are consecutive along x.
    ///
    /// The gather combines only quantities that are unit-stride along x, so a
    /// lane batch needs nothing beyond load, store and arithmetic.  `axpy` is
    /// specialised on the lattice component, which is integral: a zero
    /// component drops the term and a unit component becomes an add or a
    /// subtract, so no multiply is ever emitted for c.
    template <class T> struct SimdRegister;

    template <> struct SimdRegister<double>
    {
        using type = __m256d;
        static constexpr int width = 4;

        static type load(const double *p)
        {
            return _mm256_loadu_pd(p);
        }
        static void store(double *p, type v)
        {
            _mm256_storeu_pd(p, v);
        }
        static type zero()
        {
            return _mm256_setzero_pd();
        }
        static type set1(double v)
        {
            return _mm256_set1_pd(v);
        }
        static type add(type a, type b)
        {
            return _mm256_add_pd(a, b);
        }
        static type sub(type a, type b)
        {
            return _mm256_sub_pd(a, b);
        }
        static type mul(type a, type b)
        {
            return _mm256_mul_pd(a, b);
        }
        static type div(type a, type b)
        {
            return _mm256_div_pd(a, b);
        }

        template <int S> static void axpy(type &acc, const type &f)
        {
            if constexpr (S == 1)
                acc = _mm256_add_pd(acc, f);
            else if constexpr (S == -1)
                acc = _mm256_sub_pd(acc, f);
        }
    };

    template <> struct SimdRegister<float>
    {
        using type = __m256;
        static constexpr int width = 8;

        static type load(const float *p)
        {
            return _mm256_loadu_ps(p);
        }
        static void store(float *p, type v)
        {
            _mm256_storeu_ps(p, v);
        }
        static type zero()
        {
            return _mm256_setzero_ps();
        }
        static type set1(float v)
        {
            return _mm256_set1_ps(v);
        }
        static type add(type a, type b)
        {
            return _mm256_add_ps(a, b);
        }
        static type sub(type a, type b)
        {
            return _mm256_sub_ps(a, b);
        }
        static type mul(type a, type b)
        {
            return _mm256_mul_ps(a, b);
        }
        static type div(type a, type b)
        {
            return _mm256_div_ps(a, b);
        }

        template <int S> static void axpy(type &acc, const type &f)
        {
            if constexpr (S == 1)
                acc = _mm256_add_ps(acc, f);
            else if constexpr (S == -1)
                acc = _mm256_sub_ps(acc, f);
        }
    };

    /// A register used as a scalar, so an expression written for one cell also
    /// evaluates `width` cells at once.
    ///
    /// The operators exist only to make the reconstruction formulas type
    /// generic: every literal there is a real_t, which is broadcast, and every
    /// combination is elementwise, which is exactly what a lane needs.
    template <class T> struct Lane
    {
        using reg = SimdRegister<T>;
        using type = typename reg::type;
        static constexpr int width = reg::width;

        type v;

        Lane() : v(reg::zero())
        {
        }
        /// A plain scalar, broadcast to every cell of the lane.
        Lane(T s) : v(reg::set1(s))
        {
        }
        /// A register that already holds a lane of results.
        Lane(type x) : v(x)
        {
        }

        static Lane load(const T *p)
        {
            Lane r;
            r.v = reg::load(p);
            return r;
        }
        static void store(T *p, const Lane &x)
        {
            reg::store(p, x.v);
        }

        Lane &operator+=(const Lane &b)
        {
            v = reg::add(v, b.v);
            return *this;
        }
        Lane &operator-=(const Lane &b)
        {
            v = reg::sub(v, b.v);
            return *this;
        }

        friend Lane operator+(Lane a, const Lane &b)
        {
            return Lane(reg::add(a.v, b.v));
        }
        friend Lane operator-(Lane a, const Lane &b)
        {
            return Lane(reg::sub(a.v, b.v));
        }
        friend Lane operator*(Lane a, const Lane &b)
        {
            return Lane(reg::mul(a.v, b.v));
        }
        friend Lane operator/(Lane a, const Lane &b)
        {
            return Lane(reg::div(a.v, b.v));
        }

        friend Lane operator+(Lane a, T b)
        {
            return Lane(reg::add(a.v, reg::set1(b)));
        }
        friend Lane operator-(Lane a, T b)
        {
            return Lane(reg::sub(a.v, reg::set1(b)));
        }
        friend Lane operator*(Lane a, T b)
        {
            return Lane(reg::mul(a.v, reg::set1(b)));
        }
        friend Lane operator/(Lane a, T b)
        {
            return Lane(reg::div(a.v, reg::set1(b)));
        }

        friend Lane operator+(T a, Lane b)
        {
            return Lane(reg::add(reg::set1(a), b.v));
        }
        friend Lane operator-(T a, Lane b)
        {
            return Lane(reg::sub(reg::set1(a), b.v));
        }
        friend Lane operator*(T a, Lane b)
        {
            return Lane(reg::mul(reg::set1(a), b.v));
        }
        friend Lane operator/(T a, Lane b)
        {
            return Lane(reg::div(reg::set1(a), b.v));
        }
    };
#endif

    /// No subgrid model: the molecular relaxation rate is used everywhere.
    struct NoSgs
    {
        static constexpr SgsVariant variant = SgsVariant::None;

        template <int D>
        OPENCAL_HOST_DEV core::real_t compute_nu_t(const core::Tensor2<D, core::real_t> &) const
        {
            return core::real_t(0);
        }

        core::real_t coefficient() const
        {
            return core::real_t(0);
        }
    };

    template <typename Lattice = core::lattice::D3Q19, class MacroT = core::real_t,
              class PiT = core::real_t, class SgsModel = NoSgs>
    class MomentRelaxationKernel
    {
      public:
        static constexpr int dim = Lattice::D;
        static constexpr int Q = Lattice::Q;
        using lattice_t = Lattice;
        using layout = opencal::representation::moment::MomentLayout<dim>;
        using view_t = opencal::representation::moment::MomentView<dim, MacroT, PiT>;
        using real_t = core::real_t;
        using collision_t =
            core::ICollisionOperator<view_t, dynamics::MomentCollisionContext<dim, MacroT, PiT>>;

        /// Grid extents and which faces wrap.  A face that is not periodic is
        /// a prescribed boundary owned by the boundary layer.
        struct Grid
        {
            int nx{1}, ny{1}, nz{1};
            std::array<bool, 3> periodic{false, false, false};
            domain::BlockTransform transform{};

            core::Index num_nodes() const
            {
                return static_cast<core::Index>(nx) * ny * nz;
            }
        };

        MomentRelaxationKernel(Grid grid, core::span<const std::uint8_t> solid, real_t omega,
                               SgsModel sgs = {})
            : grid_(normalize_grid(grid)), solid_(solid), omega_(omega), sgs_(sgs),
              omega_eff_(grid_.num_nodes(), omega),
              pi_post_(grid_.num_nodes() * layout::n_pi, real_t(0)),
              padded_nx_(grid_.transform.nx + 2), padded_ny_(dim >= 2 ? grid_.transform.ny + 2 : 1),
              padded_nz_(dim >= 3 ? grid_.transform.nz + 2 : 1),
              padded_nodes_(static_cast<core::Index>(padded_nx_) *
                            static_cast<core::Index>(padded_ny_) *
                            static_cast<core::Index>(padded_nz_)),
              pidx_of_(grid_.num_nodes(), 0),
              solid_pad_(static_cast<std::size_t>(padded_nodes_), 0), bulk_(grid_.num_nodes(), 0),
              target_bits_((grid_.num_nodes() + 63) / 64, 0), collision_name_("BGK")
        {
            if (grid_.transform.nx <= 0 || grid_.transform.ny <= 0 || grid_.transform.nz <= 0)
                throw std::invalid_argument(
                    "MomentRelaxationKernel: grid extents must be positive");
            if (grid_.num_nodes() != solid_.size())
                throw std::invalid_argument(
                    "MomentRelaxationKernel: solid mask must have one entry per node");

            collision_ = dynamics::make_moment_collision<Lattice, MacroT, PiT, SgsModel,
                                                         !std::is_same_v<SgsModel, NoSgs>>(
                "BGK", omega, sgs_, solid_);

            build_topology();
        }

        // ── stage I ─────────────────────────────────────────────────────────

        /// Cache the relaxed Pi and the relaxation rate for every node.
        /// `executor` is a runtime policy; nullptr runs inline.
        ///
        /// When a body force is present the relaxed Pi also receives the Guo
        /// increment, so reconstructing with the post-collision velocity
        /// reproduces the distribution-space Guo update exactly.  A zero
        /// force leaves pi_post untouched and skips the extra pass.
        void stage_i_collide(const view_t &cur, BackendKind backend = BackendKind::CpuSerial)
        {
            using context_t = dynamics::MomentCollisionContext<dim, MacroT, PiT>;
            const context_t context{pi_post_.data(), pi_stride(),          omega_eff_.data(),
                                    backend,         material_properties_, material_ids_};
            core::ICollisionOperator<view_t, context_t> &op = *collision_;
            op.relax(cur, core::span<const core::Index>{}, context);

            if (!has_force_)
                return;
            const bool per_node_force = force_field_[0] != nullptr;

            auto add_force_increment = [&](core::Index n)
            {
                const real_t rho = cur.rho(n);
                if (!(rho > real_t(0)))
                    return;

                real_t local_force[dim];
                const real_t *force = body_force_.data();
                if (per_node_force)
                {
                    for (int d = 0; d < dim; ++d)
                        local_force[d] = force_field_[d][n];
                    force = local_force;
                }

                real_t u[dim];
                real_t u_phys[dim];
                real_t u_post[dim];
                for (int d = 0; d < dim; ++d)
                    u[d] = cur.u(n, d);
                rules::effective_velocity<Lattice>(rho, u, force, u_phys);
                rules::post_velocity<Lattice>(rho, u, force, u_post);

                real_t increment[layout::n_pi];
                rules::moment_pi_increment<Lattice>(rho, u, u_phys, u_post, force, omega_eff_[n],
                                                    increment);

                for (int c = 0; c < layout::n_pi; ++c)
                    pi_post_[pi_offset(n, c)] += increment[c];
            };

            backend::run_range(backend, 0, cur.num_nodes(), add_force_increment);
        }

        /// Replace the relaxation rule.  Must be called before the first step;
        /// the operator writes the same scratch buffers, so swapping it needs
        /// no other change.
        void set_collision(std::unique_ptr<collision_t> collision, std::string name = "custom")
        {
            if (!collision)
                throw std::invalid_argument(
                    "MomentRelaxationKernel: collision operator must not be null");
            collision_ = std::move(collision);
            collision_name_ = std::move(name);
        }

        const char *collision_name() const
        {
            return collision_name_.c_str();
        }

        /// Attach the per-material property table used to evaluate viscosity
        /// for each node; null keeps the constant molecular rate.
        void set_material_properties(const MaterialPropertyTable *material_properties,
                                     const std::int16_t *material_ids)
        {
            material_properties_ = material_properties;
            material_ids_ = material_ids;
        }

        /// Bytes of post-collision values retained between stage II calls.
        /// Reconstruction is tiled into a fixed-size scratch, so the kernel
        /// keeps no per-grid post-collision buffer.
        std::size_t post_cache_bytes() const
        {
            return 0;
        }

        /// Subgrid model identity and its configured constant.  The device
        /// engine reads these to instantiate the same model with the same
        /// coefficient instead of duplicating the configuration mapping.
        static constexpr SgsVariant sgs_variant()
        {
            return SgsModel::variant;
        }
        core::real_t sgs_coefficient() const
        {
            return sgs_.coefficient();
        }

        /// 2 keeps the classical second-order reconstruction; 3 adds the
        /// third-order Hermite term.  A single order is used for the whole
        /// grid, so the branch is uniform and cheap.
        void set_reconstruction_order(int order)
        {
            if (order != 2 && order != 3)
                throw std::invalid_argument(
                    "MomentRelaxationKernel: reconstruction order must be 2 or 3");
            reconstruction_order_ = order;
        }
        int reconstruction_order() const
        {
            return reconstruction_order_;
        }

        /// Wide gather on or off.  Both paths produce the same moments, so
        /// turning the lanes off is how a wide kernel is validated against the
        /// scalar node loop.
        void set_use_simd(bool enabled)
        {
            use_simd_ = enabled;
        }

        /// Replace the derived interior test with an explicit owned mask.
        /// A halo-padded block cannot infer the domain boundary from its local
        /// faces, so its builder marks the inner non-solid nodes that are not
        /// on a global non-periodic boundary.  The mask also decides which
        /// nodes take the bulk fast path, so it is applied before any step.
        void set_owned_mask(std::vector<std::uint8_t> mask)
        {
            if (mask.size() != static_cast<std::size_t>(grid_.num_nodes()))
                throw std::invalid_argument(
                    "MomentRelaxationKernel: owned mask must have one entry per node");
            owned_ = std::move(mask);
            recompute_bulk();
        }

        // ── stage II ────────────────────────────────────────────────────────

        /// Pull from fluid neighbours only.  Wall contributions are absent by
        /// construction; the cut-link wall pass adds them.
        ///
        /// The grid is walked in bricks.  A brick reconstructs the post-
        /// collision values of its source stencil into a fixed-size scratch,
        /// then immediately pulls its target nodes into the next state; the
        /// post values of a node are never stored for the whole grid, and the
        /// scratch stays cache resident independently of the grid size.
        /// `brick_phase` selects which bricks participate: 0 all (default),
        /// 1 bricks whose source stencil stays inside the block interior (no
        /// halo cells, safe before EndHalo), 2 the remaining boundary bricks.
        /// Splitting by brick rather than by node keeps every brick rebuilt at
        /// most once, so the overlap does not duplicate tile work.
        void stage_ii_gather(const view_t &cur, view_t &nxt, core::span<const core::Index> nodes,
                             BackendKind backend = BackendKind::CpuSerial, int brick_phase = 0)
        {
            if (nodes.empty())
                return;

            for (const core::Index idx : nodes)
                set_target_bit(idx);

            static thread_local std::array<real_t, tile_values> tile;

            const int nx = grid_.transform.nx;
            const int ny = grid_.transform.ny;
            const int nz = grid_.transform.nz;
            const int nbx = (nx + brick_x - 1) / brick_x;
            const int nby = (ny + brick_y - 1) / brick_y;
            const int nbz = (nz + brick_z - 1) / brick_z;
            const int brick_count = nbx * nby * nbz;

            auto body = [&](core::Index brick_index)
            {
                const int bx = static_cast<int>(brick_index % nbx);
                const int by = static_cast<int>((brick_index / nbx) % nby);
                const int bz = static_cast<int>(
                    brick_index / (static_cast<core::Index>(nbx) * static_cast<core::Index>(nby)));
                const int x0 = bx * brick_x;
                const int y0 = by * brick_y;
                const int z0 = bz * brick_z;
                const int x1 = std::min(x0 + brick_x, nx);
                const int y1 = std::min(y0 + brick_y, ny);
                const int z1 = std::min(z0 + brick_z, nz);

                if (brick_phase != 0)
                {
                    const int brick_begin[3] = {x0, y0, z0};
                    const int brick_end[3] = {x1, y1, z1};
                    bool local_brick = true;
                    for (int axis = 0; axis < dim; ++axis)
                    {
                        const int halo = grid_.transform.halo(axis);
                        if (halo == 0)
                            continue;
                        const int extent = grid_.transform.extent(axis);
                        if (brick_begin[axis] - 1 < halo || brick_end[axis] + 1 > extent - halo)
                        {
                            local_brick = false;
                            break;
                        }
                    }
                    if ((brick_phase == 1) != local_brick)
                        return;
                }

                bool has_target = false;
                for (int z = z0; z < z1 && !has_target; ++z)
                {
                    for (int y = y0; y < y1 && !has_target; ++y)
                    {
                        const core::Index row =
                            static_cast<core::Index>(nx) *
                            (static_cast<core::Index>(y) +
                             static_cast<core::Index>(ny) * static_cast<core::Index>(z));
                        for (int x = x0; x < x1; ++x)
                        {
                            if (target_bit(row + static_cast<core::Index>(x)))
                            {
                                has_target = true;
                                break;
                            }
                        }
                    }
                }
                if (!has_target)
                    return;

                rebuild_brick(cur, tile.data(), x0, y0, z0, x1, y1, z1);
                gather_brick(nxt, cur, tile.data(), x0, y0, z0, x1, y1, z1);
            };

            backend::run_range(backend, 0, brick_count, body);

            for (const core::Index idx : nodes)
                clear_target_bit(idx);
        }

        // ── queries ─────────────────────────────────────────────────────────

        /// Directly modified relaxation rate; equals the molecular rate when
        /// no subgrid model is selected.
        real_t effective_omega(core::Index n) const
        {
            return omega_eff_[n];
        }

        /// Relaxed Pi cached by the most recent stage I.  A neighbour rank
        /// needs this value to reconstruct the post-collision distribution on
        /// its ghost layer, so it is part of the halo payload.
        real_t post_pi(core::Index n, int c) const
        {
            return pi_post_[pi_offset(n, c)];
        }

        void set_post_pi(core::Index n, int c, real_t value)
        {
            pi_post_[pi_offset(n, c)] = value;
        }

        /// Overwrite the relaxed rate of a ghost node with its owner's value.
        void set_effective_omega(core::Index n, real_t value)
        {
            omega_eff_[n] = value;
        }

        /// Velocity written into the halo payload for one node.  With a
        /// per-node force field the receiver has no force value at ghost cells
        /// (only owned fluid cells carry it), so the post-collision velocity is
        /// sent and the receiver reconstructs with a zero ghost force; without
        /// a per-node force field the pre-collision velocity is already the
        /// input the receiver needs.
        real_t halo_velocity(const view_t &cur, core::Index n, int d) const
        {
            if (!has_force_ || force_field_[0] == nullptr)
                return cur.u(n, d);
            const real_t rho = cur.rho(n);
            if (!(rho > real_t(0)))
                return cur.u(n, d);
            real_t u[dim];
            real_t force[dim];
            real_t u_post[dim];
            for (int k = 0; k < dim; ++k)
            {
                u[k] = cur.u(n, k);
                force[k] = force_field_[k][n];
            }
            rules::post_velocity<Lattice>(rho, u, force, u_post);
            return u_post[d];
        }

        /// Uniform body force per node.  It enters the equilibrium as the
        /// post-collision velocity u + F/rho and the relaxed Pi as the Guo
        /// second-moment source, so one step adds F/rho to the physical
        /// velocity.  With a zero force both paths are skipped and the update
        /// is unchanged.
        void set_body_force(const std::array<real_t, dim> &force)
        {
            body_force_ = force;
            refresh_force_flag();
        }
        const std::array<real_t, dim> &body_force() const
        {
            return body_force_;
        }

        /// Per-node force field in component-major arrays of `grid.num_nodes()`
        /// entries.  It uses the same Guo convention as the uniform body force
        /// so both paths share one update rule.
        void set_force_field(const real_t *force_x, const real_t *force_y, const real_t *force_z)
        {
            force_field_[0] = force_x;
            force_field_[1] = force_y;
            force_field_[2] = force_z;
            refresh_force_flag();
        }
        bool has_force_field() const
        {
            return force_field_[0] != nullptr;
        }

        const Grid &grid() const
        {
            return grid_;
        }

        /// True when the node is owned by the gather.  Without an explicit
        /// mask this is the single-block rule: every node not on a prescribed
        /// (non-periodic) face is written by the kernel.  A halo-padded block
        /// supplies a mask because its local faces are halo cells, not the
        /// domain faces.
        bool owns_node(core::Index idx) const
        {
            if (!owned_.empty())
                return owned_[idx] != 0;
            core::Index rem = idx;
            for (int d = 0; d < dim; ++d)
            {
                const int extent = size(d);
                const int halo = grid_.transform.halo(d);
                const int p = static_cast<int>(rem % static_cast<core::Index>(extent));
                rem /= static_cast<core::Index>(extent);
                if (p < halo || p >= extent - halo)
                    return false;
                if (!grid_.transform.periodic(d))
                {
                    const int axis_origin =
                        d == 0 ? grid_.transform.origin_x
                               : (d == 1 ? grid_.transform.origin_y : grid_.transform.origin_z);
                    const int global_position = axis_origin + p - halo;
                    const int global_extent = grid_.transform.global_extent(d);
                    if (global_position == 0 || global_position == global_extent - 1)
                        return false;
                }
            }
            return true;
        }

        /// True when a memory node sits on a non-periodic global face.  Its
        /// cut links are omitted by the plan (the face is a prescribed
        /// boundary), so the gather closes missing and solid neighbours with
        /// half-way bounce-back instead of the wall pass.
        bool on_non_periodic_global_face(core::Index idx) const
        {
            const int nx = grid_.transform.nx;
            const int ny = grid_.transform.ny;
            const int pos[3] = {static_cast<int>(idx % static_cast<core::Index>(nx)),
                                static_cast<int>((idx / static_cast<core::Index>(nx)) %
                                                 static_cast<core::Index>(ny)),
                                static_cast<int>(idx / (static_cast<core::Index>(nx) *
                                                        static_cast<core::Index>(ny)))};
            const int origin[3] = {grid_.transform.origin_x, grid_.transform.origin_y,
                                   grid_.transform.origin_z};
            for (int axis = 0; axis < dim; ++axis)
            {
                if (grid_.transform.periodic(axis))
                    continue;
                const int global = origin[axis] + pos[axis] - grid_.transform.halo(axis);
                if (global == 0 || global == grid_.transform.global_extent(axis) - 1)
                    return true;
            }
            return false;
        }

        /// Explicit owned mask supplied by the builder; empty means the
        /// single-block rule in owns_node() applies.  Device backends read the
        /// same mask so their gather and wall kernels write the same node set
        /// as the host kernel.
        const std::vector<std::uint8_t> &owned_mask() const
        {
            return owned_;
        }

        /// Fluid nodes this kernel writes, in storage order.
        std::vector<core::Index> interior_nodes() const
        {
            std::vector<core::Index> nodes;
            for (core::Index n = 0; n < grid_.num_nodes(); ++n)
                if (!solid_[n] && owns_node(n))
                    nodes.push_back(n);
            return nodes;
        }

        /// Owned fluid nodes whose gather source stencil touches no ghost
        /// (halo) cell, so their gather may run while halo transfers are in
        /// flight.  An axis with halo == 0 has no ghost cells: sources either
        /// wrap inside the block or land on an unavailable face that
        /// contributes nothing.
        std::vector<core::Index> local_stencil_nodes() const
        {
            std::vector<core::Index> nodes;
            const int nx = grid_.transform.nx;
            const int ny = grid_.transform.ny;
            const int nz = grid_.transform.nz;
            const int extent[3] = {nx, ny, nz};
            const int halo[3] = {grid_.transform.halo_x, grid_.transform.halo_y,
                                 grid_.transform.halo_z};
            const core::Index nx_index = static_cast<core::Index>(nx);
            const core::Index ny_index = static_cast<core::Index>(ny);
            for (core::Index n = 0; n < grid_.num_nodes(); ++n)
            {
                if (solid_[n] || !owns_node(n))
                    continue;
                const int pos[3] = {static_cast<int>(n % nx_index),
                                    static_cast<int>((n / nx_index) % ny_index),
                                    static_cast<int>(n / (nx_index * ny_index))};
                bool local = true;
                for (int k = 0; k < Q && local; ++k)
                {
                    for (int axis = 0; axis < dim; ++axis)
                    {
                        if (halo[axis] == 0)
                            continue;
                        const int source = pos[axis] - Lattice::c_at(k, axis);
                        if (source < halo[axis] || source >= extent[axis] - halo[axis])
                        {
                            local = false;
                            break;
                        }
                    }
                }
                if (local)
                    nodes.push_back(n);
            }
            return nodes;
        }

      private:
        static constexpr bool sgs_enabled = !std::is_same_v<SgsModel, NoSgs>;

        /// Target brick and its one-cell source border on every active axis.
        /// The scratch size depends only on the lattice, not on the grid.
        static constexpr int brick_x = 32;
        static constexpr int brick_y = dim >= 2 ? 8 : 1;
        static constexpr int brick_z = dim >= 3 ? 4 : 1;
        static constexpr int tile_nx = brick_x + 2;
        static constexpr int tile_ny = dim >= 2 ? brick_y + 2 : 1;
        static constexpr int tile_nz = dim >= 3 ? brick_z + 2 : 1;
        static constexpr std::size_t tile_nodes = static_cast<std::size_t>(tile_nx) *
                                                  static_cast<std::size_t>(tile_ny) *
                                                  static_cast<std::size_t>(tile_nz);
        static constexpr std::size_t tile_values = tile_nodes * static_cast<std::size_t>(Q);

        static int wrap_axis(int v, int n)
        {
            return (v < 0) ? v + n : ((v >= n) ? v - n : v);
        }

        /// Offset from a brick cell to the source it pulls from along I,
        /// in the local scratch layout.  The sign matches dir_offset().
        template <int I> OPENCAL_FORCEINLINE static int tile_dir_offset()
        {
            int o = Lattice::c_at(I, 0);
            if constexpr (dim >= 2)
                o += Lattice::c_at(I, 1) * tile_nx;
            if constexpr (dim >= 3)
                o += Lattice::c_at(I, 2) * tile_nx * tile_ny;
            return -o;
        }

        static Grid normalize_grid(Grid grid)
        {
            domain::BlockTransform &transform = grid.transform;
            const bool has_transform_extents =
                transform.nx > 0 || transform.ny > 0 || transform.nz > 0;
            if (has_transform_extents)
            {
                if (transform.nx <= 0 || transform.ny <= 0 || transform.nz <= 0)
                    throw std::invalid_argument(
                        "MomentRelaxationKernel: block transform extents are incomplete");
                if (transform.global_nx <= 0 || transform.global_ny <= 0 ||
                    transform.global_nz <= 0)
                    throw std::invalid_argument(
                        "MomentRelaxationKernel: block transform global extents are incomplete");
                if (transform.halo_x < 0 || transform.halo_y < 0 || transform.halo_z < 0)
                    throw std::invalid_argument(
                        "MomentRelaxationKernel: block transform halo must be non-negative");
                for (int axis = 0; axis < 3; ++axis)
                {
                    const int extent = transform.extent(axis);
                    const int halo = transform.halo(axis);
                    if (extent <= 2 * halo)
                        throw std::invalid_argument(
                            "MomentRelaxationKernel: block transform has no inner cells on axis " +
                            std::to_string(axis));
                }
                if (grid.nx != transform.nx || grid.ny != transform.ny || grid.nz != transform.nz)
                    throw std::invalid_argument(
                        "MomentRelaxationKernel: grid extents disagree with the block transform");
                grid.nx = transform.nx;
                grid.ny = transform.ny;
                grid.nz = transform.nz;
                grid.periodic = {transform.wraps_within_block(0), transform.wraps_within_block(1),
                                 transform.wraps_within_block(2)};
            }
            else
            {
                if (grid.nx <= 0 || grid.ny <= 0 || grid.nz <= 0)
                    throw std::invalid_argument(
                        "MomentRelaxationKernel: grid extents must be positive");
                transform.nx = grid.nx;
                transform.ny = grid.ny;
                transform.nz = grid.nz;
                transform.origin_x = 0;
                transform.origin_y = 0;
                transform.origin_z = 0;
                transform.halo_x = 0;
                transform.halo_y = 0;
                transform.halo_z = 0;
                transform.global_nx = grid.nx;
                transform.global_ny = grid.ny;
                transform.global_nz = grid.nz;
                transform.periodic_mask = static_cast<std::uint8_t>((grid.periodic[0] ? 1u : 0u) |
                                                                    (grid.periodic[1] ? 2u : 0u) |
                                                                    (grid.periodic[2] ? 4u : 0u));
            }
            return grid;
        }

        bool is_periodic(int axis) const noexcept
        {
            return grid_.transform.wraps_within_block(axis);
        }

        int size(int d) const
        {
            return d == 0 ? grid_.transform.nx : (d == 1 ? grid_.transform.ny : grid_.transform.nz);
        }

        /// Distance between two components in the relaxed Pi scratch.
        ///
        /// The scratch is component major: growing x moves through a component
        /// and a batch of neighbouring cells is one contiguous slice, which is
        /// what lets the gather load a whole lane of Pi with one vector read
        /// instead of one strided read per cell.
        core::Index pi_stride() const
        {
            return grid_.num_nodes();
        }

        /// Position of component c of node n in the relaxed Pi scratch.
        core::Index pi_offset(core::Index n, int c) const
        {
            return static_cast<core::Index>(c) * pi_stride() + n;
        }

        /// Direction-independent inputs of the reconstruction at one node.
        ///
        /// Density, the post-collision velocity and its square, the relaxed Pi
        /// and the third-order tensor all depend on the node alone; only the
        /// projection onto the lattice direction changes from one direction to
        /// the next.  Rebuilding a node as a whole therefore computes them
        /// once instead of once per direction.
        ///
        /// `S` is real_t for a single node and a lane of real_t for a batch, so
        /// the reductions below are written once and serve both.
        template <class S> using Terms = moment_math::MomentTerms<dim, S>;

        /// A non-positive density carries no third-order term.  Only bulk fluid
        /// cells are batched, and those have positive density by construction,
        /// so the test is decided once for a whole lane.
        static bool positive(real_t v)
        {
            return v > real_t(0);
        }
#if defined(__AVX2__)
        static bool positive(const Lane<real_t> &)
        {
            return true;
        }
#endif

        /// Reduce rho, the post-collision velocity and the relaxed Pi into the
        /// terms the direction loop reads.
        template <class S>
        Terms<S> make_terms(S rho, const S (&u)[dim], const S (&pi)[layout::n_pi]) const
        {
            return moment_math::make_moment_terms<dim, S>(
                rho, u, pi, reconstruction_order_ >= 3 && positive(rho));
        }

        /// Read the terms of one node.  The velocity the equilibrium uses is
        /// the one carried by the post-collision distribution, u + F/rho; the
        /// Guo source of the second moment is already part of pi_post, so the
        /// force is not applied a second time here.
        Terms<real_t> node_terms(const view_t &cur, core::Index n) const
        {
            const real_t rho = cur.rho(n);
            real_t u[dim]{};
            for (int d = 0; d < dim; ++d)
                u[d] = cur.u(n, d);

            if (has_force_ && rho > real_t(0))
            {
                if (force_field_[0] != nullptr)
                {
                    real_t local_force[dim];
                    for (int d = 0; d < dim; ++d)
                        local_force[d] = force_field_[d][n];
                    rules::post_velocity<Lattice>(rho, u, local_force, u);
                }
                else
                {
                    rules::post_velocity<Lattice>(rho, u, body_force_.data(), u);
                }
            }

            real_t pi[layout::n_pi]{};
            for (int c = 0; c < layout::n_pi; ++c)
                pi[c] = pi_post_[pi_offset(n, c)];

            return make_terms<real_t>(rho, u, pi);
        }

        /// Post-collision value along direction I, with c and w folded to
        /// constants by the lattice.
        template <int I, class S> OPENCAL_FORCEINLINE S post_value(const Terms<S> &t) const
        {
            constexpr real_t w = static_cast<real_t>(Lattice::w_at(I));
            constexpr real_t c0 = static_cast<real_t>(Lattice::c_at(I, 0));
            constexpr real_t c1 = dim >= 2 ? static_cast<real_t>(Lattice::c_at(I, 1)) : real_t(0);
            constexpr real_t c2 = dim >= 3 ? static_cast<real_t>(Lattice::c_at(I, 2)) : real_t(0);

            S feq{};
            S neq{};
            moment_math::post_value_parts<Lattice>(t, I, c0, c1, c2, w, feq, neq);
            return feq + neq;
        }

        /// Padded index of a padded-grid cell.  Padded 0 and padded_*_ - 1 are
        /// ghosts; inactive axes have extent one and no ghost.
        core::Index padded_index(int px, int py, int pz) const
        {
            return static_cast<core::Index>(px) +
                   static_cast<core::Index>(py) * static_cast<core::Index>(padded_nx_) +
                   static_cast<core::Index>(pz) * static_cast<core::Index>(padded_nx_) *
                       static_cast<core::Index>(padded_ny_);
        }

        /// Offset from a node to the cell it pulls from along direction k,
        /// i.e. -c_k in padded units.  The gather always reads pos - c, so the
        /// sign lives here once instead of at every call site.
        OPENCAL_FORCEINLINE core::Index dir_offset(int k) const
        {
            core::Index o = static_cast<core::Index>(Lattice::c_at(k, 0));
            if constexpr (dim >= 2)
                o += static_cast<core::Index>(Lattice::c_at(k, 1)) *
                     static_cast<core::Index>(padded_nx_);
            if constexpr (dim >= 3)
                o += static_cast<core::Index>(Lattice::c_at(k, 2)) *
                     static_cast<core::Index>(padded_nx_) * static_cast<core::Index>(padded_ny_);
            return -o;
        }

        /// Offset of direction I on the padded grid.
        template <int I> OPENCAL_FORCEINLINE core::Index dir_offset() const
        {
            core::Index o = static_cast<core::Index>(Lattice::c_at(I, 0));
            if constexpr (dim >= 2)
                o += static_cast<core::Index>(Lattice::c_at(I, 1)) *
                     static_cast<core::Index>(padded_nx_);
            if constexpr (dim >= 3)
                o += static_cast<core::Index>(Lattice::c_at(I, 2)) *
                     static_cast<core::Index>(padded_nx_) * static_cast<core::Index>(padded_ny_);
            return -o;
        }

        /// Classify the geometry once: padded index of every node, which padded
        /// cells carry no data, which ghost cells mirror a periodic face, and
        /// which nodes are bulk.
        ///
        /// Doing this at construction keeps both the index arithmetic and the
        /// periodic bookkeeping out of the step: the gather only adds an offset.
        void build_topology()
        {
            const int nx = grid_.transform.nx;
            const int ny = grid_.transform.ny;
            const int nz = grid_.transform.nz;
            const core::Index n_nodes = grid_.num_nodes();

            for (core::Index i = 0; i < n_nodes; ++i)
            {
                const int x = static_cast<int>(i % nx);
                const int y = static_cast<int>((i / nx) % ny);
                const int z = static_cast<int>(
                    i / (static_cast<core::Index>(nx) * static_cast<core::Index>(ny)));
                const core::Index p =
                    padded_index(x + 1, dim >= 2 ? y + 1 : 0, dim >= 3 ? z + 1 : 0);
                pidx_of_[i] = p;
                solid_pad_[static_cast<std::size_t>(p)] = solid_[i];
            }

            // Ghost layer.  A periodic face mirrors the opposite face; any other
            // ghost is marked unavailable, which is what a face that does not
            // wrap used to express with a per-direction range test.
            const auto wrap = [](int v, int n) { return (v < 0) ? v + n : ((v >= n) ? v - n : v); };
            for (int pz = 0; pz < padded_nz_; ++pz)
            {
                for (int py = 0; py < padded_ny_; ++py)
                {
                    for (int px = 0; px < padded_nx_; ++px)
                    {
                        const int x = px - 1;
                        const int y = dim >= 2 ? py - 1 : 0;
                        const int z = dim >= 3 ? pz - 1 : 0;
                        const bool inside =
                            x >= 0 && x < nx && y >= 0 && y < ny && z >= 0 && z < nz;
                        if (inside)
                            continue;

                        const std::size_t p = static_cast<std::size_t>(padded_index(px, py, pz));
                        bool available = true;
                        int sx = x;
                        int sy = y;
                        int sz = z;
                        if (x < 0 || x >= nx)
                        {
                            if (!is_periodic(0))
                                available = false;
                            else
                                sx = wrap(x, nx);
                        }
                        if (dim >= 2 && (y < 0 || y >= ny))
                        {
                            if (!is_periodic(1))
                                available = false;
                            else
                                sy = wrap(y, ny);
                        }
                        if (dim >= 3 && (z < 0 || z >= nz))
                        {
                            if (!is_periodic(2))
                                available = false;
                            else
                                sz = wrap(z, nz);
                        }
                        if (!available)
                        {
                            // 2 marks a missing physical-face neighbour: the
                            // gather closes it with half-way bounce-back
                            // instead of a cut link (there is no wall cell in
                            // memory on a single-block non-periodic face).
                            solid_pad_[p] = 2;
                            continue;
                        }

                        const core::Index s =
                            static_cast<core::Index>(sx) +
                            static_cast<core::Index>(sy) * static_cast<core::Index>(nx) +
                            static_cast<core::Index>(sz) * static_cast<core::Index>(nx) *
                                static_cast<core::Index>(ny);
                        solid_pad_[p] = solid_[s];
                    }
                }
            }

            // A node is bulk when every one of its Q padded neighbours is an
            // available fluid cell, so the gather can skip the mask entirely.
            recompute_bulk();
        }

        /// Classify which owned fluid nodes can skip the neighbour mask.  It
        /// depends on the owned set, so it is recomputed whenever a mask is
        /// installed.
        void recompute_bulk()
        {
            const core::Index n_nodes = grid_.num_nodes();
            for (core::Index i = 0; i < n_nodes; ++i)
            {
                if (solid_[i] || !owns_node(i))
                {
                    bulk_[i] = 0;
                    continue;
                }
                const core::Index p = pidx_of_[i];
                bool all = true;
                for (int k = 0; k < Q && all; ++k)
                    all = solid_pad_[static_cast<std::size_t>(p + dir_offset(k))] == 0;
                bulk_[i] = all ? 1 : 0;
            }
        }

        /// Lane batches write the output rows directly, so the stored element
        /// must already be compute precision and the build must provide a wide
        /// kernel; otherwise every node takes the scalar path.
        static constexpr bool vector_ok =
#if defined(__AVX2__)
            std::is_same_v<MacroT, real_t> && std::is_same_v<PiT, real_t>;
#else
            false;
#endif

        /// Pull one node from the brick scratch.  This is both the reference
        /// the lanes are checked against and the path for every node that is
        /// not inside a bulk run.
        void gather_node_tile(view_t &nxt, const view_t &cur, core::Index idx, const real_t *tile,
                              std::size_t center_local) const
        {
            if (solid_[idx])
                return;

            const std::size_t p = static_cast<std::size_t>(pidx_of_[idx]);

            real_t sum_rho = real_t(0);
            std::array<real_t, dim> sum_u{};
            std::array<std::array<real_t, dim>, dim> sum_m{};

            const auto add = [&](const real_t f, const real_t r0, const real_t r1, const real_t r2)
            {
                sum_rho += f;
                sum_u[0] += f * r0;
                sum_m[0][0] += f * r0 * r0;
                if constexpr (dim >= 2)
                {
                    sum_u[1] += f * r1;
                    sum_m[0][1] += f * r0 * r1;
                    sum_m[1][1] += f * r1 * r1;
                }
                if constexpr (dim >= 3)
                {
                    sum_u[2] += f * r2;
                    sum_m[0][2] += f * r0 * r2;
                    sum_m[1][2] += f * r1 * r2;
                    sum_m[2][2] += f * r2 * r2;
                }
            };

            bool have_terms = false;
            const bool face_node = !bulk_[idx] && on_non_periodic_global_face(idx);
            Terms<real_t> bounce_terms{};
            core::static_for<static_cast<std::size_t>(Q)>(
                [&](auto ic)
                {
                    constexpr int I = static_cast<int>(decltype(ic)::value);
                    const std::size_t source_index = p + static_cast<std::size_t>(dir_offset<I>());
                    if (!bulk_[idx])
                    {
                        const std::uint8_t mask = solid_pad_[source_index];
                        if (mask == 1 && !face_node)
                            return; // solid wall: the cut-link pass adds it
                        if (mask != 0)
                        {
                            // Missing physical-face neighbour: half-way
                            // bounce-back, the same closure the PDF streaming
                            // pass and the cut-link q=0.5 wall use.
                            if (!have_terms)
                            {
                                bounce_terms = node_terms(cur, idx);
                                have_terms = true;
                            }
                            const int opposite = Lattice::opp_at(I);
                            real_t feq = real_t(0);
                            real_t neq = real_t(0);
                            moment_math::post_value_parts<Lattice>(
                                bounce_terms, opposite,
                                static_cast<real_t>(Lattice::c_at(opposite, 0)),
                                static_cast<real_t>(dim >= 2 ? Lattice::c_at(opposite, 1) : 0),
                                static_cast<real_t>(dim >= 3 ? Lattice::c_at(opposite, 2) : 0),
                                static_cast<real_t>(Lattice::w_at(opposite)), feq, neq);
                            add(feq + neq, static_cast<real_t>(Lattice::c_at(I, 0)),
                                static_cast<real_t>(dim >= 2 ? Lattice::c_at(I, 1) : 0),
                                static_cast<real_t>(dim >= 3 ? Lattice::c_at(I, 2) : 0));
                            return;
                        }
                    }
                    const std::size_t source_local = static_cast<std::size_t>(
                        static_cast<std::ptrdiff_t>(center_local) + tile_dir_offset<I>());
                    const real_t f = tile[static_cast<std::size_t>(I) * tile_nodes + source_local];
                    add(f, static_cast<real_t>(Lattice::c_at(I, 0)),
                        static_cast<real_t>(dim >= 2 ? Lattice::c_at(I, 1) : 0),
                        static_cast<real_t>(dim >= 3 ? Lattice::c_at(I, 2) : 0));
                });

            const real_t rho = sum_rho;
            const real_t cs2 = Lattice::cs_sq;

            std::array<real_t, dim> u{};
            for (int a = 0; a < dim; ++a)
                u[a] = sum_u[a] / rho;

            nxt.set_rho(idx, rho);
            for (int a = 0; a < dim; ++a)
                nxt.set_u(idx, a, u[a]);
            for (int a = 0; a < dim; ++a)
                for (int b = a; b < dim; ++b)
                    nxt.set_pi(idx, a, b,
                               sum_m[a][b] -
                                   rho * (cs2 * (a == b ? real_t(1) : real_t(0)) + u[a] * u[b]));
        }

        /// Gather `len` cells starting at node `first`, all of them bulk and
        /// consecutive along x, reading the post-collision values from the
        /// brick scratch.
        void gather_run_tile(view_t &nxt, const view_t &cur, core::Index first, std::size_t len,
                             const real_t *tile, std::size_t center_local) const
        {
            constexpr real_t cs2 = static_cast<real_t>(Lattice::cs_sq);
            std::size_t t = 0;
#if defined(__AVX2__)
            if constexpr (vector_ok)
            {
                using reg = SimdRegister<real_t>;
                using V = typename reg::type;
                constexpr int W = reg::width;

                if (use_simd_ && len >= static_cast<std::size_t>(W))
                {
                    real_t *rho_out = nxt.mutable_component_data(0) + first;
                    real_t *u_out[dim];
                    for (int a = 0; a < dim; ++a)
                        u_out[a] = nxt.mutable_component_data(1 + a) + first;
                    real_t *pi_out[layout::n_pi];
                    for (int c = 0; c < layout::n_pi; ++c)
                        pi_out[c] = nxt.mutable_component_data(layout::n_macro + c) + first;

                    const auto pi_term =
                        [&](const V &m, const V &rho, const V &ua, const V &ub, real_t cs2_term)
                    {
                        // Same shape as the scalar body, so a lane reproduces
                        // it bit for bit.
                        return reg::sub(
                            m, reg::mul(rho, reg::add(reg::set1(cs2_term), reg::mul(ua, ub))));
                    };

                    for (; t + W <= len; t += W)
                    {
                        const std::ptrdiff_t base = static_cast<std::ptrdiff_t>(center_local + t);

                        // Only the upper triangle is ever read back, so the
                        // mirror terms the scalar body accumulates are dropped.
                        V sr = reg::zero();
                        V su[3] = {reg::zero(), reg::zero(), reg::zero()};
                        V sm[3][3] = {{reg::zero(), reg::zero(), reg::zero()},
                                      {reg::zero(), reg::zero(), reg::zero()},
                                      {reg::zero(), reg::zero(), reg::zero()}};

                        core::static_for<static_cast<std::size_t>(Q)>(
                            [&](auto ic)
                            {
                                constexpr int I = static_cast<int>(decltype(ic)::value);
                                constexpr int c0 = Lattice::c_at(I, 0);
                                constexpr int c1 = dim >= 2 ? Lattice::c_at(I, 1) : 0;
                                constexpr int c2 = dim >= 3 ? Lattice::c_at(I, 2) : 0;

                                const V f = reg::load(tile +
                                                      static_cast<std::ptrdiff_t>(I) *
                                                          static_cast<std::ptrdiff_t>(tile_nodes) +
                                                      base + tile_dir_offset<I>());

                                sr = reg::add(sr, f);
                                reg::template axpy<c0>(su[0], f);
                                if constexpr (dim >= 2)
                                    reg::template axpy<c1>(su[1], f);
                                if constexpr (dim >= 3)
                                    reg::template axpy<c2>(su[2], f);

                                reg::template axpy<c0 * c0>(sm[0][0], f);
                                if constexpr (dim >= 2)
                                {
                                    reg::template axpy<c0 * c1>(sm[0][1], f);
                                    reg::template axpy<c1 * c1>(sm[1][1], f);
                                }
                                if constexpr (dim >= 3)
                                {
                                    reg::template axpy<c0 * c2>(sm[0][2], f);
                                    reg::template axpy<c1 * c2>(sm[1][2], f);
                                    reg::template axpy<c2 * c2>(sm[2][2], f);
                                }
                            });

                        const V rho = sr;
                        V u[3];
                        u[0] = reg::div(su[0], rho);
                        if constexpr (dim >= 2)
                            u[1] = reg::div(su[1], rho);
                        if constexpr (dim >= 3)
                            u[2] = reg::div(su[2], rho);

                        reg::store(rho_out + t, rho);
                        reg::store(u_out[0] + t, u[0]);
                        if constexpr (dim >= 2)
                            reg::store(u_out[1] + t, u[1]);
                        if constexpr (dim >= 3)
                            reg::store(u_out[2] + t, u[2]);

                        reg::store(pi_out[layout::pi_index(0, 0)] + t,
                                   pi_term(sm[0][0], rho, u[0], u[0], cs2));
                        if constexpr (dim >= 2)
                        {
                            reg::store(pi_out[layout::pi_index(0, 1)] + t,
                                       pi_term(sm[0][1], rho, u[0], u[1], real_t(0)));
                            reg::store(pi_out[layout::pi_index(1, 1)] + t,
                                       pi_term(sm[1][1], rho, u[1], u[1], cs2));
                        }
                        if constexpr (dim >= 3)
                        {
                            reg::store(pi_out[layout::pi_index(0, 2)] + t,
                                       pi_term(sm[0][2], rho, u[0], u[2], real_t(0)));
                            reg::store(pi_out[layout::pi_index(1, 2)] + t,
                                       pi_term(sm[1][2], rho, u[1], u[2], real_t(0)));
                            reg::store(pi_out[layout::pi_index(2, 2)] + t,
                                       pi_term(sm[2][2], rho, u[2], u[2], cs2));
                        }
                    }
                }
            }
#endif
            for (; t < len; ++t)
                gather_node_tile(nxt, cur, first + static_cast<core::Index>(t), tile,
                                 center_local + t);
        }

        /// Pull every target node of one brick from its scratch.  Targets are
        /// marked by stage_ii_gather; maximal ascending bulk runs take the wide
        /// path, the rest fall back to the scalar node body.
        void gather_brick(view_t &nxt, const view_t &cur, const real_t *tile, int x0, int y0,
                          int z0, int x1, int y1, int z1) const
        {
            const int nx = grid_.transform.nx;
            const int ny = grid_.transform.ny;
            for (int z = z0; z < z1; ++z)
            {
                for (int y = y0; y < y1; ++y)
                {
                    const core::Index row =
                        static_cast<core::Index>(nx) *
                        (static_cast<core::Index>(y) +
                         static_cast<core::Index>(ny) * static_cast<core::Index>(z));
                    const int ly = y - y0 + 1;
                    const int lz = dim >= 3 ? z - z0 + 1 : 0;
                    const std::size_t row_local =
                        static_cast<std::size_t>(tile_nx * (ly + tile_ny * lz));
                    int x = x0;
                    while (x < x1)
                    {
                        const core::Index idx = row + static_cast<core::Index>(x);
                        if (!target_bit(idx) || solid_[idx])
                        {
                            ++x;
                            continue;
                        }
                        if (!bulk_[idx])
                        {
                            gather_node_tile(nxt, cur, idx, tile,
                                             row_local + static_cast<std::size_t>(x - x0 + 1));
                            ++x;
                            continue;
                        }
                        int j = x + 1;
                        while (j < x1 && target_bit(row + static_cast<core::Index>(j)) &&
                               bulk_[row + static_cast<core::Index>(j)])
                            ++j;
                        gather_run_tile(nxt, cur, row + static_cast<core::Index>(x),
                                        static_cast<std::size_t>(j - x), tile,
                                        row_local + static_cast<std::size_t>(x - x0 + 1));
                        x = j;
                    }
                }
            }
        }

        /// Rebuild one source cell into the brick scratch, only along the
        /// directions whose target lies in the brick.
        void rebuild_brick_cell(const view_t &cur, real_t *tile, core::Index node,
                                std::size_t local_index, const bool *yz_ok) const
        {
            if (solid_[node])
                return;
            const auto terms = node_terms(cur, node);
            core::static_for<static_cast<std::size_t>(Q)>(
                [&](auto ic)
                {
                    constexpr int I = static_cast<int>(decltype(ic)::value);
                    if (yz_ok[I])
                        tile[static_cast<std::size_t>(I) * tile_nodes + local_index] =
                            post_value<I>(terms);
                });
        }

        /// Rebuild a run of non-solid cells consecutive along x into the brick
        /// scratch.  Terms of one cell do not depend on its neighbour, so a lane
        /// of cells carries the reconstruction and writes one slice per active
        /// direction.
        void rebuild_brick_range(const view_t &cur, real_t *tile, core::Index grid_first,
                                 std::size_t local_first, std::size_t len, const bool *yz_ok) const
        {
            std::size_t t = 0;
#if defined(__AVX2__)
            if constexpr (vector_ok)
            {
                using lane_t = Lane<real_t>;
                constexpr int W = lane_t::width;

                // A lane reads the same scalars through unit-stride loads and
                // writes the moment rows the same way.  A body force would have
                // to be masked lane by lane, so that case stays scalar.
                if (use_simd_ && !has_force_ && len >= static_cast<std::size_t>(W))
                {
                    const real_t *rho_in = cur.component_data(0) + grid_first;
                    const real_t *u_in[dim];
                    for (int d = 0; d < dim; ++d)
                        u_in[d] = cur.component_data(1 + d) + grid_first;

                    for (; t + W <= len; t += W)
                    {
                        lane_t ur[dim];
                        for (int d = 0; d < dim; ++d)
                            ur[d] = lane_t::load(u_in[d] + t);

                        // Pi is component major, so every component of the
                        // batch is one unit-stride vector load.
                        const real_t *pi_base = pi_post_.data() + grid_first + t;
                        lane_t pr[layout::n_pi];
                        for (int c = 0; c < layout::n_pi; ++c)
                            pr[c] =
                                lane_t::load(pi_base + static_cast<std::size_t>(c) * pi_stride());

                        const auto terms = make_terms<lane_t>(lane_t::load(rho_in + t), ur, pr);

                        core::static_for<static_cast<std::size_t>(Q)>(
                            [&](auto ic)
                            {
                                constexpr int I = static_cast<int>(decltype(ic)::value);
                                if (yz_ok[I])
                                    lane_t::store(tile + static_cast<std::size_t>(I) * tile_nodes +
                                                      local_first + t,
                                                  post_value<I>(terms));
                            });
                    }
                }
            }
#endif
            for (; t < len; ++t)
            {
                const auto terms = node_terms(cur, grid_first + static_cast<core::Index>(t));
                core::static_for<static_cast<std::size_t>(Q)>(
                    [&](auto ic)
                    {
                        constexpr int I = static_cast<int>(decltype(ic)::value);
                        if (yz_ok[I])
                            tile[static_cast<std::size_t>(I) * tile_nodes + local_first + t] =
                                post_value<I>(terms);
                    });
            }
        }

        /// Rebuild one brick row's non-solid runs into the scratch.  The row
        /// lies inside the grid; wrapped x borders are rebuilt separately.
        void rebuild_brick_row(const view_t &cur, real_t *tile, core::Index row_base, int row_local,
                               int x_begin, int x_end, int x0, const bool *yz_ok) const
        {
            int x = x_begin;
            while (x < x_end)
            {
                if (solid_[row_base + static_cast<core::Index>(x)])
                {
                    ++x;
                    continue;
                }
                const int run_begin = x;
                while (x < x_end && !solid_[row_base + static_cast<core::Index>(x)])
                    ++x;
                const std::size_t local_first =
                    static_cast<std::size_t>(row_local + (run_begin - x0 + 1));
                rebuild_brick_range(cur, tile, row_base + static_cast<core::Index>(run_begin),
                                    local_first, static_cast<std::size_t>(x - run_begin), yz_ok);
            }
        }

        /// Rebuild the source stencil of one brick into its fixed scratch.
        /// Only directions whose target lies in the brick are evaluated, so a
        /// source shared by two bricks is reconstructed once per direction that
        /// consumes it; periodic ghosts wrap to their mirrored cell.
        void rebuild_brick(const view_t &cur, real_t *tile, int x0, int y0, int z0, int x1, int y1,
                           int z1) const
        {
            const int nx = grid_.transform.nx;
            const int ny = grid_.transform.ny;
            const int nz = grid_.transform.nz;
            const int cw = x1 - x0;
            const int y_begin = y0 - 1;
            const int y_end = y1 + 1;
            const int z_begin = dim >= 3 ? z0 - 1 : 0;
            const int z_end = dim >= 3 ? z1 + 1 : 1;

            for (int grid_z = z_begin; grid_z < z_end; ++grid_z)
            {
                int sz = 0;
                if constexpr (dim >= 3)
                {
                    sz = grid_z;
                    if (grid_z < 0 || grid_z >= nz)
                    {
                        if (!is_periodic(2))
                            continue;
                        sz = wrap_axis(grid_z, nz);
                    }
                }
                for (int grid_y = y_begin; grid_y < y_end; ++grid_y)
                {
                    int sy = grid_y;
                    if constexpr (dim >= 2)
                    {
                        if (grid_y < 0 || grid_y >= ny)
                        {
                            if (!is_periodic(1))
                                continue;
                            sy = wrap_axis(grid_y, ny);
                        }
                    }
                    else
                        sy = 0;

                    bool yz_ok[Q]{};
                    core::static_for<static_cast<std::size_t>(Q)>(
                        [&](auto ic)
                        {
                            constexpr int I = static_cast<int>(decltype(ic)::value);
                            bool ok = true;
                            if constexpr (dim >= 2)
                            {
                                constexpr int offset_y = Lattice::c_at(I, 1);
                                const int target_y = grid_y + offset_y;
                                ok = ok && target_y >= y0 && target_y < y1;
                            }
                            if constexpr (dim >= 3)
                            {
                                constexpr int offset_z = Lattice::c_at(I, 2);
                                const int target_z = grid_z + offset_z;
                                ok = ok && target_z >= z0 && target_z < z1;
                            }
                            yz_ok[I] = ok;
                        });

                    const int ly = grid_y - y0 + 1;
                    const int lz = dim >= 3 ? grid_z - z0 + 1 : 0;
                    const int row_local = tile_nx * (ly + tile_ny * lz);
                    const core::Index row_base =
                        static_cast<core::Index>(nx) *
                        (static_cast<core::Index>(sy) +
                         static_cast<core::Index>(ny) * static_cast<core::Index>(sz));

                    const int inside_begin = std::max(x0 - 1, 0);
                    const int inside_end = std::min(x1 + 1, nx);
                    if (inside_begin < inside_end)
                        rebuild_brick_row(cur, tile, row_base, row_local, inside_begin, inside_end,
                                          x0, yz_ok);
                    if (x0 == 0 && is_periodic(0))
                    {
                        const int sx = wrap_axis(-1, nx);
                        rebuild_brick_cell(cur, tile, row_base + static_cast<core::Index>(sx),
                                           static_cast<std::size_t>(row_local), yz_ok);
                    }
                    if (x1 == nx && is_periodic(0))
                    {
                        const int sx = wrap_axis(nx, nx);
                        rebuild_brick_cell(cur, tile, row_base + static_cast<core::Index>(sx),
                                           static_cast<std::size_t>(row_local + cw + 1), yz_ok);
                    }
                }
            }
        }

      public:
        /// Equilibrium and non-equilibrium parts of the post-collision value
        /// along direction i at node n.  Keeping them separate is what lets
        /// the wall force be reported as a pressure and a viscous part: the
        /// equilibrium contribution carries the pressure, the relaxed Pi the
        /// viscous stress.
        ///
        /// This single-direction entry rebuilds the node terms on every call,
        /// which suits the cut-link wall pass: it visits cut links, not the
        /// whole grid.  The gather uses the brick scratch instead.
        OPENCAL_FORCEINLINE void post_parts(const view_t &cur, core::Index n, int i,
                                            real_t &feq_out, real_t &neq_out) const
        {
            const auto t = node_terms(cur, n);
            const real_t w = Lattice::w_at(i);
            const real_t c0 = static_cast<real_t>(Lattice::c_at(i, 0));
            const real_t c1 = dim >= 2 ? static_cast<real_t>(Lattice::c_at(i, 1)) : real_t(0);
            const real_t c2 = dim >= 3 ? static_cast<real_t>(Lattice::c_at(i, 2)) : real_t(0);

            moment_math::post_value_parts<Lattice>(t, i, c0, c1, c2, w, feq_out, neq_out);
        }

        /// Post-collision value along direction i at node n, rebuilt from the
        /// equilibrium plus the relaxed Pi cached by stage I.
        OPENCAL_FORCEINLINE real_t reconstruct_post(const view_t &cur, core::Index n, int i) const
        {
            real_t feq = real_t(0);
            real_t neq = real_t(0);
            post_parts(cur, n, i, feq, neq);
            return feq + neq;
        }

      private:
        Grid grid_;
        core::span<const std::uint8_t> solid_;
        /// Explicit owned mask for a halo-padded block; empty selects the
        /// single-block rule derived from the periodic flags.
        std::vector<std::uint8_t> owned_;
        real_t omega_;
        SgsModel sgs_;
        std::vector<real_t> omega_eff_;
        std::vector<real_t> pi_post_;

        /// Padded extents: one ghost layer on every active axis, so a
        /// neighbour is a fixed offset away and no index wraps at read time.
        /// Inactive axes stay at extent one and carry no ghost.
        int padded_nx_ = 1;
        int padded_ny_ = 1;
        int padded_nz_ = 1;
        core::Index padded_nodes_ = 0;
        /// Padded index of every real node.
        std::vector<core::Index> pidx_of_;
        /// Padded "no data here" mask: solid cells plus the ghost cells of
        /// faces that do not wrap.
        std::vector<std::uint8_t> solid_pad_;
        /// 1 when all Q padded neighbours of the node are available fluid
        /// cells, so the gather needs no per-direction test.
        std::vector<std::uint8_t> bulk_;
        /// 当前 gather 的更新列表（位压缩，每节点 1 bit）：brick 据此跳过空区域、
        /// 判断格点是否在列表内。按位存把常驻开销从每节点 1 字节降到 1/8 字节。
        std::vector<std::uint64_t> target_bits_;
        bool target_bit(core::Index idx) const
        {
            return ((target_bits_[idx >> 6] >> (idx & 63)) & 1ULL) != 0;
        }
        void set_target_bit(core::Index idx)
        {
            target_bits_[idx >> 6] |= 1ULL << (idx & 63);
        }
        void clear_target_bit(core::Index idx)
        {
            target_bits_[idx >> 6] &= ~(1ULL << (idx & 63));
        }
        void refresh_force_flag()
        {
            has_force_ = force_field_[0] != nullptr;
            for (int d = 0; d < dim; ++d)
                has_force_ = has_force_ || body_force_[d] != real_t(0);
        }

        std::array<real_t, dim> body_force_{};
        const real_t *force_field_[3] = {nullptr, nullptr, nullptr};
        bool has_force_ = false;
        std::unique_ptr<collision_t> collision_;
        const MaterialPropertyTable *material_properties_ = nullptr;
        const std::int16_t *material_ids_ = nullptr;
        std::string collision_name_;
        int reconstruction_order_ = 2;
        bool use_simd_ = true;
    };

} // namespace opencal::dynamics::relaxation
