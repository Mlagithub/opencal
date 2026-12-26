#pragma once
// ============================================================================
//  moment_relaxation_kernel.hpp — lattice-agnostic CPU update on (rho, u, Pi)
// ============================================================================
//
//  The update is split so geometry never sits inside the node loop:
//
//    stage_i_collide   node-local: cache the relaxed Pi and the relaxation
//                      rate actually used at the node (subgrid model included)
//    stage_ii_gather   geometry-free: rebuild the post-collision value of each
//                      node once, then pull only from fluid neighbours and
//                      write provisional moments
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
              f_post_(static_cast<std::size_t>(padded_nodes_) * static_cast<std::size_t>(Q),
                      real_t(0)),
              collision_name_("BGK")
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
            const context_t context{pi_post_.data(), pi_stride(), omega_eff_.data(), backend};
            core::ICollisionOperator<view_t, context_t> &op = *collision_;
            op.relax(cur, core::span<const core::Index>{}, context);

            bool has_force = false;
            for (int d = 0; d < dim; ++d)
                has_force = has_force || body_force_[d] != real_t(0);
            if (!has_force)
                return;

            auto add_force_increment = [&](core::Index n)
            {
                const real_t rho = cur.rho(n);
                if (!(rho > real_t(0)))
                    return;

                real_t u[dim];
                real_t u_phys[dim];
                real_t u_post[dim];
                for (int d = 0; d < dim; ++d)
                    u[d] = cur.u(n, d);
                rules::effective_velocity<Lattice>(rho, u, body_force_.data(), u_phys);
                rules::post_velocity<Lattice>(rho, u, body_force_.data(), u_post);

                real_t increment[layout::n_pi];
                rules::moment_pi_increment<Lattice>(rho, u, u_phys, u_post, body_force_.data(),
                                                    omega_eff_[n], increment);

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
        /// The post-collision value of a node does not depend on the direction
        /// it is later streamed in, so the pass runs as two sweeps:
        /// rebuild_post() reconstructs every node once into f_post_, and the
        /// loop below is a plain neighbour lookup.  Reconstructing inside the
        /// direction loop instead (the previous form) evaluated each node Q
        /// times, once per destination, which is why the third-order term
        /// dominated the step.
        void stage_ii_gather(const view_t &cur, view_t &nxt, core::span<const core::Index> nodes,
                             BackendKind backend = BackendKind::CpuSerial)
        {
            rebuild_post(cur, backend);

            const std::size_t n = nodes.size();
            if (n == 0)
                return;

            // The update list arrives in storage order, so a run of consecutive
            // entries is a run of consecutive x cells: every read and every
            // write of the gather is then unit-stride and a lane of cells costs
            // one register instead of one node.  Chunks exist only to give the
            // backend something to spread over threads; a run may straddle a
            // boundary, which costs nothing because the tail stays scalar.
            constexpr std::size_t chunk = 512;
            const std::size_t n_chunks = (n + chunk - 1) / chunk;

            auto body = [&](core::Index c)
            {
                const std::size_t b = c * chunk;
                const std::size_t e = std::min(b + chunk, n);
                gather_window(nxt, nodes, b, e);
            };

            backend::run_range(backend, 0, n_chunks, body);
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

        /// Uniform body force per node.  It enters the equilibrium as the
        /// post-collision velocity u + F/rho and the relaxed Pi as the Guo
        /// second-moment source, so one step adds F/rho to the physical
        /// velocity.  With a zero force both paths are skipped and the update
        /// is unchanged.
        void set_body_force(const std::array<real_t, dim> &force)
        {
            body_force_ = force;
            has_force_ = false;
            for (int d = 0; d < dim; ++d)
                has_force_ = has_force_ || body_force_[d] != real_t(0);
        }
        const std::array<real_t, dim> &body_force() const
        {
            return body_force_;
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

      private:
        static constexpr bool sgs_enabled = !std::is_same_v<SgsModel, NoSgs>;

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
        template <class S> struct Terms
        {
            /// t_xxy, t_xyy in 2D, plus t_xxz, t_xzz, t_yzz, t_yyz and t_xyz
            /// in 3D.
            static constexpr int n_t3 = (dim == 2) ? 2 : 7;

            S rho{};
            S u2{};
            S u[dim]{};
            S pi[layout::n_pi]{};
            S t3[n_t3]{};
            bool third_order{false};
        };

        /// A run of non-solid cells that are consecutive along x inside one
        /// row.  Rebuilding walks runs instead of node indices so that a batch
        /// of cells is contiguous in the state rows and in f_post_.
        struct Range
        {
            core::Index first;
            std::size_t len;
        };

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
            Terms<S> t;
            t.rho = rho;
            for (int d = 0; d < dim; ++d)
                t.u[d] = u[d];

            t.u2 = S(0);
            for (int d = 0; d < dim; ++d)
                t.u2 += t.u[d] * t.u[d];

            for (int c = 0; c < layout::n_pi; ++c)
                t.pi[c] = pi[c];

            // The third-order term needs the total second moment
            // S = u u + Pi / rho.  The stored Pi is the off-equilibrium part of
            // the deviatoric second moment, so the two add.  One reciprocal
            // serves every component.
            t.third_order = reconstruction_order_ >= 3 && positive(rho);
            if (t.third_order)
            {
                const S inv_rho = real_t(1) / t.rho;
                const auto S2 = [&](int a, int b) -> S
                { return t.u[a] * t.u[b] + t.pi[layout::pi_index(a, b)] * inv_rho; };
                const S S00 = S2(0, 0);
                const S S01 = S2(0, 1);
                const S S11 = S2(1, 1);

                t.t3[0] =
                    S00 * t.u[1] + real_t(2) * S01 * t.u[0] - real_t(2) * t.u[0] * t.u[0] * t.u[1];
                t.t3[1] =
                    S11 * t.u[0] + real_t(2) * S01 * t.u[1] - real_t(2) * t.u[0] * t.u[1] * t.u[1];
                if constexpr (dim >= 3)
                {
                    const S S02 = S2(0, 2);
                    const S S12 = S2(1, 2);
                    const S S22 = S2(2, 2);

                    t.t3[2] = S00 * t.u[2] + real_t(2) * S02 * t.u[0] -
                              real_t(2) * t.u[0] * t.u[0] * t.u[2];
                    t.t3[3] = S22 * t.u[0] + real_t(2) * S02 * t.u[2] -
                              real_t(2) * t.u[0] * t.u[2] * t.u[2];
                    t.t3[4] = S22 * t.u[1] + real_t(2) * S12 * t.u[2] -
                              real_t(2) * t.u[1] * t.u[2] * t.u[2];
                    t.t3[5] = S11 * t.u[2] + real_t(2) * S12 * t.u[1] -
                              real_t(2) * t.u[1] * t.u[1] * t.u[2];
                    t.t3[6] = S02 * t.u[1] + S12 * t.u[0] + S01 * t.u[2] -
                              real_t(2) * t.u[0] * t.u[1] * t.u[2];
                }
            }
            return t;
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
                rules::post_velocity<Lattice>(rho, u, body_force_.data(), u);

            real_t pi[layout::n_pi]{};
            for (int c = 0; c < layout::n_pi; ++c)
                pi[c] = pi_post_[pi_offset(n, c)];

            return make_terms<real_t>(rho, u, pi);
        }

        /// Projection of the relaxed Pi onto the direction's second-order
        /// Hermite polynomial, c c - cs^2 I.  Only the stored upper triangle is
        /// read, so an off-diagonal pair is counted twice.
        template <class S>
        OPENCAL_FORCEINLINE static S pi_projection(const Terms<S> &t, real_t c0, real_t c1,
                                                   real_t c2)
        {
            constexpr real_t cs2 = Lattice::cs_sq;
            S ne = t.pi[layout::pi_index(0, 0)] * (c0 * c0 - cs2);
            if constexpr (dim >= 2)
            {
                ne += real_t(2) * t.pi[layout::pi_index(0, 1)] * c0 * c1;
                ne += t.pi[layout::pi_index(1, 1)] * (c1 * c1 - cs2);
            }
            if constexpr (dim >= 3)
            {
                ne += real_t(2) * t.pi[layout::pi_index(0, 2)] * c0 * c2;
                ne += real_t(2) * t.pi[layout::pi_index(1, 2)] * c1 * c2;
                ne += t.pi[layout::pi_index(2, 2)] * (c2 * c2 - cs2);
            }
            return ne;
        }

        /// Projection of the node's third-order tensor onto the direction's
        /// Hermite tensor H_abc = c_a c_b c_c
        ///   - (c_a d_bc + c_b d_ac + c_c d_ab) / 3.
        /// The tensor itself is node-level, so only H(c) is built here.
        template <class S>
        OPENCAL_FORCEINLINE static S third_projection(const Terms<S> &t, real_t c0, real_t c1,
                                                      real_t c2)
        {
            if constexpr (dim == 2)
            {
                const real_t H_xxy = c0 * c0 * c1 - c1 / real_t(3);
                const real_t H_xyy = c0 * c1 * c1 - c0 / real_t(3);
                return H_xxy * t.t3[0] + H_xyy * t.t3[1];
            }
            else
            {
                const real_t c[3] = {c0, c1, c2};
                const auto H = [&](int a, int b, int e) -> real_t
                {
                    return c[a] * c[b] * c[e] - (c[a] * (b == e ? 1 : 0) + c[b] * (a == e ? 1 : 0) +
                                                 c[e] * (a == b ? 1 : 0)) /
                                                    real_t(3);
                };
                return H(0, 0, 1) * t.t3[0] + H(0, 1, 1) * t.t3[1] + H(0, 0, 2) * t.t3[2] +
                       H(0, 2, 2) * t.t3[3] + H(1, 2, 2) * t.t3[4] + H(1, 1, 2) * t.t3[5] +
                       H(0, 1, 2) * t.t3[6];
            }
        }

        /// Equilibrium and non-equilibrium parts along one direction whose
        /// lattice vector and weight are already known.  `i` is the direction
        /// index the equilibrium rule needs; on the constant-folded path it is
        /// a literal too.
        template <class S>
        OPENCAL_FORCEINLINE void parts(const Terms<S> &t, int i, real_t c0, real_t c1, real_t c2,
                                       real_t w, S &feq, S &neq) const
        {
            S cu = c0 * t.u[0];
            if constexpr (dim >= 2)
                cu += c1 * t.u[1];
            if constexpr (dim >= 3)
                cu += c2 * t.u[2];

            feq = rules::equilibrium_from<Lattice>(i, t.rho, cu, t.u2);
            neq = real_t(4.5) * w * pi_projection<S>(t, c0, c1, c2);
            if (t.third_order)
                neq += w * t.rho * real_t(13.5) * third_projection<S>(t, c0, c1, c2);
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
            parts(t, I, c0, c1, c2, w, feq, neq);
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
                            solid_pad_[p] = 1;
                            continue;
                        }

                        const core::Index s =
                            static_cast<core::Index>(sx) +
                            static_cast<core::Index>(sy) * static_cast<core::Index>(nx) +
                            static_cast<core::Index>(sz) * static_cast<core::Index>(nx) *
                                static_cast<core::Index>(ny);
                        solid_pad_[p] = solid_[s];
                        if (!solid_[s])
                            ghost_pairs_.push_back({p, static_cast<std::size_t>(pidx_of_[s])});
                    }
                }
            }

            // Runs of fluid cells along x, one per row.  Every non-solid node
            // belongs to exactly one run, so the rebuild covers the grid
            // without a mask test and can batch consecutive cells.
            const int rows_y = dim >= 2 ? ny : 1;
            const int rows_z = dim >= 3 ? nz : 1;
            for (int z = 0; z < rows_z; ++z)
            {
                for (int y = 0; y < rows_y; ++y)
                {
                    const core::Index row =
                        (static_cast<core::Index>(y) +
                         static_cast<core::Index>(z) * static_cast<core::Index>(ny)) *
                        static_cast<core::Index>(nx);
                    int x = 0;
                    while (x < nx)
                    {
                        if (solid_[row + static_cast<core::Index>(x)])
                        {
                            ++x;
                            continue;
                        }
                        std::size_t len = 1;
                        while (x + static_cast<int>(len) < nx &&
                               !solid_[row + static_cast<core::Index>(x) + len])
                            ++len;
                        rebuild_ranges_.push_back({row + static_cast<core::Index>(x), len});
                        x += static_cast<int>(len);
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

        /// Pull one node.  This is both the reference the lanes are checked
        /// against and the path for every node that is not inside a bulk run.
        void gather_node(view_t &nxt, core::Index idx) const
        {
            if (solid_[idx])
                return;

            const std::size_t pn = static_cast<std::size_t>(padded_nodes_);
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

            core::static_for<static_cast<std::size_t>(Q)>(
                [&](auto ic)
                {
                    constexpr int I = static_cast<int>(decltype(ic)::value);
                    const std::size_t source_index = p + static_cast<std::size_t>(dir_offset<I>());
                    // A solid cell and a face that does not wrap both mean "this
                    // direction contributes nothing", so one mask covers both
                    // cases; a bulk node proves the mask is clear without reading
                    // it.
                    if (!bulk_[idx] && solid_pad_[source_index])
                        return;
                    const real_t f = f_post_[static_cast<std::size_t>(I) * pn + source_index];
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

        /// Gather nodes[b..e) of the update list, sending maximal ascending
        /// runs of bulk nodes through the wide path.
        void gather_window(view_t &nxt, core::span<const core::Index> nodes, std::size_t b,
                           std::size_t e)
        {
            std::size_t k = b;
            while (k < e)
            {
                const core::Index first = nodes[k];
                if (!bulk_[first])
                {
                    gather_node(nxt, first);
                    ++k;
                    continue;
                }

                // Extend while the list stays consecutive in storage and does
                // not wrap past the end of the row: only then are f_post_ and
                // the output rows contiguous in x.
                int x = static_cast<int>(first % static_cast<core::Index>(grid_.transform.nx));
                std::size_t j = k + 1;
                while (j < e && ++x < grid_.transform.nx && bulk_[nodes[j]] &&
                       nodes[j] == nodes[j - 1] + 1)
                    ++j;

                gather_run(nxt, first, j - k);
                k = j;
            }
        }

        /// Gather `len` cells starting at node `first`, all of them bulk and
        /// consecutive along x.
        void gather_run(view_t &nxt, core::Index first, std::size_t len)
        {
            const std::size_t pn = static_cast<std::size_t>(padded_nodes_);
            const std::size_t p0 = static_cast<std::size_t>(pidx_of_[first]);
            const real_t *fp = f_post_.data();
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

                    // The Q source rows are loop invariant.  Lifting their
                    // offsets out keeps the row multiplies and the member reads
                    // behind them out of the lane loop, where a store through
                    // nxt would otherwise force them to be recomputed.
                    std::size_t span[Q];
                    core::static_for<static_cast<std::size_t>(Q)>(
                        [&](auto ic)
                        {
                            constexpr int I = static_cast<int>(decltype(ic)::value);
                            span[I] = static_cast<std::size_t>(I) * pn +
                                      static_cast<std::size_t>(dir_offset<I>());
                        });

                    for (; t + W <= len; t += W)
                    {
                        const std::size_t q0 = p0 + t;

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

                                const V f = reg::load(fp + span[I] + q0);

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
                gather_node(nxt, first + static_cast<core::Index>(t));
        }

        /// Rebuild the post-collision value of every fluid node into f_post_.
        /// Solid nodes are skipped because the gather never reads them, and the
        /// storage is direction major so each later sweep walks the node index
        /// contiguously.  Mirroring the periodic ghosts afterwards is cheaper
        /// than testing the seam in every direction of every node.
        void rebuild_post(const view_t &cur, BackendKind backend)
        {
            const std::size_t pn = static_cast<std::size_t>(padded_nodes_);

            auto body = [&](core::Index r) { rebuild_range(cur, rebuild_ranges_[r]); };

            backend::run_range(backend, 0, rebuild_ranges_.size(), body);

            for (const auto &g : ghost_pairs_)
                for (int I = 0; I < Q; ++I)
                    f_post_[static_cast<std::size_t>(I) * pn + g[0]] =
                        f_post_[static_cast<std::size_t>(I) * pn + g[1]];
        }

        /// Rebuild one node.  The reference the lanes are checked against, and
        /// the path for whatever a lane cannot cover.
        void rebuild_node(const view_t &cur, core::Index n)
        {
            const std::size_t pn = static_cast<std::size_t>(padded_nodes_);
            const auto t = node_terms(cur, n);
            const std::size_t p = static_cast<std::size_t>(pidx_of_[n]);
            core::static_for<static_cast<std::size_t>(Q)>(
                [&](auto ic)
                {
                    constexpr int I = static_cast<int>(decltype(ic)::value);
                    f_post_[static_cast<std::size_t>(I) * pn + p] = post_value<I>(t);
                });
        }

        /// Rebuild a run of non-solid cells that are consecutive along x.
        ///
        /// The terms of one cell do not depend on its neighbour, so a lane of
        /// cells carries the whole reconstruction and every direction writes a
        /// unit-stride slice of f_post_ afterwards.
        void rebuild_range(const view_t &cur, const Range &range)
        {
            const std::size_t pn = static_cast<std::size_t>(padded_nodes_);
            const std::size_t p0 = static_cast<std::size_t>(pidx_of_[range.first]);
            std::size_t t = 0;

#if defined(__AVX2__)
            if constexpr (vector_ok)
            {
                using lane_t = Lane<real_t>;
                constexpr int W = lane_t::width;

                // A lane reads the same scalars through unit-stride loads and
                // writes the moment rows the same way.  A body force would have
                // to be masked lane by lane, so that case stays scalar.
                if (use_simd_ && !has_force_ && range.len >= static_cast<std::size_t>(W))
                {
                    const real_t *rho_in = cur.component_data(0) + range.first;
                    const real_t *u_in[dim];
                    for (int d = 0; d < dim; ++d)
                        u_in[d] = cur.component_data(1 + d) + range.first;

                    // The Q destinations are loop invariant; lifting them out
                    // keeps the row multiplies and the member reads behind them
                    // out of the lane loop.
                    real_t *destination_rows[Q];
                    core::static_for<static_cast<std::size_t>(Q)>(
                        [&](auto ic)
                        {
                            constexpr int I = static_cast<int>(decltype(ic)::value);
                            destination_rows[I] =
                                f_post_.data() + static_cast<std::size_t>(I) * pn + p0;
                        });

                    for (; t + W <= range.len; t += W)
                    {
                        lane_t ur[dim];
                        for (int d = 0; d < dim; ++d)
                            ur[d] = lane_t::load(u_in[d] + t);

                        // Pi is component major, so every component of the
                        // batch is one unit-stride vector load.
                        const real_t *pi_base = pi_post_.data() + range.first + t;
                        lane_t pr[layout::n_pi];
                        for (int c = 0; c < layout::n_pi; ++c)
                            pr[c] =
                                lane_t::load(pi_base + static_cast<std::size_t>(c) * pi_stride());

                        const auto terms = make_terms<lane_t>(lane_t::load(rho_in + t), ur, pr);

                        core::static_for<static_cast<std::size_t>(Q)>(
                            [&](auto ic)
                            {
                                constexpr int I = static_cast<int>(decltype(ic)::value);
                                lane_t::store(destination_rows[I] + t, post_value<I>(terms));
                            });
                    }
                }
            }
#endif
            for (; t < range.len; ++t)
                rebuild_node(cur, range.first + static_cast<core::Index>(t));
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
        /// whole grid.  The gather uses rebuild_post() instead.
        OPENCAL_FORCEINLINE void post_parts(const view_t &cur, core::Index n, int i,
                                            real_t &feq_out, real_t &neq_out) const
        {
            const auto t = node_terms(cur, n);
            const real_t w = Lattice::w_at(i);
            const real_t c0 = static_cast<real_t>(Lattice::c_at(i, 0));
            const real_t c1 = dim >= 2 ? static_cast<real_t>(Lattice::c_at(i, 1)) : real_t(0);
            const real_t c2 = dim >= 3 ? static_cast<real_t>(Lattice::c_at(i, 2)) : real_t(0);

            parts(t, i, c0, c1, c2, w, feq_out, neq_out);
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
        /// Non-solid cells grouped into runs that are consecutive along x.
        std::vector<Range> rebuild_ranges_;
        /// Ghost cell and the cell it mirrors, for periodic faces.
        std::vector<std::array<std::size_t, 2>> ghost_pairs_;
        /// Post-collision populations cached by the most recent stage II
        /// rebuild, direction-major on the padded grid (direction I occupies
        /// [I * padded_nodes_, (I + 1) * padded_nodes_)).  Storing the value
        /// once per node is what keeps the reconstruction out of the
        /// per-direction gather; the cost is one real per (node, direction).
        std::vector<real_t> f_post_;
        std::array<real_t, dim> body_force_{};
        bool has_force_ = false;
        std::unique_ptr<collision_t> collision_;
        std::string collision_name_;
        int reconstruction_order_ = 2;
        bool use_simd_ = true;
    };

} // namespace opencal::dynamics::relaxation
