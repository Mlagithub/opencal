#pragma once
// ============================================================================
//  moment_relaxation_kernel.hpp — lattice-agnostic CPU update on (rho, u, Pi)
// ============================================================================
//
//  The update is split so geometry never sits inside the node loop:
//
//    stage_i_collide   node-local: cache the relaxed Pi and the relaxation
//                      rate actually used at the node (subgrid model included)
//    stage_ii_gather   geometry-free: pull only from fluid neighbours and
//                      write provisional moments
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
//  faces wrap instead, so the interior test is the only place that decides
//  which nodes this kernel is responsible for.

#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/math/tensor.hpp>
#include <OpenCAL/core/static_for.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/core/types.hpp>

#include <OpenCAL/backend/executor.hpp>
#include <OpenCAL/dynamics/moment_collision_operator.hpp>
#include <OpenCAL/dynamics/rules/bgk_rule.hpp>
#include <OpenCAL/dynamics/rules/force_rule.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace opencal::dynamics::relaxation
{

    /// No subgrid model: the molecular relaxation rate is used everywhere.
    struct NoSgs
    {
        template <int D>
        core::real_t compute_nu_t(const core::Tensor2<D, core::real_t> &) const
        {
            return core::real_t(0);
        }
    };

    template <typename Lattice = core::lattice::D3Q19,
              class MacroT = core::real_t, class PiT = core::real_t,
              class SgsModel = NoSgs>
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
            core::ICollisionOperator<view_t,
                                     dynamics::MomentCollisionContext<dim, MacroT, PiT>>;

        /// Grid extents and which faces wrap.  A face that is not periodic is
        /// a prescribed boundary owned by the boundary layer.
        struct Grid
        {
            int nx{1}, ny{1}, nz{1};
            std::array<bool, 3> periodic{false, false, false};

            core::Index num_nodes() const
            {
                return static_cast<core::Index>(nx) * ny * nz;
            }
        };

        MomentRelaxationKernel(Grid grid, core::span<const std::uint8_t> solid,
                               real_t omega, SgsModel sgs = {})
            : grid_(grid), solid_(solid), omega_(omega), sgs_(sgs),
              omega_eff_(grid.num_nodes(), omega),
              pi_post_(grid.num_nodes() * layout::n_pi, real_t(0)),
              collision_name_("BGK")
        {
            if (grid_.nx <= 0 || grid_.ny <= 0 || grid_.nz <= 0)
                throw std::invalid_argument("MomentRelaxationKernel: grid extents must be positive");
            if (grid_.num_nodes() != solid_.size())
                throw std::invalid_argument(
                    "MomentRelaxationKernel: solid mask must have one entry per node");

            collision_ = dynamics::make_moment_collision<
                Lattice, MacroT, PiT, SgsModel,
                !std::is_same_v<SgsModel, NoSgs>>("BGK", omega, sgs_, solid_);
        }

        // ── stage I ─────────────────────────────────────────────────────────

        /// Cache the relaxed Pi and the relaxation rate for every node.
        /// `executor` is a runtime policy; nullptr runs inline.
        ///
        /// When a body force is present the relaxed Pi also receives the Guo
        /// increment, so reconstructing with the post-collision velocity
        /// reproduces the distribution-space Guo update exactly.  A zero
        /// force leaves pi_post untouched and skips the extra pass.
        void stage_i_collide(const view_t &cur,
                             BackendKind backend =
                                 BackendKind::CpuSerial)
        {
            using context_t = dynamics::MomentCollisionContext<dim, MacroT, PiT>;
            const context_t context{pi_post_.data(), omega_eff_.data(),
                                    backend};
            core::ICollisionOperator<view_t, context_t> &op = *collision_;
            op.relax(cur, core::span<const core::Index>{}, context);

            bool has_force = false;
            for (int d = 0; d < dim; ++d)
                has_force = has_force || body_force_[d] != real_t(0);
            if (!has_force)
                return;

            auto add_force_increment = [&](core::Index n) {
                const real_t rho = cur.rho(n);
                if (!(rho > real_t(0)))
                    return;

                real_t u[dim];
                real_t u_phys[dim];
                real_t u_post[dim];
                for (int d = 0; d < dim; ++d)
                    u[d] = cur.u(n, d);
                rules::effective_velocity<Lattice>(rho, u, body_force_.data(),
                                                   u_phys);
                rules::post_velocity<Lattice>(rho, u, body_force_.data(),
                                              u_post);

                real_t increment[layout::n_pi];
                rules::moment_pi_increment<Lattice>(
                    rho, u, u_phys, u_post, body_force_.data(),
                    omega_eff_[n], increment);

                const core::Index base = n * layout::n_pi;
                for (int c = 0; c < layout::n_pi; ++c)
                    pi_post_[base + c] += increment[c];
            };

            backend::run_range(backend, 0, cur.num_nodes(),
                               add_force_increment);
        }

        /// Replace the relaxation rule.  Must be called before the first step;
        /// the operator writes the same scratch buffers, so swapping it needs
        /// no other change.
        void set_collision(std::unique_ptr<collision_t> collision,
                           std::string name = "custom")
        {
            if (!collision)
                throw std::invalid_argument(
                    "MomentRelaxationKernel: collision operator must not be null");
            collision_ = std::move(collision);
            collision_name_ = std::move(name);
        }

        const char *collision_name() const { return collision_name_.c_str(); }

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
        int reconstruction_order() const { return reconstruction_order_; }

        // ── stage II ────────────────────────────────────────────────────────

        /// Pull from fluid neighbours only.  Wall contributions are absent by
        /// construction; the cut-link wall pass adds them.
        void stage_ii_gather(const view_t &cur, view_t &nxt,
                             core::span<const core::Index> nodes,
                             BackendKind backend =
                                 BackendKind::CpuSerial) const
        {
            const int extent[3] = {grid_.nx, grid_.ny, grid_.nz};
            const core::Index stride[3] = {
                core::Index(1),
                core::Index(grid_.nx),
                core::Index(grid_.nx) * core::Index(grid_.ny)};

            auto body = [&](core::Index idx) {
                if (solid_[idx])
                    return;

                // Decode the linear index once per node.  The previous version
                // called neighbor() for every direction, which decoded the
                // index with two integer divisions each time (~18 divisions
                // per node) and dominated this pass.
                int pos[3] = {0, 0, 0};
                {
                    core::Index rem = idx;
                    for (int d = 0; d < dim; ++d)
                    {
                        pos[d] = static_cast<int>(
                            rem % static_cast<core::Index>(extent[d]));
                        rem /= static_cast<core::Index>(extent[d]);
                    }
                }

                real_t sum_rho = real_t(0);
                std::array<real_t, dim> sum_u{};
                std::array<std::array<real_t, dim>, dim> sum_m{};

                core::static_for<static_cast<std::size_t>(Q)>([&](auto ic) {
                    // Compile-time direction index: c_at/w_at fold to constants
                    // and the reconstruction chain is inlined per direction, so
                    // the gather has no Q loop and no table lookups.  The axis
                    // structure is selected at compile time (dim is a class
                    // constant), keeping the body fully scalarised.
                    static_assert(dim == 2 || dim == 3,
                                  "moment gather supports 2D and 3D lattices");
                    constexpr int I = static_cast<int>(decltype(ic)::value);
                    constexpr int c0 = Lattice::c_at(I, 0);
                    constexpr int c1 = dim >= 2 ? Lattice::c_at(I, 1) : 0;
                    constexpr int c2 = dim >= 3 ? Lattice::c_at(I, 2) : 0;

                    int q0 = pos[0] - c0;
                    if (q0 < 0)
                    {
                        if (!grid_.periodic[0])
                            return;
                        q0 += extent[0];
                    }
                    else if (q0 >= extent[0])
                    {
                        if (!grid_.periodic[0])
                            return;
                        q0 -= extent[0];
                    }

                    int q1 = 0;
                    if constexpr (dim >= 2)
                    {
                        q1 = pos[1] - c1;
                        if (q1 < 0)
                        {
                            if (!grid_.periodic[1])
                                return;
                            q1 += extent[1];
                        }
                        else if (q1 >= extent[1])
                        {
                            if (!grid_.periodic[1])
                                return;
                            q1 -= extent[1];
                        }
                    }

                    int q2 = 0;
                    if constexpr (dim >= 3)
                    {
                        q2 = pos[2] - c2;
                        if (q2 < 0)
                        {
                            if (!grid_.periodic[2])
                                return;
                            q2 += extent[2];
                        }
                        else if (q2 >= extent[2])
                        {
                            if (!grid_.periodic[2])
                                return;
                            q2 -= extent[2];
                        }
                    }

                    core::Index src =
                        static_cast<core::Index>(q0) +
                        static_cast<core::Index>(q1) * stride[1];
                    if constexpr (dim >= 3)
                        src += static_cast<core::Index>(q2) * stride[2];

                    if (solid_[src])
                        return;

                    const real_t f = reconstruct_post(cur, src, I);
                    const real_t r0 = static_cast<real_t>(c0);
                    const real_t r1 = static_cast<real_t>(c1);
                    const real_t r2 = static_cast<real_t>(c2);

                    sum_rho += f;
                    sum_u[0] += f * r0;
                    sum_m[0][0] += f * r0 * r0;
                    if constexpr (dim >= 2)
                    {
                        sum_u[1] += f * r1;
                        sum_m[0][1] += f * r0 * r1;
                        sum_m[1][0] += f * r1 * r0;
                        sum_m[1][1] += f * r1 * r1;
                    }
                    if constexpr (dim >= 3)
                    {
                        sum_u[2] += f * r2;
                        sum_m[0][2] += f * r0 * r2;
                        sum_m[1][2] += f * r1 * r2;
                        sum_m[2][0] += f * r2 * r0;
                        sum_m[2][1] += f * r2 * r1;
                        sum_m[2][2] += f * r2 * r2;
                    }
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
                                       rho * (cs2 * (a == b ? real_t(1) : real_t(0)) +
                                              u[a] * u[b]));
            };

            backend::run_for_each(backend, nodes, body);
        }

        // ── queries ─────────────────────────────────────────────────────────

        /// Directly modified relaxation rate; equals the molecular rate when
        /// no subgrid model is selected.
        real_t effective_omega(core::Index n) const { return omega_eff_[n]; }

        /// Relaxed Pi cached by the most recent stage I.  A neighbour rank
        /// needs this value to reconstruct the post-collision distribution on
        /// its ghost layer, so it is part of the halo payload.
        real_t post_pi(core::Index n, int c) const
        {
            return pi_post_[n * layout::n_pi + static_cast<std::size_t>(c)];
        }

        void set_post_pi(core::Index n, int c, real_t value)
        {
            pi_post_[n * layout::n_pi + static_cast<std::size_t>(c)] = value;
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

        const Grid &grid() const { return grid_; }

        /// True when the node is not on a prescribed (non-periodic) face, so
        /// the kernel is the one that writes it.
        bool owns_node(core::Index idx) const
        {
            core::Index rem = idx;
            for (int d = 0; d < dim; ++d)
            {
                const int extent = size(d);
                const int p = static_cast<int>(rem % static_cast<core::Index>(extent));
                rem /= static_cast<core::Index>(extent);
                if (!grid_.periodic[d] && (p == 0 || p == extent - 1))
                    return false;
            }
            return true;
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
        static constexpr bool sgs_enabled =
            !std::is_same_v<SgsModel, NoSgs>;

        int size(int d) const
        {
            return d == 0 ? grid_.nx : (d == 1 ? grid_.ny : grid_.nz);
        }

        /// Third-order Hermite correction for direction i.  Cold path: only
        /// reached with ReconstructionOrder == 3, and deliberately kept out of
        /// line so the second-order gather body stays small enough to inline.
        /// The stored Pi is the off-equilibrium part of the deviatoric second
        /// moment, so the total S used here is S = u u + Pi / rho.
        OPENCAL_NOINLINE real_t third_order_term(core::Index n, int i,
                                                 const real_t *u,
                                                 real_t rho) const
        {
            const core::Index base = n * layout::n_pi;
            auto S = [&](int a, int b) -> real_t {
                return u[a] * u[b] +
                       pi_post_[base + layout::pi_index(a, b)] / rho;
            };

            real_t third = real_t(0);
            if constexpr (dim == 2)
            {
                const real_t cx = static_cast<real_t>(Lattice::c_at(i, 0));
                const real_t cy = static_cast<real_t>(Lattice::c_at(i, 1));
                const real_t H_xxy = cx * cx * cy - cy / real_t(3);
                const real_t H_xyy = cx * cy * cy - cx / real_t(3);
                const real_t t_xxy =
                    S(0, 0) * u[1] + real_t(2) * S(0, 1) * u[0] -
                    real_t(2) * u[0] * u[0] * u[1];
                const real_t t_xyy =
                    S(1, 1) * u[0] + real_t(2) * S(0, 1) * u[1] -
                    real_t(2) * u[0] * u[1] * u[1];
                third = H_xxy * t_xxy + H_xyy * t_xyy;
            }
            else
            {
                const real_t c[3] = {
                    static_cast<real_t>(Lattice::c_at(i, 0)),
                    static_cast<real_t>(Lattice::c_at(i, 1)),
                    static_cast<real_t>(Lattice::c_at(i, 2))};
                auto H = [&](int a, int b, int cc) -> real_t {
                    return c[a] * c[b] * c[cc] -
                           (c[a] * (b == cc ? 1 : 0) +
                            c[b] * (a == cc ? 1 : 0) +
                            c[cc] * (a == b ? 1 : 0)) /
                               real_t(3);
                };

                const real_t t_xxy = S(0, 0) * u[1] +
                                     real_t(2) * S(0, 1) * u[0] -
                                     real_t(2) * u[0] * u[0] * u[1];
                const real_t t_xyy = S(1, 1) * u[0] +
                                     real_t(2) * S(0, 1) * u[1] -
                                     real_t(2) * u[0] * u[1] * u[1];
                const real_t t_xxz = S(0, 0) * u[2] +
                                     real_t(2) * S(0, 2) * u[0] -
                                     real_t(2) * u[0] * u[0] * u[2];
                const real_t t_xzz = S(2, 2) * u[0] +
                                     real_t(2) * S(0, 2) * u[2] -
                                     real_t(2) * u[0] * u[2] * u[2];
                const real_t t_yzz = S(2, 2) * u[1] +
                                     real_t(2) * S(1, 2) * u[2] -
                                     real_t(2) * u[1] * u[2] * u[2];
                const real_t t_yyz = S(1, 1) * u[2] +
                                     real_t(2) * S(1, 2) * u[1] -
                                     real_t(2) * u[1] * u[1] * u[2];
                const real_t t_xyz = S(0, 2) * u[1] +
                                     S(1, 2) * u[0] + S(0, 1) * u[2] -
                                     real_t(2) * u[0] * u[1] * u[2];

                third = H(0, 0, 1) * t_xxy + H(0, 1, 1) * t_xyy +
                        H(0, 0, 2) * t_xxz + H(0, 2, 2) * t_xzz +
                        H(1, 2, 2) * t_yzz + H(1, 1, 2) * t_yyz +
                        H(0, 1, 2) * t_xyz;
            }
            return third;
        }

    public:
        /// Equilibrium and non-equilibrium parts of the post-collision value
        /// along direction i at node n.  Keeping them separate is what lets
        /// the wall force be reported as a pressure and a viscous part: the
        /// equilibrium contribution carries the pressure, the relaxed Pi the
        /// viscous stress.  The cut-link wall pass reads both parts.
        OPENCAL_FORCEINLINE void post_parts(const view_t &cur, core::Index n,
                                           int i, real_t &feq_out,
                                           real_t &neq_out) const
        {
            const real_t rho = cur.rho(n);
            real_t u[dim];
            for (int d = 0; d < dim; ++d)
                u[d] = cur.u(n, d);

            // The equilibrium of the post-collision distribution uses the
            // velocity carried by that distribution, u + F/rho.  The Guo
            // source contribution to the second moment is already part of
            // pi_post, so the force is not applied a second time here.  With
            // a zero force the velocity is unchanged.
            if (has_force_ && rho > real_t(0))
                rules::post_velocity<Lattice>(rho, u, body_force_.data(), u);

            const real_t w = Lattice::w_at(i);
            feq_out = rules::equilibrium<Lattice>(i, rho, u);

            const real_t cs2 = Lattice::cs_sq;
            const core::Index base = n * layout::n_pi;
            real_t ne = real_t(0);
            for (int a = 0; a < dim; ++a)
            {
                const real_t ca = static_cast<real_t>(Lattice::c_at(i, a));
                for (int b = 0; b < dim; ++b)
                {
                    const real_t cb = static_cast<real_t>(Lattice::c_at(i, b));
                    ne += pi_post_[base + layout::pi_index(a, b)] *
                          (ca * cb - (a == b ? cs2 : real_t(0)));
                }
            }

            neq_out = real_t(4.5) * w * ne;

            // Third-order Hermite correction.  Kept in a cold, non-inlined
            // helper so the second-order hot path stays small enough for the
            // compiler to inline it into the nine-direction gather.
            if (reconstruction_order_ >= 3 && rho > real_t(0))
                neq_out += w * rho * real_t(13.5) *
                           third_order_term(n, i, u, rho);
        }

        /// Post-collision value along direction i at node n, rebuilt from the
        /// equilibrium plus the relaxed Pi cached by stage I.
        OPENCAL_FORCEINLINE real_t reconstruct_post(const view_t &cur,
                                                    core::Index n, int i) const
        {
            real_t feq = real_t(0);
            real_t neq = real_t(0);
            post_parts(cur, n, i, feq, neq);
            return feq + neq;
        }

    private:
        Grid grid_;
        core::span<const std::uint8_t> solid_;
        real_t omega_;
        SgsModel sgs_;
        std::vector<real_t> omega_eff_;
        std::vector<real_t> pi_post_;
        std::array<real_t, dim> body_force_{};
        bool has_force_ = false;
        std::unique_ptr<collision_t> collision_;
        std::string collision_name_;
        int reconstruction_order_ = 2;
    };

} // namespace opencal::dynamics::relaxation
