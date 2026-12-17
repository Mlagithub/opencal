#pragma once
// ============================================================================
//  moment_observation_services.hpp — moment capability adapter
// ============================================================================
//
//  The engine is owned by MomentScheme; this adapter only borrows it.  It is
//  created by the moment builder and stored in SimulationAssembly, which is
//  destroyed before the scheme, so the borrowed pointer stays valid.

#include <OpenCAL/observers/sampling.hpp>
#include <OpenCAL/observers/observation_services.hpp>
#include <OpenCAL/dynamics/rules/force_rule.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <cstddef>
#include <memory>

namespace opencal::observers::moment {

template <class Lattice>
class MomentObservationServices final : public IObservationServices,
                                        public IMomentServices {
public:
    using Engine = scheme::HOMEEngine<Lattice, core::real_t, core::real_t>;

    MomentObservationServices(Engine& engine, core::Index nodes, int dim,
                              core::Index nx, core::Index ny, core::Index nz)
        : engine_(engine), nodes_(nodes), dim_(dim), nx_(nx), ny_(ny), nz_(nz)
    {
    }

    const IMomentServices* moment() const override { return this; }

    /// Common macro capability: both representations expose rho/u, so the
    /// moment adapter can answer the same queries the PDF one does.
    ///
    /// 返回的是「本步快照」：同一 (step, parity) 内的调用复用同一份重建结果，
    /// 只有引擎推进后才重新 sync_to_host 并重算。一个 interval 上挂多个采样
    /// observer 时，全网格重算与设备到主机的同步都只发生一次。
    std::optional<domain::MacroFieldView>
    macro(std::size_t block = 0) const override
    {
        if (block != 0)
            return std::nullopt;

        // 快照归属于一个已提交的引擎状态：步号与层号（parity）共同标识它。
        // 走完一步后两者都会变，缓存自然失效，不会把上一步的数据当成当前值。
        const core::Index step = static_cast<core::Index>(engine_.step_index());
        const int parity = engine_.storage().current_index();
        if (macro_view_ && step == snapshot_step_ && parity == snapshot_parity_)
            return snapshot_view();

        // The stored velocity is the momentum velocity.  Observers see the
        // physical velocity, which adds the half-force correction; the
        // correction is a pure output transformation, so it is written into a
        // private layer and leaves the simulation state untouched.
        if (!macro_state_)
            macro_state_ = std::make_unique<state_t>(nodes_, 1);
        if (!macro_view_)
            macro_view_ = std::make_unique<view_t>(*macro_state_);

        // A device run keeps the authoritative layer on the GPU; observers read
        // host memory, so ask the engine to publish it first.  This is shared
        // with the engine-native quantities so a step pays for it once.
        ensure_host_synced();

        auto cur = engine_.current_view();
        const auto &force = engine_.body_force();
        for (core::Index n = 0; n < nodes_; ++n) {
            const core::real_t rho = cur.rho(n);
            core::real_t u[Engine::dim];
            core::real_t u_phys[Engine::dim];
            core::real_t force_arr[Engine::dim];
            for (int d = 0; d < dim_; ++d) {
                u[d] = cur.u(n, d);
                force_arr[d] = force[static_cast<std::size_t>(d)];
            }
            dynamics::rules::macro_velocity<Lattice>(rho, u, force_arr,
                                                     u_phys);
            macro_view_->set_rho(n, rho);
            for (int d = 0; d < dim_; ++d)
                macro_view_->set_u(n, d, u_phys[d]);
            for (int c = 0; c < view_t::layout::n_pi; ++c)
                macro_view_->set_pi(n, c, cur.pi(n, c));
        }

        snapshot_step_ = step;
        snapshot_parity_ = parity;
        ++macro_rebuilds_;
        return snapshot_view();
    }

    /// 力矩表示整张网格就是唯一块，因此只有 (0, 0) 有答案；其余地址没有可
    /// 回答的宏观场。快照重建与缓存仍由单块入口统一负责。
    std::optional<domain::MacroFieldView>
    macro(MacroRef where) const override
    {
        if (where.block != 0 || where.distribution != 0)
            return std::nullopt;
        return macro(std::size_t{0});
    }

    /// 力矩表示没有常驻逐块宏观场，整张网格就是唯一块；块号越界时没有可
    /// 回答的视图。快照重建与缓存仍由 macro() 统一负责。
    std::optional<domain::MacroFieldView>
    macro_for_block(std::size_t block) const override
    {
        return macro(block);
    }

    /// 本步宏观快照的重建（含设备同步）次数；命中缓存时不增加。
    std::size_t macro_rebuilds() const { return macro_rebuilds_; }

    /// 本步触发 sync_to_host 的次数；同一 (step, parity) 内只加一。
    std::size_t host_syncs() const { return host_syncs_; }

    /// 保证当前 (step, parity) 的权威层已发布到主机。宏观快照、动能与
    /// 能谱 staging 共用这一入口，同一步内至多同步一次。
    void ensure_host_synced() const
    {
        const core::Index step =
            static_cast<core::Index>(engine_.step_index());
        const int parity = engine_.storage().current_index();
        if (host_synced_ && step == host_sync_step_ &&
            parity == host_sync_parity_)
            return;

        engine_.sync_to_host();
        host_sync_step_ = step;
        host_sync_parity_ = parity;
        host_synced_ = true;
        ++host_syncs_;
    }

    double kinetic_energy() const override
    {
        ensure_host_synced();
        return opencal::observers::moment::kinetic_energy(engine_, nodes_, dim_);
    }

    void stage_spectrum(MomentSpectrumStage& stage) const override
    {
        // 设备层先同步到主机，否则拷到的是上一步的数据；同一步内复用
        // 宏观快照已经触发的同步。
        ensure_host_synced();
        stage.nx = nx_;
        stage.ny = ny_;
        stage.nz = nz_;
        stage.dim = dim_;
        stage.velocity.resize(
            static_cast<std::size_t>(nodes_) * static_cast<std::size_t>(dim_));
        auto view = engine_.current_view();
        for (core::Index i = 0; i < nodes_; ++i)
            for (int d = 0; d < dim_; ++d)
                stage.velocity[static_cast<std::size_t>(i) *
                                   static_cast<std::size_t>(dim_) +
                               static_cast<std::size_t>(d)] = view.u(i, d);
    }

    std::array<core::real_t, 3> wall_force() const override
    {
        std::array<core::real_t, 3> out{0, 0, 0};
        const auto& total = engine_.force().total();
        for (int d = 0; d < Engine::dim; ++d)
            out[static_cast<std::size_t>(d)] = total[static_cast<std::size_t>(d)];
        return out;
    }

    std::array<core::real_t, 3> wall_force_pressure() const override
    {
        std::array<core::real_t, 3> out{0, 0, 0};
        const auto& total = engine_.force().pressure();
        for (int d = 0; d < Engine::dim; ++d)
            out[static_cast<std::size_t>(d)] = total[static_cast<std::size_t>(d)];
        return out;
    }

    std::array<core::real_t, 3> wall_force_viscous() const override
    {
        std::array<core::real_t, 3> out{0, 0, 0};
        const auto& total = engine_.force().viscous();
        for (int d = 0; d < Engine::dim; ++d)
            out[static_cast<std::size_t>(d)] = total[static_cast<std::size_t>(d)];
        return out;
    }

private:
    using view_t = typename Engine::view_t;
    using state_t = opencal::representation::moment::MomentState<
        Engine::dim, core::real_t, core::real_t>;

    /// 把私有层包装成观察者用的宏观视图。
    std::optional<domain::MacroFieldView> snapshot_view() const
    {
        return domain::MacroFieldView(
            domain::AnyFieldView(*macro_view_), nx_, ny_, nz_);
    }

    Engine& engine_;
    core::Index nodes_;
    int dim_;
    core::Index nx_;
    core::Index ny_;
    core::Index nz_;
    mutable std::unique_ptr<state_t> macro_state_;
    mutable std::unique_ptr<view_t> macro_view_;
    mutable core::Index snapshot_step_ = 0;
    mutable int snapshot_parity_ = 0;
    mutable std::size_t macro_rebuilds_ = 0;
    mutable bool host_synced_ = false;
    mutable core::Index host_sync_step_ = 0;
    mutable int host_sync_parity_ = 0;
    mutable std::size_t host_syncs_ = 0;
};

} // namespace opencal::observers::moment
