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

/// 宏观快照的生命周期标记：数据是否完整、属于哪一步、重建过几次。
///
/// 与存储分开，是因为「重建中途失败」的行为需要能单独验证：开始重建时先
/// 撤销标记，只有整份数据写完才重新登记步号。异常穿出重建过程时，旧步的
/// 读取会落空，重建计数也不增加。
class StepTaggedSnapshot
{
public:
    /// 开始重建：数据写完之前，缓冲区不代表任何一步。
    void begin_rebuild() { ready_ = false; }

    /// 重建成功：登记数据所属的步，并计入一次重建。
    void complete(core::Index step, int parity)
    {
        step_ = step;
        parity_ = parity;
        ready_ = true;
        ++rebuilds_;
    }

    /// 已完整物化，且标记与期望的步一致。
    bool matches(core::Index step, int parity) const
    {
        return ready_ && step == step_ && parity == parity_;
    }

    std::size_t rebuilds() const { return rebuilds_; }

private:
    core::Index step_ = 0;
    int parity_ = 0;
    bool ready_ = false;
    std::size_t rebuilds_ = 0;
};

template <class Lattice>
class MomentObservationServices final : public IObservationServices,
                                        public IMomentServices {
public:
    using Engine = scheme::HOMEEngine<Lattice, core::real_t, core::real_t>;

    MomentObservationServices(Engine& engine, core::Index nodes, int dim,
                              core::Index nx, core::Index ny, core::Index nz)
        : engine_(engine), nodes_(nodes), dim_(dim), nx_(nx), ny_(ny), nz_(nz),
          snapshot_(nodes, nx, ny, nz)
    {
    }

    const IMomentServices* moment() const override { return this; }

    /// Common macro capability: both representations expose rho/u, so the
    /// moment adapter can answer the same queries the PDF one does.
    ///
    /// 力矩表示整张网格就是唯一块，只有 (0, 0) 有答案；其余地址没有可回答的
    /// 宏观场，返回空而不是退回第 0 块。
    ///
    /// 返回的是「本步快照」：同一 (step, parity) 内的调用复用同一份重建结果，
    /// 只有引擎推进后才重新 sync_to_host 并重算。一个 interval 上挂多个采样
    /// observer 时，全网格重算与设备到主机的同步都只发生一次。复用的缓冲区
    /// 自带步标记，`macro_at()` 只回答与标记一致的步。
    std::optional<domain::MacroFieldView>
    macro(MacroRef where = {}) const override
    {
        if (where.block != 0 || where.distribution != 0)
            return std::nullopt;

        // 快照归属于一个已提交的引擎状态：步号与层号（parity）共同标识它。
        // 走完一步后两者都会变，缓存自然失效，不会把上一步的数据当成当前值。
        const core::Index step = static_cast<core::Index>(engine_.step_index());
        const int parity = engine_.storage().current_index();
        if (const auto cached = snapshot_.at(step, parity))
            return cached;

        // The stored velocity is the momentum velocity.  Observers see the
        // physical velocity, which adds the half-force correction; the
        // correction is a pure output transformation, so it is written into a
        // private layer and leaves the simulation state untouched.
        auto& view = snapshot_.prepare();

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
            view.set_rho(n, rho);
            for (int d = 0; d < dim_; ++d)
                view.set_u(n, d, u_phys[d]);
            for (int c = 0; c < view_t::layout::n_pi; ++c)
                view.set_pi(n, c, cur.pi(n, c));
        }

        snapshot_.mark(step, parity);
        return snapshot_.at(step, parity);
    }

    /// 按 (step, parity) 读取已经物化的快照；缓冲区属于别的步（或尚未物化）
    /// 时返回空，不触发重建。观察器不需要它，它存在是为了让「缓冲区只对当前
    /// 步有效」成为可验证的约束，而不是只写在注释里。
    std::optional<domain::MacroFieldView>
    macro_at(core::Index step, int parity) const
    {
        return snapshot_.at(step, parity);
    }

    /// 本步宏观快照的重建（含设备同步）次数；命中缓存时不增加。
    std::size_t macro_rebuilds() const { return snapshot_.rebuilds(); }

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
        // 与观察器共用同一份宏观快照：速度必须含半力修正，且同一步内
        // 不再重复同步或重建。快照入口自带缓存，命中时计数不变。
        const auto snapshot = macro(MacroRef{});
        if (!snapshot)
            return 0.0;
        return opencal::observers::moment::kinetic_energy(*snapshot, dim_);
    }

    void stage_spectrum(MomentSpectrumStage& stage) const override
    {
        // 速度取自宏观快照而不是引擎当前视图：快照已含半力修正，并与
        // 动能共用同一次设备同步与重建；节点交错布局保持不变。
        stage.nx = nx_;
        stage.ny = ny_;
        stage.nz = nz_;
        stage.dim = dim_;
        stage.velocity.assign(
            static_cast<std::size_t>(nodes_) * static_cast<std::size_t>(dim_),
            core::real_t(0));
        const auto snapshot = macro(MacroRef{});
        if (!snapshot)
            return;
        for (core::Index i = 0; i < nodes_; ++i)
            for (int d = 0; d < dim_; ++d)
                stage.velocity[static_cast<std::size_t>(i) *
                                   static_cast<std::size_t>(dim_) +
                               static_cast<std::size_t>(d)] =
                    snapshot->u(i, d);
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

    /// 跨步复用的宏观快照缓冲区，带步标记。
    ///
    /// 每步重建到同一份存储里，避免逐步分配；单缓冲足够的前提是「哪一步
    /// 的数据」由标记决定而不是由缓冲区内容决定：所有读取都必须给出期望的
    /// (step, parity)，与标记不符就返回空。重建开始先撤销标记、写完整份
    /// 数据才登记新步，因此中途失败或步推进后旧视图都不会被当成当前值
    /// 交出去；缓冲区本身何时被覆盖与读者看到的步号无关。
    ///
    /// 返回的视图借用这份缓冲，只对登记的那一步有效：调用方不得跨步持有，
    /// 需要跨步留存必须当场拷出数值。
    class MacroSnapshot
    {
    public:
        MacroSnapshot(core::Index nodes, core::Index nx, core::Index ny,
                      core::Index nz)
            : nx_(nx), ny_(ny), nz_(nz), nodes_(nodes)
        {
        }

        /// 读取标记一致且已物化的快照；否则返回空。
        std::optional<domain::MacroFieldView>
        at(core::Index step, int parity) const
        {
            if (!tag_.matches(step, parity))
                return std::nullopt;
            return domain::MacroFieldView(
                domain::AnyFieldView(*view_), nx_, ny_, nz_);
        }

        /// 准备写入：首次调用分配私有层。
        ///
        /// 重建完成前先撤销标记：中途异常时，缓冲区里是半份新数据，不能被
        /// 当成任何一步的完整快照读出去。
        view_t& prepare()
        {
            tag_.begin_rebuild();
            if (!state_)
                state_ = std::make_unique<state_t>(nodes_, 1);
            if (!view_)
                view_ = std::make_unique<view_t>(*state_);
            return *view_;
        }

        /// 物化完成，登记这份数据所属的步。
        void mark(core::Index step, int parity) { tag_.complete(step, parity); }

        std::size_t rebuilds() const { return tag_.rebuilds(); }

    private:
        core::Index nx_ = 0, ny_ = 0, nz_ = 1;
        core::Index nodes_ = 0;
        std::unique_ptr<state_t> state_;
        std::unique_ptr<view_t> view_;
        StepTaggedSnapshot tag_;
    };

    Engine& engine_;
    core::Index nodes_;
    int dim_;
    core::Index nx_;
    core::Index ny_;
    core::Index nz_;
    mutable MacroSnapshot snapshot_;
    mutable bool host_synced_ = false;
    mutable core::Index host_sync_step_ = 0;
    mutable int host_sync_parity_ = 0;
    mutable std::size_t host_syncs_ = 0;
};

} // namespace opencal::observers::moment
