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
    std::optional<domain::MacroFieldView>
    macro(std::size_t block = 0) const override
    {
        if (block != 0)
            return std::nullopt;

        // The stored velocity is the momentum velocity.  Observers see the
        // physical velocity, which adds the half-force correction; the
        // correction is a pure output transformation, so it is written into a
        // private layer and leaves the simulation state untouched.
        if (!macro_state_)
            macro_state_ = std::make_unique<state_t>(nodes_, 1);
        if (!macro_view_)
            macro_view_ = std::make_unique<view_t>(*macro_state_);

        // A device run keeps the authoritative layer on the GPU; observers read
        // host memory, so ask the engine to publish it first.
        engine_.sync_to_host();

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

        return domain::MacroFieldView(
            domain::AnyFieldView(*macro_view_), nx_, ny_, nz_);
    }

    double kinetic_energy() const override
    {
        engine_.sync_to_host();
        return opencal::observers::moment::kinetic_energy(engine_, nodes_, dim_);
    }

    void write_spectrum(std::ostream& out, core::Index step) const override
    {
        engine_.sync_to_host();
        opencal::observers::moment::write_spectrum(
            engine_.current_view(), nx_, ny_, nz_, dim_, step, out);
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

    Engine& engine_;
    core::Index nodes_;
    int dim_;
    core::Index nx_;
    core::Index ny_;
    core::Index nz_;
    mutable std::unique_ptr<state_t> macro_state_;
    mutable std::unique_ptr<view_t> macro_view_;
};

} // namespace opencal::observers::moment
