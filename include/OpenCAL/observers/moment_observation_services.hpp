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
#include <OpenCAL/scheme/moment_scheme.hpp>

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
        // AnyFieldView borrows the view object rather than the data, so the
        // refreshed view has to stay alive in the adapter; returned handles
        // re-read through it on every access.
        macro_view_ = engine_.current_view();
        return domain::MacroFieldView(
            domain::AnyFieldView(*macro_view_), nx_, ny_, nz_);
    }

    double kinetic_energy() const override
    {
        return opencal::observers::moment::kinetic_energy(engine_, nodes_, dim_);
    }

    void write_spectrum(std::ostream& out, core::Index step) const override
    {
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

private:
    using view_t = typename Engine::view_t;

    Engine& engine_;
    core::Index nodes_;
    int dim_;
    core::Index nx_;
    core::Index ny_;
    core::Index nz_;
    mutable std::optional<view_t> macro_view_;
};

} // namespace opencal::observers::moment
