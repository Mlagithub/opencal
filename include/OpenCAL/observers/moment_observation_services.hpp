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

    double kinetic_energy() const override
    {
        return opencal::observers::moment::kinetic_energy(engine_, nodes_, dim_);
    }

    void write_spectrum(std::ostream& out, core::Index step) const override
    {
        opencal::observers::moment::write_spectrum(
            engine_.current_view(), nx_, ny_, nz_, dim_, step, out);
    }

private:
    Engine& engine_;
    core::Index nodes_;
    int dim_;
    core::Index nx_;
    core::Index ny_;
    core::Index nz_;
};

} // namespace opencal::observers::moment
