// ============================================================================
//  moment_case.cpp — compile-time construction of the moment engine
// ============================================================================
//
//  This file no longer owns a time loop or a run entry point.  It builds the
//  moment state through the shared state factory, wraps the update in the
//  scheme the scheduler drives, and exposes observation as IObserver so the
//  top-level run loop stays representation-agnostic.

#include <OpenCAL/backend/executor.hpp>
#include <OpenCAL/boundaries/boundary_condition_registry.hpp>
#include <OpenCAL/boundaries/zone_boundary.hpp>
#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/dynamics/moment_collision_operator.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/physics/IPhysicsModel.hpp>
#include <OpenCAL/pipeline/scheme_registry.hpp>
#include <OpenCAL/pipeline/simulation.hpp>
#include <OpenCAL/pipeline/state_factory.hpp>
#include <OpenCAL/preprocessing/link_detector.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace opencal
{

namespace
{

constexpr double kPi = 3.14159265358979323846;

/// In-place radix-2 Cooley-Tukey FFT.  The transform is unnormalised; the
/// spectrum below divides by the grid volume squared to stay consistent with
/// the physical kinetic energy.
void fft_inplace(std::vector<std::complex<double>> &a, bool inverse)
{
    const std::size_t n = a.size();
    for (std::size_t i = 1, j = 0; i < n; ++i)
    {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j)
            std::swap(a[i], a[j]);
    }

    for (std::size_t len = 2; len <= n; len <<= 1)
    {
        const double ang = 2.0 * kPi / static_cast<double>(len) *
                           (inverse ? 1.0 : -1.0);
        const std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (std::size_t i = 0; i < n; i += len)
        {
            std::complex<double> w(1.0, 0.0);
            for (std::size_t j = 0; j < len / 2; ++j)
            {
                const auto u = a[i + j];
                const auto v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

void fft3(std::vector<std::complex<double>> &field,
          core::Index nx, core::Index ny, core::Index nz)
{
    std::vector<std::complex<double>> line;

    line.resize(nx);
    for (core::Index z = 0; z < nz; ++z)
        for (core::Index y = 0; y < ny; ++y)
        {
            const core::Index base = z * nx * ny + y * nx;
            for (core::Index x = 0; x < nx; ++x)
                line[x] = field[base + x];
            fft_inplace(line, false);
            for (core::Index x = 0; x < nx; ++x)
                field[base + x] = line[x];
        }

    line.resize(ny);
    for (core::Index z = 0; z < nz; ++z)
        for (core::Index x = 0; x < nx; ++x)
        {
            for (core::Index y = 0; y < ny; ++y)
                line[y] = field[z * nx * ny + y * nx + x];
            fft_inplace(line, false);
            for (core::Index y = 0; y < ny; ++y)
                field[z * nx * ny + y * nx + x] = line[y];
        }

    if (nz > 1)
    {
        line.resize(nz);
        for (core::Index y = 0; y < ny; ++y)
            for (core::Index x = 0; x < nx; ++x)
            {
                for (core::Index z = 0; z < nz; ++z)
                    line[z] = field[z * nx * ny + y * nx + x];
                fft_inplace(line, false);
                for (core::Index z = 0; z < nz; ++z)
                    field[z * nx * ny + y * nx + x] = line[z];
            }
    }
}

/// Shell-averaged kinetic energy spectrum, sum_k E(k) = total energy / volume.
template <class View>
void write_spectrum(const View &view, core::Index nx, core::Index ny,
                    core::Index nz, int dim, core::Index step,
                    std::ostream &out)
{
    const core::Index nodes = nx * ny * nz;
    const double volume = static_cast<double>(nodes);
    const int kmax = static_cast<int>(std::ceil(
        std::sqrt(3.0) * 0.5 * static_cast<double>(std::max(nx, std::max(ny, nz)))));
    std::vector<double> shell(static_cast<std::size_t>(kmax) + 2, 0.0);

    for (int d = 0; d < dim; ++d)
    {
        std::vector<std::complex<double>> field(nodes);
        for (core::Index z = 0; z < nz; ++z)
            for (core::Index y = 0; y < ny; ++y)
                for (core::Index x = 0; x < nx; ++x)
                    field[z * nx * ny + y * nx + x] =
                        view.u(z * nx * ny + y * nx + x, d);

        fft3(field, nx, ny, nz);

        for (core::Index z = 0; z < nz; ++z)
        {
            const int kz = (nz == 1) ? 0
                                     : (z <= nz / 2 ? static_cast<int>(z)
                                                    : static_cast<int>(z) - static_cast<int>(nz));
            for (core::Index y = 0; y < ny; ++y)
            {
                const int ky = (y <= ny / 2 ? static_cast<int>(y)
                                            : static_cast<int>(y) - static_cast<int>(ny));
                for (core::Index x = 0; x < nx; ++x)
                {
                    const int kx = (x <= nx / 2 ? static_cast<int>(x)
                                                : static_cast<int>(x) - static_cast<int>(nx));
                    const double r = std::sqrt(
                        static_cast<double>(kx * kx + ky * ky + kz * kz));
                    const int k = static_cast<int>(r + 0.5);
                    const auto &value = field[z * nx * ny + y * nx + x];
                    shell[static_cast<std::size_t>(k)] +=
                        0.5 * std::norm(value) / (volume * volume);
                }
            }
        }
    }

    for (int k = 0; k <= kmax; ++k)
        out << step << ',' << k << ',' << shell[static_cast<std::size_t>(k)]
            << '\n';
}

/// Total kinetic energy of the committed moment layer.
template <class Simulation>
double kinetic_energy(Simulation &simulation, core::Index nodes, int dim)
{
    auto view = simulation.current_view();
    double ek = 0.0;
    for (core::Index i = 0; i < nodes; ++i)
    {
        double u2 = 0.0;
        for (int d = 0; d < dim; ++d)
            u2 += view.u(i, d) * view.u(i, d);
        ek += 0.5 * view.rho(i) * u2;
    }
    return ek;
}

/// Kinetic energy time series, expressed as a periodic observer.
template <class Simulation>
class KineticEnergyObserver final : public core::IObserver
{
public:
    KineticEnergyObserver(Simulation *simulation, core::Index nodes, int dim,
                          std::string path, core::Index interval)
        : simulation_(simulation), nodes_(nodes), dim_(dim),
          out_(std::move(path))
    {
        interval_ = interval;
        if (out_.good())
            out_ << "Step,KineticEnergy\n";
    }

    void process(core::Index step, int /*parity*/) const override
    {
        const double ek = kinetic_energy(*simulation_, nodes_, dim_);
        if (out_.good())
            out_ << step << ',' << ek << '\n';
    }

private:
    Simulation *simulation_;
    core::Index nodes_;
    int dim_;
    mutable std::ofstream out_;
};

/// Shell-averaged energy spectrum, expressed as a periodic observer.
template <class Simulation>
class SpectrumObserver final : public core::IObserver
{
public:
    SpectrumObserver(Simulation *simulation, core::Index nx, core::Index ny,
                     core::Index nz, int dim, std::string path,
                     core::Index interval)
        : simulation_(simulation), nx_(nx), ny_(ny), nz_(nz), dim_(dim),
          out_(std::move(path))
    {
        interval_ = interval;
        if (out_.good())
            out_ << "Step,Shell,Energy\n";
    }

    void process(core::Index step, int /*parity*/) const override
    {
        if (!out_.good())
            return;
        auto view = simulation_->current_view();
        write_spectrum(view, nx_, ny_, nz_, dim_, step, out_);
    }

private:
    Simulation *simulation_;
    core::Index nx_, ny_, nz_;
    int dim_;
    mutable std::ofstream out_;
};

/// Build one moment case for a concrete lattice.
template <class Lattice>
std::shared_ptr<core::IStepScheme> build_moment_case(
    const SimulationSpec &spec, cfg::View root, const IPhysicsModel &model,
    const preprocessing::PreprocessingResult &prep,
    SimulationAssembly &assembly, const std::string &output_dir,
    std::vector<std::shared_ptr<core::IObserver>> &observers)
{
    using Simulation =
        scheme::HOMEEngine<Lattice, core::real_t, core::real_t>;
    constexpr int dim = Lattice::D;

    const core::Index nx = spec.grid.Nx;
    const core::Index ny = spec.grid.Ny;
    const core::Index nz = spec.grid.Nz == 0 ? 1 : spec.grid.Nz;
    const core::Index nodes = nx * ny * nz;

    const double u0 = [&] {
        const double fallback =
            core::get_val_or<double>(root, "Physics.LatticeVelocity", 0.05);
        if (!spec.init.config.is_null())
            return core::get_val_or<double>(spec.init.config, "u0", fallback);
        return fallback;
    }();

    const double re = core::get_val_or<double>(root, "Physics.Re", 100.0);

    // The paper sets nu = U0 * L0 / Re with L0 = N/(2*pi) in lattice units.
    double nu = u0 * (static_cast<double>(nx) / (2.0 * kPi)) / re;
    if (const auto nu_phys = core::get_opt<double>(root, "Physics.Nu"))
    {
        const double dx = spec.grid.dx[0] > 0 ? spec.grid.dx[0] : 1.0;
        nu = *nu_phys / (dx * dx);
    }
    ASSERT_ENSURE(nu > 0.0 && 3.0 * nu + 0.5 < 2.0, ConfigValidationFailed,
                  "Physics.Re/Physics.Nu",
                  "Moment relaxation rate is outside (0, 2)");

    const core::real_t omega = static_cast<core::real_t>(1.0 / (3.0 * nu + 0.5));

    // The model must declare moment storage for this representation.  A model
    // written for distributions is rejected instead of silently ignored.
    ModelDefinition definition = model.definition();
    ASSERT_ENSURE(!definition.blocks.empty(), ConfigValidationFailed,
                  "ModelDefinition.blocks", "model declares no storage blocks");
    ASSERT_ENSURE(
        std::all_of(definition.blocks.begin(), definition.blocks.end(),
                    [](const BlockDefinition &block) {
                        return block.representation ==
                               core::RepresentationKind::Moment;
                    }),
        ConfigValidationFailed, "Physics.Representation",
        "model '" + std::string(model.name()) +
            "' does not support the Moment representation");

    // Wall geometry comes from the shared preprocessing stage.
    std::vector<std::uint8_t> solid(static_cast<std::size_t>(nodes),
                                    std::uint8_t{0});
    for (core::Index i = 0; i < nodes; ++i)
    {
        const core::NodeFlag flag = prep.flag_field.get_flag(i);
        if (flag == core::NodeFlag::SOLID_BOUNCE_BACK ||
            flag == core::NodeFlag::MOVING_WALL ||
            flag == core::NodeFlag::SOLID_CURVED)
            solid[i] = 1;
    }

    typename Simulation::grid_t grid;
    grid.nx = static_cast<int>(nx);
    grid.ny = static_cast<int>(ny);
    grid.nz = static_cast<int>(nz);

    const bool has_solid = std::any_of(
        solid.begin(), solid.end(), [](std::uint8_t s) { return s != 0; });
    grid.periodic = {spec.grid.per_x, spec.grid.per_y,
                     dim == 3 ? spec.grid.per_z : false};

    std::vector<core::SurfaceData> links;
    if (has_solid)
    {
        links = preprocessing::LinkDetector<Lattice>::detect_half_way(
            core::span<const std::uint8_t>(solid.data(), solid.size()),
            nx, ny, nz, grid.periodic);
    }

    definition.blocks.front().lattice = lattice_tag_of<Lattice>;

    assembly.nx = nx;
    assembly.ny = ny;
    assembly.nz = nz;
    assembly.per_x = grid.periodic[0];
    assembly.per_y = grid.periodic[1];
    assembly.per_z = grid.periodic[2];

    auto blocks = pipeline::StateFactory::create(assembly, definition);
    auto block_it = blocks.find(definition.blocks.front().name);
    ASSERT_ENSURE(block_it != blocks.end(), ConfigValidationFailed,
                  "ModelDefinition.blocks.name",
                  "state factory did not create the declared block");
    auto &moment_state =
        block_it->second->moment_state<dim, core::real_t, core::real_t>();

    auto simulation = std::make_unique<Simulation>(
        grid, solid, links, moment_state.shared_storage(), omega);
    Simulation *sim = simulation.get();
    switch (spec.execution.backend)
    {
    case Backend::CpuSerial:
        sim->set_backend(backend::BackendKind::CpuSerial);
        break;
    case Backend::CpuOmp:
        sim->set_backend(backend::BackendKind::CpuOmp);
        break;
    case Backend::Cuda:
        ASSERT_ENSURE(false, ConfigValidationFailed, "Execution.Backend",
                      "the Moment representation has no Cuda kernel; choose "
                      "CpuSerial or CpuOmp");
    }

    const int order = static_cast<int>(
        core::get_val_or<int64_t>(root, "Physics.ReconstructionOrder", 3));
    sim->kernel().set_reconstruction_order(order);

    const std::string dynamics =
        core::get_val_or<std::string>(root, "Physics.Dynamics", "BGK");
    if (dynamics != "BGK")
    {
        auto collision = dynamics::make_moment_collision<
            Lattice, core::real_t, core::real_t,
            opencal::dynamics::relaxation::NoSgs, false>(
            dynamics, omega, opencal::dynamics::relaxation::NoSgs{},
            core::span<const std::uint8_t>(solid.data(), solid.size()));
        if (collision)
            sim->kernel().set_collision(std::move(collision), dynamics);
        else
            OPENCAL_WARN("Moment: collision '", dynamics,
                         "' is not available for this lattice; using BGK");
    }

    const core::Vector<core::real_t, 3> body_force =
        core::get_vec_or<core::real_t, 3>(
            root, "Physics.BodyForce", core::Vector<core::real_t, 3>{});
    std::array<core::real_t, dim> body_force_dim{};
    for (int d = 0; d < dim; ++d)
        body_force_dim[d] = body_force[d];
    sim->set_body_force(body_force_dim);

    // Zone conditions other than walls (walls are carried by the cut links the
    // kernel walks).  The patch description and the name check are shared with
    // the distribution boundary path, so both representations agree on what a
    // zone means.
    for (std::size_t zi = 0; zi < prep.zones.size(); ++zi)
    {
        const auto &zd = prep.zones[zi];
        if (zd.boundary_kind.empty())
            continue;

        boundaries::validate_boundary_name(
            core::RepresentationKind::Moment, "Home", zd.boundary_kind);

        if (zd.boundary_kind == "BounceBack" || zd.boundary_kind == "MovingWall")
            continue; // handled by cut links / the wall stage

        const auto zone_nodes = prep.index_lists.get_nodes(zd.flag_type);
        if (zone_nodes.empty())
            continue;

        boundaries::moment::BoundarySpec bspec;
        static_cast<boundaries::BoundarySpec &>(bspec) =
            boundaries::make_boundary_spec(zd, zone_nodes, nx, ny, nz, dim,
                                           static_cast<std::int16_t>(zi));

        try
        {
            sim->add_boundary(zd.boundary_kind, bspec);
        }
        catch (const std::exception &error)
        {
            ASSERT_ENSURE(false, ConfigValidationFailed, "Zones.boundary",
                          std::string("zone '") + zd.name +
                              "' cannot be applied to the Moment representation: " +
                              error.what());
        }
    }

    // A representation without a convergence monitor still has to stop on a
    // non-finite state.
    assembly.divergence_probe = [sim]() {
        auto view = sim->current_view();
        if (!std::isfinite(view.rho(0)))
            return true;
        for (int d = 0; d < dim; ++d)
            if (!std::isfinite(view.u(0, d)))
                return true;
        return false;
    };

    // Paper Eq. 28: 3D Taylor-Green.  The 2D case uses the same field in the
    // x-y plane with unit transverse wavenumber.
    const bool taylor_green = spec.init.type == "TaylorGreenVortex";
    const bool uniform_flow = spec.init.type == "UniformFlow";
    const double kx = 2.0 * kPi / static_cast<double>(nx);
    const double ky = 2.0 * kPi / static_cast<double>(ny);
    const double kz = 2.0 * kPi / static_cast<double>(nz);

    // UniformFlow: prescribed velocity with an optional transverse perturbation
    // expressed in lattice units — uy += amplitude * sin(wavenumber * y_index).
    const core::Vector<core::real_t, 3> uniform_velocity =
        core::get_vec_or<core::real_t, 3>(spec.init.config, "velocity",
                                          core::Vector<core::real_t, 3>{});
    const double perturbation_amplitude =
        core::get_val_or<double>(spec.init.config, "perturbation_amplitude", 0.0);
    const double perturbation_wavenumber =
        core::get_val_or<double>(spec.init.config, "perturbation_wavenumber", 0.0);

    sim->initialize([&](int gx, int gy, int gz, auto view, core::Index idx) {
        view.set_rho(idx, 1.0);
        const double x = kx * gx;
        const double y = ky * gy;
        const double z = kz * gz;

        if (taylor_green)
        {
            if constexpr (dim == 2)
            {
                view.set_u(idx, 0, u0 * std::sin(x) * std::cos(y));
                view.set_u(idx, 1, -u0 * std::cos(x) * std::sin(y));
            }
            else
            {
                const double sx = std::sin(x), cx = std::cos(x);
                const double sy = std::sin(y), cy = std::cos(y);
                const double sz = std::sin(z), cz = std::cos(z);
                view.set_u(idx, 0, u0 * cx * sy * sz);
                view.set_u(idx, 1, -u0 * sx * cy * sz * 0.5);
                view.set_u(idx, 2, -u0 * sx * sy * cz * 0.5);
            }
        }
        else if (uniform_flow)
        {
            for (int d = 0; d < dim && d < 3; ++d)
                view.set_u(idx, d, uniform_velocity[d]);
            if constexpr (dim >= 2)
                view.set_u(idx, 1,
                           uniform_velocity[1] +
                               perturbation_amplitude *
                                   std::sin(perturbation_wavenumber *
                                            static_cast<double>(gy)));
        }
        else
        {
            for (int d = 0; d < dim; ++d)
                view.set_u(idx, d, 0.0);
        }

        for (int c = 0; c < opencal::representation::moment::MomentLayout<dim>::n_pi; ++c)
            view.set_pi(idx, c, 0.0);
    });

    // Observation is expressed as observers so the driver never knows which
    // representation produced the state.
    for (const auto &obs : spec.execution.observers)
    {
        const core::Index interval = static_cast<core::Index>(
            core::get_val_or<int64_t>(obs.config, "interval",
                                      spec.execution.log_interval));
        const std::string path =
            output_dir + "/" +
            core::get_val_or<std::string>(obs.config, "output_path",
                                          obs.type + ".csv");
        if (obs.type == "KineticEnergy")
        {
            observers.push_back(std::make_shared<KineticEnergyObserver<Simulation>>(
                sim, nodes, dim, path, interval));
        }
        else if (obs.type == "KineticEnergySpectrum")
        {
            observers.push_back(std::make_shared<SpectrumObserver<Simulation>>(
                sim, nx, ny, nz, dim, path, interval));
        }
        else
        {
            OPENCAL_WARN("Moment: observer '", obs.type,
                         "' is not available for this representation");
        }
    }

    OPENCAL_INFO("Moment engine: ", static_cast<long long>(nx), "x",
                 static_cast<long long>(ny), "x", static_cast<long long>(nz),
                 " lattice=", Lattice::Q, " order=", order,
                 " collision=", sim->kernel().collision_name(),
                 " omega=", omega, " periodic=", grid.periodic[0],
                 grid.periodic[1], grid.periodic[2],
                 " solid=", static_cast<long long>(
                                std::count(solid.begin(), solid.end(),
                                           std::uint8_t{1})),
                 " links=", static_cast<long long>(links.size()));

    return std::make_shared<
        scheme::MomentScheme<Lattice, core::real_t, core::real_t>>(
        std::move(simulation));
}

} // namespace

namespace pipeline
{

SchemeBuildResult build_moment_scheme(SchemeBuildContext &ctx)
{
    const SimulationSpec &spec = ctx.spec;
    cfg::View root = ctx.root;
    const IPhysicsModel &model = ctx.model;
    const preprocessing::PreprocessingResult &prep = ctx.prep;
    SimulationAssembly &assembly = ctx.assembly;
    const std::string &output_dir = ctx.output_dir;

    SchemeBuildResult build;

    const int dim = spec.grid.Nz <= 1 ? 2 : 3;
    LatticeTag tag = dim == 2 ? LatticeTag::D2Q9 : LatticeTag::D3Q27;

    const std::string requested =
        core::get_val_or<std::string>(root, "Physics.Lattice", "");
    if (!requested.empty())
    {
        if (requested == "D2Q9")
            tag = LatticeTag::D2Q9;
        else if (requested == "D3Q19")
            tag = LatticeTag::D3Q19;
        else if (requested == "D3Q27")
            tag = LatticeTag::D3Q27;
        else
            ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Lattice",
                          "Moment supports D2Q9/D3Q19/D3Q27, got '" +
                              requested + "'");
        ASSERT_ENSURE(lattice_d(tag) == dim, ConfigValidationFailed,
                      "Physics.Lattice",
                      "lattice dimension does not match the grid");
    }

    switch (tag)
    {
    case LatticeTag::D2Q9:
        build.scheme = build_moment_case<core::lattice::D2Q9>(
            spec, root, model, prep, assembly, output_dir, build.observers);
        break;
    case LatticeTag::D3Q19:
        build.scheme = build_moment_case<core::lattice::D3Q19>(
            spec, root, model, prep, assembly, output_dir, build.observers);
        break;
    case LatticeTag::D3Q27:
        build.scheme = build_moment_case<core::lattice::D3Q27>(
            spec, root, model, prep, assembly, output_dir, build.observers);
        break;
    default:
        ASSERT_ENSURE(false, ConfigValidationFailed, "Physics.Lattice",
                      "unsupported lattice for the Moment representation");
    }
    return build;
}

} // namespace pipeline

} // namespace opencal
