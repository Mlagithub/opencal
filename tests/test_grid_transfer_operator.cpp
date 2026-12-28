#include <gtest/gtest.h>

#include <OpenCAL/communication/grid_transfer_operator.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/dynamics/moment_math.hpp>
#include <OpenCAL/pipeline/grid_transfer.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace core = opencal::core;
namespace communication = opencal::communication;
namespace domain = opencal::domain;
namespace dynamics = opencal::dynamics;
namespace moment = opencal::representation::moment;
namespace pdf = opencal::representation::pdf;
namespace pipeline = opencal::pipeline;

using core::Index;
using core::real_t;

namespace
{
    constexpr double kRoundoff = std::is_same_v<real_t, float> ? 1e-5 : 1e-12;
    constexpr double kConservation = std::is_same_v<real_t, float> ? 1e-4 : 1e-11;
    constexpr double kPdfTol = std::is_same_v<real_t, float> ? 1e-4 : 1e-10;

    void expect_relative(real_t actual, real_t expected, double tolerance)
    {
        const double scale = std::max(1.0, std::abs(static_cast<double>(expected)));
        EXPECT_NEAR(static_cast<double>(actual), static_cast<double>(expected), tolerance * scale);
    }

    domain::BlockDomain make_domain(Index block_id, Index nx, Index ny, Index nz, int halo_x,
                                    int halo_y, int halo_z, Index off_x, Index off_y, Index off_z,
                                    int level, bool periodic_x, bool periodic_y, bool periodic_z)
    {
        return domain::BlockDomain(block_id, nx, ny, nz, halo_x, halo_y, halo_z, off_x, off_y,
                                   off_z, level, periodic_x, periodic_y, periodic_z);
    }

    communication::GridTransferGrid make_transfer_grid(const domain::BlockDomain &block_domain,
                                                       const std::vector<std::uint8_t> &solid)
    {
        communication::GridTransferGrid grid;
        grid.domain = &block_domain;
        if (!solid.empty())
            grid.solid = core::span<const std::uint8_t>(solid.data(), solid.size());
        return grid;
    }

    template <int D, class MacroT, class PiT>
    communication::GridTransferMomentField make_transfer_field(
        moment::MomentView<D, MacroT, PiT> &view)
    {
        static_assert(std::is_same_v<MacroT, real_t> && std::is_same_v<PiT, real_t>,
                      "grid transfer tests use compute-precision moment storage");
        communication::GridTransferMomentField field;
        field.macro = view.macro_data();
        field.pi = view.pi_data();
        field.num_nodes = view.num_nodes();
        field.macro_stride = view.macro_stride();
        field.pi_stride = view.pi_stride();
        field.dim = D;
        field.n_pi = moment::MomentLayout<D>::n_pi;
        return field;
    }

    template <int D, class View>
    void fill_uniform(View &view, real_t rho, const std::array<real_t, D> &velocity, real_t pi)
    {
        constexpr int n_pi = moment::MomentLayout<D>::n_pi;
        for (Index node = 0; node < view.num_nodes(); ++node)
        {
            view.set_rho(node, rho);
            for (int axis = 0; axis < D; ++axis)
                view.set_u(node, axis, velocity[axis]);
            for (int component = 0; component < n_pi; ++component)
                view.set_pi(node, component, pi);
        }
    }

    struct Totals
    {
        real_t mass = 0;
        std::array<real_t, 3> momentum{0, 0, 0};
    };

    template <int D, class View> Totals compute_totals(const View &view)
    {
        Totals totals;
        for (Index node = 0; node < view.num_nodes(); ++node)
        {
            const real_t rho = view.rho(node);
            totals.mass += rho;
            for (int axis = 0; axis < D; ++axis)
                totals.momentum[axis] += rho * view.u(node, axis);
        }
        return totals;
    }

    struct SineField
    {
        static real_t rho(real_t x, real_t y)
        {
            return real_t(1) + real_t(0.2) * std::sin(x) * std::cos(y);
        }

        static real_t ux(real_t x, real_t y)
        {
            return real_t(0.05) * std::cos(x) * std::sin(y);
        }

        static real_t uy(real_t x, real_t y)
        {
            return -real_t(0.05) * std::sin(x) * std::cos(y);
        }

        static real_t pi(real_t x, real_t y, int component)
        {
            if (component == 0)
                return real_t(0.01) * std::sin(x) * std::cos(y);
            if (component == 1)
                return real_t(0.008) * std::cos(x) * std::sin(y);
            return -real_t(0.01) * std::sin(x) * std::cos(y);
        }
    };

    struct LinearField
    {
        static real_t rho(real_t, real_t)
        {
            return real_t(1);
        }

        static real_t ux(real_t x, real_t y)
        {
            return real_t(0.05) + real_t(0.02) * x - real_t(0.01) * y;
        }

        static real_t uy(real_t x, real_t y)
        {
            return -real_t(0.02) + real_t(0.01) * x + real_t(0.03) * y;
        }

        static real_t pi(real_t x, real_t y, int component)
        {
            if (component == 0)
                return real_t(0.001) * x + real_t(0.002) * y;
            if (component == 1)
                return -real_t(0.001) * x + real_t(0.003) * y;
            return real_t(0.002) * x - real_t(0.001) * y;
        }
    };

    template <class Lattice> void check_uniform_transfer()
    {
        constexpr int D = Lattice::D;
        constexpr int n_pi = moment::MomentLayout<D>::n_pi;
        using Storage = moment::MomentStorage<D, real_t, real_t>;
        using View = moment::MomentView<D, real_t, real_t>;

        const Index nx = 4;
        const Index ny = 3;
        const Index nz = D == 3 ? Index(2) : Index(1);
        const domain::BlockDomain coarse_domain =
            make_domain(0, nx, ny, nz, 0, 0, 0, 0, 0, 0, 0, false, false, false);
        const domain::BlockDomain fine_domain = make_domain(
            1, 2 * nx, 2 * ny, D == 3 ? 2 * nz : nz, 0, 0, 0, 0, 0, 0, 1, false, false, false);

        Storage coarse_storage(coarse_domain.total_nodes());
        Storage fine_storage(fine_domain.total_nodes());
        View coarse_view(coarse_storage.current());
        View fine_view(fine_storage.current());

        std::array<real_t, D> velocity{};
        velocity[0] = real_t(0.03);
        velocity[1] = real_t(-0.02);
        if constexpr (D == 3)
            velocity[2] = real_t(0.01);

        const std::vector<std::uint8_t> no_solid;
        const auto coarse_grid = make_transfer_grid(coarse_domain, no_solid);
        const auto fine_grid = make_transfer_grid(fine_domain, no_solid);
        auto coarse_field = make_transfer_field(coarse_view);
        auto fine_field = make_transfer_field(fine_view);

        communication::ConservativeGridTransferOperator transfer(real_t(0.8), real_t(0.9));
        EXPECT_TRUE(transfer.supports(1, 2));
        EXPECT_TRUE(transfer.supports(2, 1));
        EXPECT_FALSE(transfer.supports(1, 1));
        EXPECT_FALSE(transfer.supports(2, 2));
        EXPECT_EQ(transfer.tau_coarse(), real_t(0.8));
        EXPECT_EQ(transfer.tau_fine(), real_t(0.9));

        fill_uniform<D>(coarse_view, real_t(1), velocity, real_t(0));
        fill_uniform<D>(fine_view, real_t(7), std::array<real_t, D>{}, real_t(9));
        transfer.prolongate(coarse_grid, coarse_field, fine_grid, fine_field);

        for (Index node = 0; node < fine_view.num_nodes(); ++node)
        {
            EXPECT_EQ(fine_view.rho(node), real_t(1));
            for (int axis = 0; axis < D; ++axis)
                EXPECT_EQ(fine_view.u(node, axis), velocity[axis]);
            for (int component = 0; component < n_pi; ++component)
                EXPECT_EQ(fine_view.pi(node, component), real_t(0));
        }

        Storage restricted_storage(coarse_domain.total_nodes());
        View restricted_view(restricted_storage.current());
        auto restricted_field = make_transfer_field(restricted_view);
        fill_uniform<D>(restricted_view, real_t(7), std::array<real_t, D>{}, real_t(9));
        transfer.restrict(fine_grid, fine_field, coarse_grid, restricted_field);

        for (Index node = 0; node < restricted_view.num_nodes(); ++node)
        {
            EXPECT_EQ(restricted_view.rho(node), real_t(1));
            for (int axis = 0; axis < D; ++axis)
                EXPECT_EQ(restricted_view.u(node, axis), velocity[axis]);
            for (int component = 0; component < n_pi; ++component)
                EXPECT_EQ(restricted_view.pi(node, component), real_t(0));
        }

        const real_t coarse_pi = real_t(0.05);
        const real_t pi_scale = real_t(0.9) / real_t(0.8);
        fill_uniform<D>(coarse_view, real_t(1), velocity, coarse_pi);
        fill_uniform<D>(fine_view, real_t(7), std::array<real_t, D>{}, real_t(9));
        transfer.prolongate(coarse_grid, coarse_field, fine_grid, fine_field);

        for (Index node = 0; node < fine_view.num_nodes(); ++node)
        {
            EXPECT_EQ(fine_view.rho(node), real_t(1));
            for (int axis = 0; axis < D; ++axis)
                EXPECT_EQ(fine_view.u(node, axis), velocity[axis]);
            for (int component = 0; component < n_pi; ++component)
                EXPECT_NEAR(fine_view.pi(node, component), coarse_pi * pi_scale, kRoundoff);
        }

        fill_uniform<D>(restricted_view, real_t(7), std::array<real_t, D>{}, real_t(9));
        transfer.restrict(fine_grid, fine_field, coarse_grid, restricted_field);
        for (Index node = 0; node < restricted_view.num_nodes(); ++node)
        {
            EXPECT_EQ(restricted_view.rho(node), real_t(1));
            for (int axis = 0; axis < D; ++axis)
                EXPECT_EQ(restricted_view.u(node, axis), velocity[axis]);
            for (int component = 0; component < n_pi; ++component)
                EXPECT_NEAR(restricted_view.pi(node, component), coarse_pi, kRoundoff);
        }
    }

    template <int D, class View> void fill_smooth(View &view, Index nx, Index ny, Index nz)
    {
        constexpr int n_pi = moment::MomentLayout<D>::n_pi;
        for (Index local_z = 0; local_z < nz; ++local_z)
        {
            for (Index local_y = 0; local_y < ny; ++local_y)
            {
                for (Index local_x = 0; local_x < nx; ++local_x)
                {
                    const Index node = core::lattice_flat_index(
                        core::LatticeIndex{static_cast<int>(local_x), static_cast<int>(local_y),
                                           static_cast<int>(local_z)},
                        static_cast<int>(nx), static_cast<int>(ny));
                    const real_t x = static_cast<real_t>(local_x) + real_t(0.5);
                    const real_t y = static_cast<real_t>(local_y) + real_t(0.5);
                    const real_t z = static_cast<real_t>(local_z) + real_t(0.5);
                    const real_t phase = real_t(0.4) * x + real_t(0.3) * y + real_t(0.2) * z;
                    const real_t rho = real_t(1) + real_t(0.15) * std::sin(phase);
                    view.set_rho(node, rho);
                    view.set_u(node, 0, real_t(0.03) * std::cos(phase));
                    view.set_u(node, 1, real_t(-0.02) * std::sin(phase));
                    if constexpr (D == 3)
                        view.set_u(node, 2, real_t(0.01) * std::cos(phase));
                    for (int component = 0; component < n_pi; ++component)
                    {
                        view.set_pi(node, component,
                                    real_t(0.01) * std::sin(phase + real_t(component + 1)));
                    }
                }
            }
        }
    }

    template <class Lattice> void check_conservation()
    {
        constexpr int D = Lattice::D;
        using Storage = moment::MomentStorage<D, real_t, real_t>;
        using View = moment::MomentView<D, real_t, real_t>;

        const Index nx = 5;
        const Index ny = 4;
        const Index nz = D == 3 ? Index(3) : Index(1);
        const domain::BlockDomain coarse_domain =
            make_domain(0, nx, ny, nz, 0, 0, 0, 0, 0, 0, 0, false, false, false);
        const domain::BlockDomain fine_domain = make_domain(
            1, 2 * nx, 2 * ny, D == 3 ? 2 * nz : nz, 0, 0, 0, 0, 0, 0, 1, false, false, false);

        Storage coarse_storage(coarse_domain.total_nodes());
        Storage fine_storage(fine_domain.total_nodes());
        View coarse_view(coarse_storage.current());
        View fine_view(fine_storage.current());

        const std::vector<std::uint8_t> no_solid;
        const auto coarse_grid = make_transfer_grid(coarse_domain, no_solid);
        const auto fine_grid = make_transfer_grid(fine_domain, no_solid);
        auto coarse_field = make_transfer_field(coarse_view);
        auto fine_field = make_transfer_field(fine_view);

        communication::ConservativeGridTransferOperator transfer(real_t(0.8), real_t(0.9));
        real_t volume_factor = real_t(1);
        for (int axis = 0; axis < D; ++axis)
            volume_factor *= real_t(2);

        fill_smooth<D>(fine_view, 2 * nx, 2 * ny, D == 3 ? 2 * nz : nz);
        fill_uniform<D>(coarse_view, real_t(7), std::array<real_t, D>{}, real_t(9));
        const Totals fine_totals = compute_totals<D>(fine_view);
        transfer.restrict(fine_grid, fine_field, coarse_grid, coarse_field);
        const Totals coarse_totals = compute_totals<D>(coarse_view);
        expect_relative(coarse_totals.mass * volume_factor, fine_totals.mass, kConservation);
        for (int axis = 0; axis < D; ++axis)
        {
            expect_relative(coarse_totals.momentum[axis] * volume_factor,
                            fine_totals.momentum[axis], kConservation);
        }

        fill_smooth<D>(coarse_view, nx, ny, nz);
        fill_uniform<D>(fine_view, real_t(7), std::array<real_t, D>{}, real_t(9));
        const Totals coarse_source_totals = compute_totals<D>(coarse_view);
        transfer.prolongate(coarse_grid, coarse_field, fine_grid, fine_field);
        const Totals prolonged_totals = compute_totals<D>(fine_view);
        expect_relative(prolonged_totals.mass, coarse_source_totals.mass * volume_factor,
                        kConservation);
        for (int axis = 0; axis < D; ++axis)
        {
            expect_relative(prolonged_totals.momentum[axis],
                            coarse_source_totals.momentum[axis] * volume_factor, kConservation);
        }
    }

    double prolongation_error(Index coarse_resolution, real_t tau_coarse, real_t tau_fine)
    {
        using Lattice = core::lattice::D2Q9;
        constexpr int D = Lattice::D;
        constexpr int n_pi = moment::MomentLayout<D>::n_pi;
        using Storage = moment::MomentStorage<D, real_t, real_t>;
        using View = moment::MomentView<D, real_t, real_t>;

        const real_t length = real_t(2) * std::acos(real_t(-1));
        const domain::BlockDomain coarse_domain = make_domain(
            0, coarse_resolution, coarse_resolution, 1, 0, 0, 0, 0, 0, 0, 0, true, true, false);
        const domain::BlockDomain fine_domain =
            make_domain(1, 2 * coarse_resolution, 2 * coarse_resolution, 1, 0, 0, 0, 0, 0, 0, 1,
                        true, true, false);
        Storage coarse_storage(coarse_domain.total_nodes());
        Storage fine_storage(fine_domain.total_nodes());
        View coarse_view(coarse_storage.current());
        View fine_view(fine_storage.current());

        const real_t coarse_spacing = length / static_cast<real_t>(coarse_resolution);
        for (Index local_y = 0; local_y < coarse_resolution; ++local_y)
        {
            for (Index local_x = 0; local_x < coarse_resolution; ++local_x)
            {
                const Index node = core::lattice_flat_index(
                    core::LatticeIndex{static_cast<int>(local_x), static_cast<int>(local_y), 0},
                    static_cast<int>(coarse_resolution), static_cast<int>(coarse_resolution));
                const real_t x = (static_cast<real_t>(local_x) + real_t(0.5)) * coarse_spacing;
                const real_t y = (static_cast<real_t>(local_y) + real_t(0.5)) * coarse_spacing;
                coarse_view.set_rho(node, SineField::rho(x, y));
                coarse_view.set_u(node, 0, SineField::ux(x, y));
                coarse_view.set_u(node, 1, SineField::uy(x, y));
                for (int component = 0; component < n_pi; ++component)
                    coarse_view.set_pi(node, component, SineField::pi(x, y, component));
            }
        }
        fill_uniform<D>(fine_view, real_t(7), std::array<real_t, D>{}, real_t(9));

        const std::vector<std::uint8_t> no_solid;
        const auto coarse_grid = make_transfer_grid(coarse_domain, no_solid);
        const auto fine_grid = make_transfer_grid(fine_domain, no_solid);
        auto coarse_field = make_transfer_field(coarse_view);
        auto fine_field = make_transfer_field(fine_view);
        communication::ConservativeGridTransferOperator transfer(tau_coarse, tau_fine);
        transfer.prolongate(coarse_grid, coarse_field, fine_grid, fine_field);

        const real_t pi_scale = tau_fine / tau_coarse;
        const Index fine_resolution = 2 * coarse_resolution;
        const real_t fine_spacing = length / static_cast<real_t>(fine_resolution);
        double squared_error = 0;
        for (Index local_y = 0; local_y < fine_resolution; ++local_y)
        {
            for (Index local_x = 0; local_x < fine_resolution; ++local_x)
            {
                const Index node = core::lattice_flat_index(
                    core::LatticeIndex{static_cast<int>(local_x), static_cast<int>(local_y), 0},
                    static_cast<int>(fine_resolution), static_cast<int>(fine_resolution));
                const real_t x = (static_cast<real_t>(local_x) + real_t(0.5)) * fine_spacing;
                const real_t y = (static_cast<real_t>(local_y) + real_t(0.5)) * fine_spacing;
                const double rho_error =
                    static_cast<double>(fine_view.rho(node) - SineField::rho(x, y));
                const double ux_error =
                    static_cast<double>(fine_view.u(node, 0) - SineField::ux(x, y));
                const double uy_error =
                    static_cast<double>(fine_view.u(node, 1) - SineField::uy(x, y));
                squared_error += rho_error * rho_error + ux_error * ux_error + uy_error * uy_error;
                for (int component = 0; component < n_pi; ++component)
                {
                    const double pi_error = static_cast<double>(
                        fine_view.pi(node, component) - pi_scale * SineField::pi(x, y, component));
                    squared_error += pi_error * pi_error;
                }
            }
        }
        const double component_count = static_cast<double>(1 + D + n_pi);
        return std::sqrt(squared_error /
                         (static_cast<double>(fine_domain.total_nodes()) * component_count));
    }

    double restriction_error(Index coarse_resolution, real_t tau_coarse, real_t tau_fine)
    {
        using Lattice = core::lattice::D2Q9;
        constexpr int D = Lattice::D;
        constexpr int n_pi = moment::MomentLayout<D>::n_pi;
        using Storage = moment::MomentStorage<D, real_t, real_t>;
        using View = moment::MomentView<D, real_t, real_t>;

        const real_t length = real_t(2) * std::acos(real_t(-1));
        const domain::BlockDomain coarse_domain = make_domain(
            0, coarse_resolution, coarse_resolution, 1, 0, 0, 0, 0, 0, 0, 0, true, true, false);
        const domain::BlockDomain fine_domain =
            make_domain(1, 2 * coarse_resolution, 2 * coarse_resolution, 1, 0, 0, 0, 0, 0, 0, 1,
                        true, true, false);
        Storage coarse_storage(coarse_domain.total_nodes());
        Storage fine_storage(fine_domain.total_nodes());
        View coarse_view(coarse_storage.current());
        View fine_view(fine_storage.current());

        const Index fine_resolution = 2 * coarse_resolution;
        const real_t fine_spacing = length / static_cast<real_t>(fine_resolution);
        for (Index local_y = 0; local_y < fine_resolution; ++local_y)
        {
            for (Index local_x = 0; local_x < fine_resolution; ++local_x)
            {
                const Index node = core::lattice_flat_index(
                    core::LatticeIndex{static_cast<int>(local_x), static_cast<int>(local_y), 0},
                    static_cast<int>(fine_resolution), static_cast<int>(fine_resolution));
                const real_t x = (static_cast<real_t>(local_x) + real_t(0.5)) * fine_spacing;
                const real_t y = (static_cast<real_t>(local_y) + real_t(0.5)) * fine_spacing;
                fine_view.set_rho(node, SineField::rho(x, y));
                fine_view.set_u(node, 0, SineField::ux(x, y));
                fine_view.set_u(node, 1, SineField::uy(x, y));
                for (int component = 0; component < n_pi; ++component)
                    fine_view.set_pi(node, component, SineField::pi(x, y, component));
            }
        }
        fill_uniform<D>(coarse_view, real_t(7), std::array<real_t, D>{}, real_t(9));

        const std::vector<std::uint8_t> no_solid;
        const auto coarse_grid = make_transfer_grid(coarse_domain, no_solid);
        const auto fine_grid = make_transfer_grid(fine_domain, no_solid);
        auto coarse_field = make_transfer_field(coarse_view);
        auto fine_field = make_transfer_field(fine_view);
        communication::ConservativeGridTransferOperator transfer(tau_coarse, tau_fine);
        transfer.restrict(fine_grid, fine_field, coarse_grid, coarse_field);

        const real_t pi_scale = tau_coarse / tau_fine;
        const real_t coarse_spacing = length / static_cast<real_t>(coarse_resolution);
        double squared_error = 0;
        for (Index local_y = 0; local_y < coarse_resolution; ++local_y)
        {
            for (Index local_x = 0; local_x < coarse_resolution; ++local_x)
            {
                const Index node = core::lattice_flat_index(
                    core::LatticeIndex{static_cast<int>(local_x), static_cast<int>(local_y), 0},
                    static_cast<int>(coarse_resolution), static_cast<int>(coarse_resolution));
                const real_t x = (static_cast<real_t>(local_x) + real_t(0.5)) * coarse_spacing;
                const real_t y = (static_cast<real_t>(local_y) + real_t(0.5)) * coarse_spacing;
                const double rho_error =
                    static_cast<double>(coarse_view.rho(node) - SineField::rho(x, y));
                const double ux_error =
                    static_cast<double>(coarse_view.u(node, 0) - SineField::ux(x, y));
                const double uy_error =
                    static_cast<double>(coarse_view.u(node, 1) - SineField::uy(x, y));
                squared_error += rho_error * rho_error + ux_error * ux_error + uy_error * uy_error;
                for (int component = 0; component < n_pi; ++component)
                {
                    const double pi_error =
                        static_cast<double>(coarse_view.pi(node, component) -
                                            pi_scale * SineField::pi(x, y, component));
                    squared_error += pi_error * pi_error;
                }
            }
        }
        const double component_count = static_cast<double>(1 + D + n_pi);
        return std::sqrt(squared_error /
                         (static_cast<double>(coarse_domain.total_nodes()) * component_count));
    }
} // namespace

TEST(GridTransfer, UniformFlowIsExactForMomentState)
{
    check_uniform_transfer<core::lattice::D2Q9>();
    check_uniform_transfer<core::lattice::D3Q19>();
}

TEST(GridTransfer, ConservesTotalMassAndMomentum)
{
    check_conservation<core::lattice::D2Q9>();
    check_conservation<core::lattice::D3Q19>();
}

TEST(GridTransfer, SmoothSineProlongationConvergesSecondOrder)
{
    const real_t tau_coarse = real_t(0.8);
    const real_t tau_fine = real_t(0.7);
    const double first = prolongation_error(8, tau_coarse, tau_fine);
    const double second = prolongation_error(16, tau_coarse, tau_fine);
    const double third = prolongation_error(32, tau_coarse, tau_fine);
    const double first_order = std::log2(first / second);
    const double second_order = std::log2(second / third);
    const double lower = std::is_same_v<real_t, float> ? 1.5 : 1.8;
    EXPECT_GT(first_order, lower);
    EXPECT_GT(second_order, lower);
    EXPECT_LT(first_order, 2.6);
    EXPECT_LT(second_order, 2.6);
}

TEST(GridTransfer, SmoothSineRestrictionConvergesSecondOrder)
{
    const real_t tau_coarse = real_t(0.8);
    const real_t tau_fine = real_t(0.7);
    const double first = restriction_error(8, tau_coarse, tau_fine);
    const double second = restriction_error(16, tau_coarse, tau_fine);
    const double third = restriction_error(32, tau_coarse, tau_fine);
    const double first_order = std::log2(first / second);
    const double second_order = std::log2(second / third);
    const double lower = std::is_same_v<real_t, float> ? 1.5 : 1.8;
    EXPECT_GT(first_order, lower);
    EXPECT_GT(second_order, lower);
    EXPECT_LT(first_order, 2.6);
    EXPECT_LT(second_order, 2.6);
}

TEST(GridTransfer, FillsHaloOverlapWithLinearField)
{
    using Lattice = core::lattice::D2Q9;
    constexpr int D = Lattice::D;
    constexpr int n_pi = moment::MomentLayout<D>::n_pi;
    using Storage = moment::MomentStorage<D, real_t, real_t>;
    using View = moment::MomentView<D, real_t, real_t>;

    const domain::BlockDomain coarse_domain =
        make_domain(0, 8, 8, 1, 2, 2, 0, 0, 0, 0, 0, false, false, false);
    const domain::BlockDomain fine_domain =
        make_domain(1, 10, 10, 1, 1, 1, 0, 0, 0, 0, 1, false, false, false);
    Storage coarse_storage(coarse_domain.total_nodes());
    Storage fine_storage(fine_domain.total_nodes());
    View coarse_view(coarse_storage.current());
    View fine_view(fine_storage.current());

    for (int local_y = 0; local_y < 8; ++local_y)
    {
        for (int local_x = 0; local_x < 8; ++local_x)
        {
            const Index node =
                core::lattice_flat_index(core::LatticeIndex{local_x, local_y, 0}, 8, 8);
            const real_t x = static_cast<real_t>(local_x - 2) + real_t(0.5);
            const real_t y = static_cast<real_t>(local_y - 2) + real_t(0.5);
            coarse_view.set_rho(node, LinearField::rho(x, y));
            coarse_view.set_u(node, 0, LinearField::ux(x, y));
            coarse_view.set_u(node, 1, LinearField::uy(x, y));
            for (int component = 0; component < n_pi; ++component)
                coarse_view.set_pi(node, component, LinearField::pi(x, y, component));
        }
    }
    fill_uniform<D>(fine_view, real_t(7), std::array<real_t, D>{}, real_t(9));

    const std::vector<std::uint8_t> no_solid;
    const auto coarse_grid = make_transfer_grid(coarse_domain, no_solid);
    const auto fine_grid = make_transfer_grid(fine_domain, no_solid);
    auto coarse_field = make_transfer_field(coarse_view);
    auto fine_field = make_transfer_field(fine_view);
    const real_t tau_coarse = real_t(0.8);
    const real_t tau_fine = real_t(0.9);
    communication::ConservativeGridTransferOperator transfer(tau_coarse, tau_fine);
    transfer.prolongate(coarse_grid, coarse_field, fine_grid, fine_field);

    const real_t pi_scale = tau_fine / tau_coarse;
    for (int local_y = 0; local_y < 10; ++local_y)
    {
        for (int local_x = 0; local_x < 10; ++local_x)
        {
            const Index node =
                core::lattice_flat_index(core::LatticeIndex{local_x, local_y, 0}, 10, 10);
            const real_t x = (static_cast<real_t>(local_x - 1) + real_t(0.5)) / real_t(2);
            const real_t y = (static_cast<real_t>(local_y - 1) + real_t(0.5)) / real_t(2);
            EXPECT_NEAR(fine_view.rho(node), LinearField::rho(x, y), kRoundoff);
            EXPECT_NEAR(fine_view.u(node, 0), LinearField::ux(x, y), kRoundoff);
            EXPECT_NEAR(fine_view.u(node, 1), LinearField::uy(x, y), kRoundoff);
            for (int component = 0; component < n_pi; ++component)
            {
                EXPECT_NEAR(fine_view.pi(node, component),
                            pi_scale * LinearField::pi(x, y, component), kRoundoff);
            }
        }
    }
}

TEST(GridTransfer, LeavesSolidNodesUntouched)
{
    using Lattice = core::lattice::D2Q9;
    constexpr int D = Lattice::D;
    constexpr int n_pi = moment::MomentLayout<D>::n_pi;
    using Storage = moment::MomentStorage<D, real_t, real_t>;
    using View = moment::MomentView<D, real_t, real_t>;

    const domain::BlockDomain coarse_domain =
        make_domain(0, 4, 4, 1, 0, 0, 0, 0, 0, 0, 0, false, false, false);
    const domain::BlockDomain fine_domain =
        make_domain(1, 8, 8, 1, 0, 0, 0, 0, 0, 0, 1, false, false, false);
    std::vector<std::uint8_t> coarse_solid(16, 0);
    std::vector<std::uint8_t> fine_solid(64, 0);
    coarse_solid[1 * 4 + 1] = 1;
    for (int local_y = 2; local_y < 4; ++local_y)
    {
        for (int local_x = 2; local_x < 4; ++local_x)
            fine_solid[local_y * 8 + local_x] = 1;
    }

    Storage coarse_storage(coarse_domain.total_nodes());
    Storage fine_storage(fine_domain.total_nodes());
    View coarse_view(coarse_storage.current());
    View fine_view(fine_storage.current());
    const std::array<real_t, D> velocity{real_t(0.02), real_t(0.01)};
    fill_uniform<D>(coarse_view, real_t(1), velocity, real_t(0));
    fill_uniform<D>(fine_view, real_t(1), velocity, real_t(0));
    for (Index node = 0; node < coarse_view.num_nodes(); ++node)
    {
        if (!coarse_solid[node])
            continue;
        coarse_view.set_rho(node, real_t(7));
        coarse_view.set_u(node, 0, real_t(6));
        coarse_view.set_u(node, 1, real_t(5));
        for (int component = 0; component < n_pi; ++component)
            coarse_view.set_pi(node, component, real_t(5));
    }
    for (Index node = 0; node < fine_view.num_nodes(); ++node)
    {
        if (!fine_solid[node])
            continue;
        fine_view.set_rho(node, real_t(9));
        fine_view.set_u(node, 0, real_t(8));
        fine_view.set_u(node, 1, real_t(7));
        for (int component = 0; component < n_pi; ++component)
            fine_view.set_pi(node, component, real_t(4));
    }

    const auto coarse_grid = make_transfer_grid(coarse_domain, coarse_solid);
    const auto fine_grid = make_transfer_grid(fine_domain, fine_solid);
    auto coarse_field = make_transfer_field(coarse_view);
    auto fine_field = make_transfer_field(fine_view);
    communication::ConservativeGridTransferOperator transfer(real_t(0.8), real_t(0.9));
    transfer.prolongate(coarse_grid, coarse_field, fine_grid, fine_field);

    for (Index node = 0; node < fine_view.num_nodes(); ++node)
    {
        if (fine_solid[node])
        {
            EXPECT_EQ(fine_view.rho(node), real_t(9));
            EXPECT_EQ(fine_view.u(node, 0), real_t(8));
            EXPECT_EQ(fine_view.u(node, 1), real_t(7));
            for (int component = 0; component < n_pi; ++component)
                EXPECT_EQ(fine_view.pi(node, component), real_t(4));
        }
        else
        {
            EXPECT_EQ(fine_view.rho(node), real_t(1));
            EXPECT_EQ(fine_view.u(node, 0), velocity[0]);
            EXPECT_EQ(fine_view.u(node, 1), velocity[1]);
            for (int component = 0; component < n_pi; ++component)
                EXPECT_EQ(fine_view.pi(node, component), real_t(0));
        }
    }

    Storage coarse_target_storage(coarse_domain.total_nodes());
    View coarse_target_view(coarse_target_storage.current());
    fill_uniform<D>(coarse_target_view, real_t(7), std::array<real_t, D>{}, real_t(9));
    auto coarse_target_field = make_transfer_field(coarse_target_view);
    transfer.restrict(fine_grid, fine_field, coarse_grid, coarse_target_field);

    for (Index node = 0; node < coarse_target_view.num_nodes(); ++node)
    {
        if (coarse_solid[node])
        {
            EXPECT_EQ(coarse_target_view.rho(node), real_t(7));
            EXPECT_EQ(coarse_target_view.u(node, 0), real_t(0));
            EXPECT_EQ(coarse_target_view.u(node, 1), real_t(0));
            for (int component = 0; component < n_pi; ++component)
                EXPECT_EQ(coarse_target_view.pi(node, component), real_t(9));
        }
        else
        {
            EXPECT_EQ(coarse_target_view.rho(node), real_t(1));
            EXPECT_EQ(coarse_target_view.u(node, 0), velocity[0]);
            EXPECT_EQ(coarse_target_view.u(node, 1), velocity[1]);
            for (int component = 0; component < n_pi; ++component)
                EXPECT_EQ(coarse_target_view.pi(node, component), real_t(0));
        }
    }
}

TEST(GridTransfer, PdfTransferMatchesMomentTransfer)
{
    using Lattice = core::lattice::D2Q9;
    constexpr int D = Lattice::D;
    constexpr int Q = Lattice::Q;
    constexpr int n_pi = moment::MomentLayout<D>::n_pi;

    const Index coarse_n = 4;
    const Index fine_n = 8;
    const domain::BlockDomain coarse_domain =
        make_domain(0, coarse_n, coarse_n, 1, 0, 0, 0, 0, 0, 0, 0, true, true, false);
    const domain::BlockDomain fine_domain =
        make_domain(1, fine_n, fine_n, 1, 0, 0, 0, 0, 0, 0, 1, true, true, false);

    std::vector<real_t> coarse_pdf_data(coarse_domain.total_nodes() * Q, real_t(0));
    std::vector<real_t> fine_pdf_data(fine_domain.total_nodes() * Q, real_t(7));
    pdf::PdfView<Lattice> coarse_pdf(coarse_pdf_data.data(), coarse_domain.total_nodes(), coarse_n,
                                     coarse_n, 1, true, true, false);
    pdf::PdfView<Lattice> fine_pdf(fine_pdf_data.data(), fine_domain.total_nodes(), fine_n, fine_n,
                                   1, true, true, false);

    const real_t length = real_t(2) * std::acos(real_t(-1));
    const real_t coarse_spacing = length / static_cast<real_t>(coarse_n);
    for (Index local_y = 0; local_y < coarse_n; ++local_y)
    {
        for (Index local_x = 0; local_x < coarse_n; ++local_x)
        {
            const Index node = core::lattice_flat_index(
                core::LatticeIndex{static_cast<int>(local_x), static_cast<int>(local_y), 0},
                static_cast<int>(coarse_n), static_cast<int>(coarse_n));
            const real_t x = (static_cast<real_t>(local_x) + real_t(0.5)) * coarse_spacing;
            const real_t y = (static_cast<real_t>(local_y) + real_t(0.5)) * coarse_spacing;
            const std::array<real_t, D> velocity{SineField::ux(x, y), SineField::uy(x, y)};
            std::array<real_t, n_pi> pi{};
            for (int component = 0; component < n_pi; ++component)
                pi[component] = SineField::pi(x, y, component);
            const auto terms = dynamics::moment_math::make_moment_terms<D>(
                SineField::rho(x, y), velocity.data(), pi.data(), /*third_order=*/false);
            for (int direction = 0; direction < Q; ++direction)
            {
                coarse_pdf.write(node, direction, 0) =
                    dynamics::moment_math::post_value<Lattice>(terms, direction);
            }
        }
    }

    const std::vector<std::uint8_t> no_solid;
    const auto coarse_grid = make_transfer_grid(coarse_domain, no_solid);
    const auto fine_grid = make_transfer_grid(fine_domain, no_solid);
    const real_t tau_coarse = real_t(0.8);
    const real_t tau_fine = real_t(0.9);
    communication::ConservativeGridTransferOperator transfer(tau_coarse, tau_fine);
    pipeline::PdfGridTransfer<Lattice> pdf_transfer(transfer);
    pdf_transfer.prolongate(coarse_grid, coarse_pdf, 0, fine_grid, fine_pdf, 0);

    std::vector<real_t> coarse_macro;
    std::vector<real_t> coarse_pi;
    communication::GridTransferMomentField coarse_field;
    pipeline::pdf_to_moment_field<Lattice>(coarse_pdf, 0, coarse_grid, coarse_macro, coarse_pi,
                                           coarse_field);
    std::vector<real_t> direct_macro(fine_domain.total_nodes() * (1 + D), real_t(0));
    std::vector<real_t> direct_pi(fine_domain.total_nodes() * n_pi, real_t(0));
    communication::GridTransferMomentField direct_field;
    direct_field.macro = direct_macro.data();
    direct_field.pi = direct_pi.data();
    direct_field.num_nodes = fine_domain.total_nodes();
    direct_field.macro_stride = fine_domain.total_nodes();
    direct_field.pi_stride = fine_domain.total_nodes();
    direct_field.dim = D;
    direct_field.n_pi = n_pi;
    transfer.prolongate(coarse_grid, coarse_field, fine_grid, direct_field);

    std::vector<real_t> fine_macro;
    std::vector<real_t> fine_pi;
    communication::GridTransferMomentField fine_field;
    pipeline::pdf_to_moment_field<Lattice>(fine_pdf, 0, fine_grid, fine_macro, fine_pi, fine_field);

    for (Index node = 0; node < fine_field.num_nodes; ++node)
    {
        EXPECT_NEAR(fine_field.rho(node), direct_field.rho(node), kPdfTol);
        for (int axis = 0; axis < D; ++axis)
            EXPECT_NEAR(fine_field.velocity(node, axis), direct_field.velocity(node, axis),
                        kPdfTol);
        for (int component = 0; component < n_pi; ++component)
            EXPECT_NEAR(fine_field.pi_component(node, component),
                        direct_field.pi_component(node, component), kPdfTol);
    }
}

TEST(GridTransfer, NodeListVariantsMatchWholeBlockAndLeaveOtherNodesUntouched)
{
    using Lattice = core::lattice::D2Q9;
    constexpr int D = Lattice::D;
    constexpr int n_pi = moment::MomentLayout<D>::n_pi;
    using Storage = moment::MomentStorage<D, real_t, real_t>;
    using View = moment::MomentView<D, real_t, real_t>;

    const domain::BlockDomain coarse_domain =
        make_domain(0, 8, 8, 1, 0, 0, 0, 0, 0, 0, 0, false, false, false);
    const domain::BlockDomain fine_domain =
        make_domain(1, 16, 16, 1, 0, 0, 0, 0, 0, 0, 1, false, false, false);
    Storage coarse_storage(coarse_domain.total_nodes());
    Storage fine_full_storage(fine_domain.total_nodes());
    Storage fine_nodes_storage(fine_domain.total_nodes());
    View coarse_view(coarse_storage.current());
    View fine_full_view(fine_full_storage.current());
    View fine_nodes_view(fine_nodes_storage.current());

    for (Index node = 0; node < coarse_view.num_nodes(); ++node)
    {
        const int lx = static_cast<int>(node % 8);
        const int ly = static_cast<int>(node / 8);
        const real_t x = static_cast<real_t>(lx) + real_t(0.5);
        const real_t y = static_cast<real_t>(ly) + real_t(0.5);
        coarse_view.set_rho(node, SineField::rho(x / real_t(8), y / real_t(8)));
        coarse_view.set_u(node, 0, SineField::ux(x / real_t(8), y / real_t(8)));
        coarse_view.set_u(node, 1, SineField::uy(x / real_t(8), y / real_t(8)));
        for (int component = 0; component < n_pi; ++component)
            coarse_view.set_pi(node, component, real_t(0));
    }
    fill_uniform<D>(fine_full_view, real_t(5), std::array<real_t, D>{}, real_t(3));
    fill_uniform<D>(fine_nodes_view, real_t(5), std::array<real_t, D>{}, real_t(3));

    const std::vector<std::uint8_t> no_solid;
    const auto coarse_grid = make_transfer_grid(coarse_domain, no_solid);
    const auto fine_grid = make_transfer_grid(fine_domain, no_solid);
    auto coarse_field = make_transfer_field(coarse_view);
    auto fine_full_field = make_transfer_field(fine_full_view);
    auto fine_nodes_field = make_transfer_field(fine_nodes_view);
    communication::ConservativeGridTransferOperator transfer(real_t(0.8), real_t(0.7));

    std::vector<Index> fine_nodes;
    for (Index node = 0; node < fine_full_view.num_nodes(); ++node)
        if (node % 3 == 0)
            fine_nodes.push_back(node);
    transfer.prolongate(coarse_grid, coarse_field, fine_grid, fine_full_field);
    transfer.prolongate_nodes(coarse_grid, coarse_field, fine_grid, fine_nodes_field, fine_nodes);

    std::vector<std::uint8_t> updated(static_cast<std::size_t>(fine_full_view.num_nodes()), 0);
    for (const Index node : fine_nodes)
        updated[static_cast<std::size_t>(node)] = 1;
    for (Index node = 0; node < fine_full_view.num_nodes(); ++node)
    {
        if (updated[static_cast<std::size_t>(node)])
        {
            EXPECT_EQ(fine_nodes_view.rho(node), fine_full_view.rho(node));
            EXPECT_EQ(fine_nodes_view.u(node, 0), fine_full_view.u(node, 0));
            EXPECT_EQ(fine_nodes_view.u(node, 1), fine_full_view.u(node, 1));
        }
        else
        {
            EXPECT_EQ(fine_nodes_view.rho(node), real_t(5));
            EXPECT_EQ(fine_nodes_view.u(node, 0), real_t(0));
            EXPECT_EQ(fine_nodes_view.pi(node, 0), real_t(3));
        }
    }

    // Restriction over a coarse node subset matches the whole-block result.
    Storage fine_source_storage(fine_domain.total_nodes());
    View fine_source(fine_source_storage.current());
    for (Index node = 0; node < fine_source.num_nodes(); ++node)
    {
        const int lx = static_cast<int>(node % 16);
        const int ly = static_cast<int>(node / 16);
        const real_t x = (static_cast<real_t>(lx) + real_t(0.5)) / real_t(16);
        const real_t y = (static_cast<real_t>(ly) + real_t(0.5)) / real_t(16);
        fine_source.set_rho(node, SineField::rho(x, y));
        fine_source.set_u(node, 0, SineField::ux(x, y));
        fine_source.set_u(node, 1, SineField::uy(x, y));
        for (int component = 0; component < n_pi; ++component)
            fine_source.set_pi(node, component, real_t(0));
    }
    auto fine_source_field = make_transfer_field(fine_source);
    Storage coarse_full_storage(coarse_domain.total_nodes());
    Storage coarse_nodes_storage(coarse_domain.total_nodes());
    View coarse_full(coarse_full_storage.current());
    View coarse_nodes(coarse_nodes_storage.current());
    fill_uniform<D>(coarse_full, real_t(2), std::array<real_t, D>{}, real_t(0));
    fill_uniform<D>(coarse_nodes, real_t(2), std::array<real_t, D>{}, real_t(0));
    auto coarse_full_field = make_transfer_field(coarse_full);
    auto coarse_nodes_field = make_transfer_field(coarse_nodes);
    std::vector<Index> coarse_nodes_list;
    for (Index node = 0; node < coarse_full.num_nodes(); ++node)
        if (node % 2 == 0)
            coarse_nodes_list.push_back(node);
    transfer.restrict(fine_grid, fine_source_field, coarse_grid, coarse_full_field);
    transfer.restrict_nodes(fine_grid, fine_source_field, coarse_grid, coarse_nodes_field,
                            coarse_nodes_list);
    std::vector<std::uint8_t> updated_coarse(static_cast<std::size_t>(coarse_full.num_nodes()), 0);
    for (const Index node : coarse_nodes_list)
        updated_coarse[static_cast<std::size_t>(node)] = 1;
    for (Index node = 0; node < coarse_full.num_nodes(); ++node)
    {
        if (updated_coarse[static_cast<std::size_t>(node)])
        {
            EXPECT_EQ(coarse_nodes.rho(node), coarse_full.rho(node));
            EXPECT_EQ(coarse_nodes.u(node, 0), coarse_full.u(node, 0));
            EXPECT_EQ(coarse_nodes.u(node, 1), coarse_full.u(node, 1));
        }
        else
        {
            EXPECT_EQ(coarse_nodes.rho(node), real_t(2));
        }
    }
}
