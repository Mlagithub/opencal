#include <OpenCAL/core/lattice/D2Q5.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/core/safety_guards.hpp>
#include <OpenCAL/domain/field_storage.hpp>
#include <OpenCAL/domain/grid_classifier.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_bgk.hpp>
#include <OpenCAL/dynamics/multi_distribution/thermal/thermal_equilibrium.hpp>
#include <OpenCAL/dynamics/relaxation/relaxation_kernel.hpp>
#include <OpenCAL/representation/pdf/streaming.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace opencal
{
    namespace
    {

        using TL = core::lattice::D2Q5;
        using Force = core::Vector<core::real_t, TL::D>;
        using State = dynamics::relaxation::MacroState<TL::D>;

        constexpr int kQ = TL::Q;
        constexpr int kD = TL::D;

        TEST(ThermalMacroWriter, TemperatureIsZerothMomentAndVelocityIsTheFluidOne)
        {
            const core::Index n = 4;
            domain::FieldStorage temperature_storage(n, 1);
            domain::FieldStorage macro_storage(n, 4);
            opencal::representation::pdf::ScalarView temperature(temperature_storage, 2, 2, 1);
            opencal::representation::pdf::MacroView fluid_macro(macro_storage, 2, 2, 1);

            for (core::Index idx = 0; idx < n; ++idx)
            {
                fluid_macro.ux(idx) = core::real_t(0.01) * static_cast<core::real_t>(idx);
                fluid_macro.uy(idx) = core::real_t(-0.02) * static_cast<core::real_t>(idx);
            }

            const std::array<core::real_t, kQ> g{core::real_t(0.10), core::real_t(0.20),
                                                 core::real_t(0.05), core::real_t(0.15),
                                                 core::real_t(0.30)};
            core::real_t expected_T = core::real_t(0);
            for (const auto value : g)
                expected_T += value;

            const dynamics::thermal::ThermalMacroWriter<TL> writer{temperature, fluid_macro};
            const State state = writer(g, core::Index(2), nullptr, Force{});

            EXPECT_DOUBLE_EQ(state.value, expected_T);
            EXPECT_DOUBLE_EQ(temperature(2), expected_T);
            EXPECT_DOUBLE_EQ(state.u[0], fluid_macro.ux(2));
            EXPECT_DOUBLE_EQ(state.u[1], fluid_macro.uy(2));
        }

        TEST(ThermalEquilibrium, ConservesTemperatureAndFirstMoment)
        {
            const std::array<core::real_t, kQ> temperatures{core::real_t(-0.4), core::real_t(0.1),
                                                            core::real_t(0.7), core::real_t(1.3)};
            const std::array<core::real_t, kD> velocities[3] = {
                {core::real_t(0), core::real_t(0)},
                {core::real_t(0.03), core::real_t(-0.02)},
                {core::real_t(-0.05), core::real_t(0.04)}};

            for (const core::real_t T : temperatures)
                for (const auto &u : velocities)
                {
                    core::Vector<core::real_t, kD> velocity{};
                    for (int d = 0; d < kD; ++d)
                        velocity[d] = u[d];

                    core::real_t mass = core::real_t(0);
                    core::Vector<core::real_t, kD> momentum{};
                    for (int i = 0; i < kQ; ++i)
                    {
                        const core::real_t geq = dynamics::thermal::compute_geq<TL>(i, T, velocity);
                        mass += geq;
                        for (int d = 0; d < kD; ++d)
                            momentum[d] += geq * static_cast<core::real_t>(TL::c[i][d]);
                    }

                    const core::real_t tol =
                        core::real_t(128) * std::numeric_limits<core::real_t>::epsilon();
                    EXPECT_NEAR(mass, T, tol);
                    for (int d = 0; d < kD; ++d)
                        EXPECT_NEAR(momentum[d], T * u[d], tol);
                }
        }

        TEST(ThermalGuardPolicy, MapsNonFiniteTemperatureAndMachLimitOnly)
        {
            const dynamics::thermal::ThermalGuardPolicy<TL> guard;
            const core::real_t nan = std::numeric_limits<core::real_t>::quiet_NaN();

            // The bit constants are part of the public error contract.
            EXPECT_EQ(dynamics::relaxation::ERR_NEGATIVE_DENSITY, 1ULL);
            EXPECT_EQ(dynamics::relaxation::ERR_NAN_DENSITY, 2ULL);
            EXPECT_EQ(dynamics::relaxation::ERR_MACH_EXCEEDED, 4ULL);

            // The stability mask is always active, independent of the
            // diagnostic logging option.
            EXPECT_EQ(guard(core::real_t(0.5), core::real_t(0), 0), 0ULL);
            // A negative temperature is physical and must not raise the density bit.
            EXPECT_EQ(guard(core::real_t(-3.0), core::real_t(0), 0), 0ULL);
            EXPECT_EQ(guard(nan, core::real_t(0), 0), dynamics::relaxation::ERR_NAN_DENSITY);
            EXPECT_EQ(guard(core::real_t(0.5), core::real_t(0.4), 0),
                      dynamics::relaxation::ERR_MACH_EXCEEDED);
            EXPECT_EQ(guard(nan, core::real_t(0.4), 0),
                      dynamics::relaxation::ERR_NAN_DENSITY |
                          dynamics::relaxation::ERR_MACH_EXCEEDED);
        }

        /// Drives the thermal strategies through the shared kernel: a uniform
        /// equilibrium state must be reproduced exactly, the temperature field must be
        /// written, and the stability mask must stay empty.
        TEST(ThermalKernel, UniformStateIsReproducedAndMacroIsWritten)
        {
            const core::Index nx = 2;
            const core::Index ny = 2;
            const core::Index n = nx * ny;
            domain::FieldStorage g_storage(n, kQ);
            domain::FieldStorage temperature_storage(n, 1);
            domain::FieldStorage macro_storage(n, 4);
            opencal::representation::pdf::PdfView<TL> g(g_storage, nx, ny, 1);
            opencal::representation::pdf::ScalarView temperature(temperature_storage, nx, ny, 1);
            opencal::representation::pdf::MacroView fluid_macro(macro_storage, nx, ny, 1);

            const core::real_t T0 = core::real_t(1);
            const core::real_t omega = core::real_t(1);
            for (core::Index idx = 0; idx < n; ++idx)
            {
                fluid_macro.ux(idx) = core::real_t(0);
                fluid_macro.uy(idx) = core::real_t(0);
                for (int i = 0; i < kQ; ++i)
                {
                    const core::real_t geq = dynamics::thermal::compute_geq<TL>(i, T0, Force{});
                    g.write(idx, i, 0) = geq;
                }
            }
            const domain::BlockDomain block(0, nx, ny, 1, 0, 0, 0, 0, 0, 0, 0, false, false, false);
            domain::FlagField flags(block.total_nodes());
            opencal::GridSpec spec;
            spec.Nx = nx;
            spec.Ny = ny;
            spec.Nz = 1;
            auto classified = domain::GridClassifier::classify_points(block, flags, spec);
            domain::GridClassifier::build_inner_outer<TL>(classified, nx, ny, 1);
            domain::GridClassifier::build_links<TL>(classified, block, spec);
            opencal::representation::pdf::stream_pdf_in_place<TL>(g, 0, classified.link_table);

            const dynamics::thermal::ThermalMacroWriter<TL> writer{temperature, fluid_macro};
            const dynamics::thermal::ThermalGuardPolicy<TL> guard{};
            const dynamics::thermal::ThermalCollapse<TL> collapse{omega};

            std::uint64_t err_mask = 0;
            for (core::Index idx = 0; idx < n; ++idx)
                dynamics::relaxation::gather_then_collapse_custom<TL>(g, idx, 0, writer, guard,
                                                                      collapse, err_mask);

            EXPECT_EQ(err_mask, 0ULL);
            for (core::Index idx = 0; idx < n; ++idx)
            {
                EXPECT_DOUBLE_EQ(temperature(idx), T0);
                for (int i = 0; i < kQ; ++i)
                    EXPECT_NEAR(g.read(idx, i, 1),
                                dynamics::thermal::compute_geq<TL>(i, T0, Force{}),
                                core::real_t(1e-14));
            }
        }

    } // namespace
} // namespace opencal
