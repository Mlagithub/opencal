#pragma once

#include <OpenCAL/observers/observation_services.hpp>

#include <array>

namespace opencal::test_support
{
    /// 能谱测试的最小服务桩：只提供 stage_spectrum 的固定速度场。
    /// 所有 rank 都调用它，用来观察集合归约前后写出 rank 的差异。
    struct SpectrumStubServices final : opencal::observers::IObservationServices,
                                        opencal::observers::IMomentServices
    {
        mutable int stage_calls = 0;

        const IMomentServices *moment() const override
        {
            return this;
        }
        double kinetic_energy() const override
        {
            return 0.0;
        }
        void stage_spectrum(opencal::observers::MomentSpectrumStage &stage) const override
        {
            ++stage_calls;
            stage.nx = 4;
            stage.ny = 4;
            stage.nz = 1;
            stage.dim = 2;
            stage.velocity.assign(4 * 4 * 2, opencal::core::real_t(1));
        }
        std::array<opencal::core::real_t, 3> wall_force() const override
        {
            return {opencal::core::real_t(0), opencal::core::real_t(0),
                    opencal::core::real_t(0)};
        }
    };
} // namespace opencal::test_support
