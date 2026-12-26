#pragma once

#include <OpenCAL/core/types.hpp>

// real_t 为 float 时放宽测试容差，FP64 构建保持严格阈值。
inline constexpr bool kTestsUseSinglePrecision = sizeof(opencal::core::real_t) == sizeof(float);
inline constexpr double kTestToleranceExact = kTestsUseSinglePrecision ? 1e-5 : 1e-15;
inline constexpr double kTestTolerance = kTestsUseSinglePrecision ? 1e-5 : 1e-12;
inline constexpr double kTestToleranceWide = kTestsUseSinglePrecision ? 1e-5 : 1e-9;
inline constexpr double kTestToleranceMedium = kTestsUseSinglePrecision ? 1e-5 : 1e-10;
