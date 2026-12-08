#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <string>
#include <vector>

namespace opencal::core {

/// 公共配置基类 — 所有 Observer 共享。
/// 特有参数通过派生结构体传递，lambda 内部 downcast 还原。
struct ObserverConfig {
    core::Index interval        = 100;
    std::string output_path;

    virtual ~ObserverConfig() = default;
};

// ── 性能监控 ──
struct PerformanceObserverConfig : ObserverConfig {
    void* reg = nullptr;                 ///< pipeline::PerformanceRegistry* (opaque to avoid dependency)
    core::Index num_nodes = 0;
};

// ── 纯信号处理（不需场数据）──
struct StrouhalNumberConfig : ObserverConfig {
    core::real_t ref_length = 1.0;
    core::real_t ref_vel    = 1.0;
    core::Index window_size = 500;
};

} // namespace opencal::core
