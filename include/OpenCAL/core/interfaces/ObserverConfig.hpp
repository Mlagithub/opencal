#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/math/vector.hpp>
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <string>
#include <vector>
#include <optional>

namespace opencal::core {

/// 公共配置基类 — 所有 Observer 共享。
/// 特有参数通过派生结构体传递，lambda 内部 downcast 还原。
struct ObserverConfig {
    core::Index interval        = 100;
    std::string output_path;

    virtual ~ObserverConfig() = default;
};

// ── 需要 MacroView 的 Observer ──
struct MacroObserverConfig : ObserverConfig {
    const domain::MacroView* macro = nullptr;
};

struct GridObserverConfig : MacroObserverConfig {
    core::Index Nx = 0, Ny = 0, Nz = 1;
};

// ── 单点探针 ──
struct PointProbeConfig : MacroObserverConfig {
    core::Index probe_idx = 0;
};

// ── 网格级（需要 Nx,Ny,Nz）──
struct EnstrophyConfig : GridObserverConfig {};
struct TimeAveragedFieldConfig : GridObserverConfig {
    core::Index start_step = 0;
};
struct CuttingPlaneConfig : GridObserverConfig {
    int plane_axis = 2;
    core::Index plane_pos = 0;
};

// ── 基于 PdfView 的 Observer ──
struct PdfObserverConfig : ObserverConfig {
    const void* pdfs = nullptr;  // 类型擦除，lambda 内部 static_cast
};

struct ForceCoefficientsConfig : PdfObserverConfig {
    std::vector<core::Index> boundary_indices;
    core::Vector<core::real_t, 3> flow_dir{1, 0, 0};
    core::real_t ref_area   = 1.0;
    core::real_t ref_vel    = 1.0;
};

struct MomentumExchangeConfig : PdfObserverConfig {
    std::vector<core::Index> boundary_indices;
};

// ── 索引列表类 ──
struct NodeListObserverConfig : MacroObserverConfig {
    std::vector<core::Index> node_list;
    const domain::FlagField* flag_field = nullptr;
};

struct MassFlowRateConfig : NodeListObserverConfig {
    int normal_dir = 0;
};

struct FlowRateConfig : NodeListObserverConfig {
    core::Vector<core::real_t, 3> normal{1, 0, 0};
    core::real_t face_area = 1.0;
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
