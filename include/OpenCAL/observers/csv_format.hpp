#pragma once
// ============================================================================
//  csv_format.hpp — CSV 数值格式化的单一定义
// ============================================================================
//
//  CSV 必须与 std::ostream 的默认输出逐字节一致，否则历史基线文件全部失效：
//    - 未设置 fixed 时，浮点按 general 格式、6 位有效数字（等价 printf("%.6g")）；
//    - 固定小数位场景（性能表）按 fixed、6 位小数（等价 printf("%.6f")）。
//  两种模式都把结果追加到调用方复用的缓冲区，避免每个值触发一次流格式化
//  状态机，也避免一次输出拆成多次流插入。

#include <OpenCAL/core/types.hpp>

#include <charconv>
#include <string>
#include <type_traits>

namespace opencal::observers::csv {

/// std::ostream 的默认精度，两种格式共用同一个位数。
inline constexpr int kPrecision = 6;

/// 默认格式（general），对应未设置 fixed/scientific 的 ostream。
template <class Float>
inline void append_value(std::string& out, Float value)
{
    static_assert(std::is_floating_point_v<Float>,
                  "append_value expects a floating-point type");
    char buf[64];
    const auto res = std::to_chars(buf, buf + sizeof(buf), value,
                                   std::chars_format::general, kPrecision);
    out.append(buf, res.ptr);
}

/// 固定小数位，对应 std::fixed + setprecision(6)。
template <class Float>
inline void append_fixed(std::string& out, Float value)
{
    static_assert(std::is_floating_point_v<Float>,
                  "append_fixed expects a floating-point type");
    char buf[64];
    const auto res = std::to_chars(buf, buf + sizeof(buf), value,
                                   std::chars_format::fixed, kPrecision);
    out.append(buf, res.ptr);
}

inline void append_int(std::string& out, core::Index value)
{
    char buf[24];
    const auto res = std::to_chars(buf, buf + sizeof(buf), value);
    out.append(buf, res.ptr);
}

inline void append_int(std::string& out, int value)
{
    char buf[16];
    const auto res = std::to_chars(buf, buf + sizeof(buf), value);
    out.append(buf, res.ptr);
}

/// 追加一个逗号分隔符，行拼装的常见写法。
inline void append_separator(std::string& out) { out += ','; }

} // namespace opencal::observers::csv
