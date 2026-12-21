#pragma once
// ============================================================================
//  atomic_file.hpp — 最终路径的原子可见替换
// ============================================================================
//
//  读方可能在任何时刻列举输出目录：文件要么不存在，要么内容是完整的。因此整
//  文件产物先写同目录下的临时名，再一次性替换到最终名；直接截断写会让读方看到
//  半份 XML，而「先删再改名」会重新引入文件消失的窗口。
//
//  临时名与最终名必须在同一目录、同一文件系统内，否则 rename 不是原子操作。

#include <OpenCAL/io/logger.hpp>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>

#ifdef _WIN32
#include <windows.h>
#endif

namespace opencal::io {

/// 用临时文件替换最终路径。
inline bool replace_file(const std::string& path, const std::string& temp)
{
#ifdef _WIN32
    // Windows 的 rename 不能覆盖已存在的文件；用 MoveFileEx 的替换语义，
    // 而不是「先删再改名」——后者会让目标短暂不存在。
    return MoveFileExA(temp.c_str(), path.c_str(),
                       MOVEFILE_REPLACE_EXISTING) != 0;
#else
    return std::rename(temp.c_str(), path.c_str()) == 0;
#endif
}

/// 把整段文本写到最终路径：临时名落盘后原子替换。
inline bool write_text_file_atomic(const std::string& path,
                                   const std::string& body)
{
    const std::string temp = path + ".tmp";
    {
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        if (!out.is_open())
            return false;
        out.write(body.data(), static_cast<std::streamsize>(body.size()));
        if (!static_cast<bool>(out))
            return false;
    }
    if (!replace_file(path, temp)) {
        std::error_code ec;
        std::filesystem::remove(temp, ec);
        return false;
    }
    return true;
}

} // namespace opencal::io
