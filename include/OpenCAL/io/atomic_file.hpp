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
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// minwindef.h 把 near/far 定义为空宏，会破坏其后包含的头文件中的同名标识符
// （如 BVH::near），包含后立即撤销，避免污染后续头文件。
#ifdef near
#undef near
#endif
#ifdef far
#undef far
#endif
#endif

namespace opencal::io
{

    /// 用临时文件替换最终路径。
    inline bool replace_file(const std::string &path, const std::string &temp)
    {
#ifdef _WIN32
        // Windows 的 rename 不能覆盖已存在的文件；用 MoveFileEx 的替换语义，
        // 而不是「先删再改名」——后者会让目标短暂不存在。
        return MoveFileExA(temp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
#else
        return std::rename(temp.c_str(), path.c_str()) == 0;
#endif
    }

    /// 把整段文本写到最终路径：临时名落盘后原子替换。
    ///
    /// 与 CheckpointManager::save_to_path 同一套写法：先 flush 并检查流状态，
    /// 再 close 并检查关闭是否成功；任何一步失败都删掉临时文件并返回 false。
    /// 不检查就 rename，会把「写到一半被截断」的小文件当成完整产物发布出去。
    ///
    /// 固定按二进制打开，文本产物在各平台都写 LF：CI 用 Python 读取 CSV（通用
    /// 换行），换行统一后同一算例在不同平台的产物可以逐字节比较。
    inline bool write_text_file_atomic(const std::string &path, const std::string &body)
    {
        const std::string temp = path + ".tmp";
        {
            std::ofstream out(temp, std::ios::binary | std::ios::trunc);
            if (!out.is_open())
            {
                OPENCAL_ERROR("atomic_file: cannot write ", temp);
                return false;
            }

            out.write(body.data(), static_cast<std::streamsize>(body.size()));
            out.flush();
            if (!out.good())
            {
                OPENCAL_ERROR("atomic_file: stream error while writing ", temp, " — discarded");
                out.close();
                std::error_code ec;
                std::filesystem::remove(temp, ec);
                return false;
            }

            out.close();
            if (out.fail())
            {
                // 关闭时的刷盘失败同样不能放过：此时 rename 会把残缺文件发布出去。
                OPENCAL_ERROR("atomic_file: close failed for ", temp, " — discarded");
                std::error_code ec;
                std::filesystem::remove(temp, ec);
                return false;
            }
        }

        if (!replace_file(path, temp))
        {
            OPENCAL_ERROR("atomic_file: cannot publish ", path);
            std::error_code ec;
            std::filesystem::remove(temp, ec);
            return false;
        }
        return true;
    }

} // namespace opencal::io
