#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>

#ifdef _WIN32
#include <process.h>
#define OPENCAL_TEST_GETPID _getpid
#else
#include <unistd.h>
#define OPENCAL_TEST_GETPID getpid
#endif

namespace opencal::test_support
{
    /// 每次调用生成进程内唯一、可并发的临时路径（不创建目录）。
    ///
    /// 路径名包含 pid、高分辨率时间戳与进程内序号，避免同机并行运行多个测试
    /// 配置（CPU/CUDA 构建同时跑 ctest）时互相删除对方的产物。
    inline std::filesystem::path make_unique_path(const std::string &tag)
    {
        static std::atomic<std::uint64_t> sequence{0};
        const auto stamp =
            static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        const std::uint64_t serial = sequence.fetch_add(1, std::memory_order_relaxed);
        const auto path = std::filesystem::temp_directory_path() /
                          ("opencal_" + tag + "_" + std::to_string(OPENCAL_TEST_GETPID()) + "_" +
                           std::to_string(stamp) + "_" + std::to_string(serial));
        std::error_code error;
        std::filesystem::remove_all(path, error);
        return path;
    }

    inline std::filesystem::path make_unique_dir(const std::string &tag)
    {
        const auto dir = make_unique_path(tag);
        std::error_code error;
        std::filesystem::create_directories(dir, error);
        return dir;
    }

    /// RAII 临时目录：构造时创建，析构时删除；断言提前失败也不会留下残留。
    class TempDir
    {
      public:
        explicit TempDir(const std::string &tag) : path_(make_unique_dir(tag)) {}

        ~TempDir()
        {
            std::error_code error;
            std::filesystem::remove_all(path_, error);
        }

        TempDir(const TempDir &) = delete;
        TempDir &operator=(const TempDir &) = delete;

        const std::filesystem::path &path() const
        {
            return path_;
        }

        std::string string() const
        {
            return path_.string();
        }

        std::filesystem::path operator/(const std::string &name) const
        {
            return path_ / name;
        }

      private:
        std::filesystem::path path_;
    };
} // namespace opencal::test_support
