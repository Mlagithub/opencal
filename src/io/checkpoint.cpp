// ============================================================================
//  checkpoint.cpp — checkpoint file manager
// ============================================================================

#include <OpenCAL/io/checkpoint.hpp>

#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/io/atomic_file.hpp>
#include <OpenCAL/io/logger.hpp>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

namespace opencal::io
{

    // ============================================================================
    //  CheckpointManager — file naming, retention, stream lifetime
    // ============================================================================

    CheckpointManager::CheckpointManager(std::string checkpoint_dir, int keep_count)
        : dir_(std::move(checkpoint_dir)), keep_count_(keep_count)
    {
        std::filesystem::create_directories(dir_);
    }

    bool CheckpointManager::save(core::Index step, const ICheckpointCodec &codec)
    {
        const std::string fname = path_for(step);
        const bool ok = save_to_path(fname, step, codec);
        // 保留策略放在发布成功之后：清理会列举目录，写在失败路径上只会删掉
        // 仍然有效的旧快照。
        if (ok && keep_count_ > 0)
            cleanup();
        return ok;
    }

    bool CheckpointManager::save_to_path(const std::string &filepath, core::Index step,
                                         const ICheckpointCodec &codec)
    {
        // Write beside the target and rename: a crash mid-write must not leave a
        // truncated file that the next restore would pick as the newest snapshot.
        const std::string tmp = filepath + ".tmp";
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out.is_open())
            {
                OPENCAL_ERROR("CheckpointManager: cannot write ", tmp);
                return false;
            }

            codec.write(out);
            out.flush();

            if (!out.good())
            {
                OPENCAL_ERROR("CheckpointManager: stream error while writing ", tmp,
                              " — discarded");
                out.close();
                std::error_code ec;
                std::filesystem::remove(tmp, ec);
                return false;
            }
            // 关闭阶段也可能报告写失败（例如磁盘写满时缓冲在 close 才刷出）：
            // 不检查会先替换最终文件，留下无法解析的快照。
            out.close();
            if (out.fail())
            {
                OPENCAL_ERROR("CheckpointManager: stream error while closing ", tmp,
                              " — discarded");
                std::error_code ec;
                std::filesystem::remove(tmp, ec);
                return false;
            }
        }

        // 临时文件落盘后原子替换到最终名：先删再改名会让已有快照短暂消失，
        // 期间恢复或清理都可能把它当成不存在的文件。
        if (!io::replace_file(filepath, tmp))
        {
            std::error_code ec;
            OPENCAL_ERROR("CheckpointManager: cannot publish ", filepath);
            std::filesystem::remove(tmp, ec);
            return false;
        }

        OPENCAL_INFO("Checkpoint saved: ", filepath, " (step=", step, ")");
        return true;
    }

    bool CheckpointManager::restore(ICheckpointCodec &codec)
    {
        auto cps = list();
        if (cps.empty())
        {
            OPENCAL_ERROR("CheckpointManager: no checkpoints in ", dir_);
            return false;
        }

        return restore_from(path_for(cps.back()), codec);
    }

    bool CheckpointManager::restore_from(const std::string &filepath, ICheckpointCodec &codec)
    {
        std::ifstream in(filepath, std::ios::binary);
        if (!in.is_open())
        {
            OPENCAL_ERROR("CheckpointManager: cannot read ", filepath);
            return false;
        }

        try
        {
            codec.read(in);
        }
        catch (const std::exception &ex)
        {
            OPENCAL_ERROR("CheckpointManager: ", filepath, ": ", ex.what());
            return false;
        }

        OPENCAL_INFO("Checkpoint restored: ", filepath);
        return true;
    }

    std::vector<core::Index> CheckpointManager::list() const
    {
        std::vector<core::Index> steps;
        std::string expected_suffix = ".ckpt";
        auto &mpi = communication::MpiGuard::instance();
        if (mpi.enabled())
        {
            expected_suffix = "_r" + std::to_string(mpi.rank()) + ".ckpt";
        }

        for (auto &entry : std::filesystem::directory_iterator(dir_))
        {
            std::string name = entry.path().filename().string();
            if (name.size() > expected_suffix.size() &&
                name.substr(name.size() - expected_suffix.size()) == expected_suffix)
            {
                try
                {
                    core::Index s =
                        std::stoull(name.substr(0, name.size() - expected_suffix.size()));
                    steps.push_back(s);
                }
                catch (const std::exception &ex)
                {
                    OPENCAL_WARN("CheckpointManager::list: failed to parse filename '", name,
                                 "': ", ex.what());
                }
                catch (...)
                {
                    OPENCAL_WARN("CheckpointManager::list: unknown error parsing '", name, "'");
                }
            }
        }
        std::sort(steps.begin(), steps.end());
        return steps;
    }

    std::string CheckpointManager::path_for(core::Index step) const
    {
        std::ostringstream oss;
        oss << dir_ << "/" << std::setw(12) << std::setfill('0') << step;
        // MPI: append rank suffix so ranks don't overwrite each other
        auto &mpi = communication::MpiGuard::instance();
        if (mpi.enabled())
            oss << "_r" << mpi.rank();
        oss << ".ckpt";
        return oss.str();
    }

    void CheckpointManager::cleanup()
    {
        // keep_count_ == 0 表示不设上限；这里必须与构造函数文档一致，否则
        // 每次裁剪都会把全部快照删光。
        if (keep_count_ <= 0)
            return;
        auto cps = list();
        if (static_cast<int>(cps.size()) <= keep_count_)
            return;
        int to_delete = static_cast<int>(cps.size()) - keep_count_;
        for (int i = 0; i < to_delete; ++i)
        {
            std::string path = path_for(cps[i]);
            try
            {
                std::filesystem::remove(path);
                OPENCAL_DEBUG("CheckpointManager::cleanup: removed ", path);
            }
            catch (const std::exception &ex)
            {
                OPENCAL_WARN("CheckpointManager::cleanup: failed to remove '", path,
                             "': ", ex.what());
            }
        }
    }

} // namespace opencal::io
