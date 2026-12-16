#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/io/logger.hpp>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace opencal::io {

/**
 * @brief 后台写盘队列：主线程只交付已与模拟缓冲区脱钩的数据，写文件在后台完成。
 *
 * 观测器与检查点都不允许把指向活动模拟缓冲区的视图带进任务：主线程必须先把
 * 数据拷进任务自有的缓冲区（staging），再提交。队列只执行任务，从不读模拟
 * 状态，也不做集合通信。
 *
 * 两个通道：
 *   - 普通通道（`submit`）：任务写互不相同的文件，完成顺序不影响内容；
 *   - 保序通道（`submit_ordered`）：单个线程按提交顺序执行，供追加型输出
 *     （例如能谱的 `Step,Shell,Energy` 行）使用，保证同一输入两次运行的文件
 *     逐字节相同。
 *
 * 负载阈值：小于阈值的任务在调用线程同步执行，小 CSV 这类写入不值得付排队
 * 与唤醒的开销。`num_threads == 0` 表示完全同步：所有任务都在调用线程执行。
 *
 * 失败传播：任务抛出的异常被记录（首个失败及其步号）而不是吞掉；`drain()`
 * 在主线程打印带步号的 ERROR 并返回 false，调用方据此让运行失败。
 */
class AsyncExportQueue {
public:
    /**
     * @param num_threads     后台线程数，0 表示同步执行。
     * @param threshold_bytes 低于此负载的任务在调用线程同步执行。
     */
    explicit AsyncExportQueue(int num_threads = 1,
                              std::size_t threshold_bytes = 1u << 20)
        : threshold_(threshold_bytes), async_(num_threads > 0)
    {
        if (!async_)
            return;

        // 保序通道固定占一个线程；其余线程服务普通通道。num_threads == 1 时
        // 没有普通线程，普通任务也走保序通道（单线程本身就是 FIFO）。
        ordered_worker_ = std::thread(&AsyncExportQueue::lane_loop, this, true);
        for (int t = 1; t < num_threads; ++t)
            pool_workers_.emplace_back(&AsyncExportQueue::lane_loop, this, false);
    }

    ~AsyncExportQueue()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        work_cv_.notify_all();
        for (auto& worker : pool_workers_)
            if (worker.joinable())
                worker.join();
        if (ordered_worker_.joinable())
            ordered_worker_.join();
    }

    AsyncExportQueue(const AsyncExportQueue&) = delete;
    AsyncExportQueue& operator=(const AsyncExportQueue&) = delete;

    /// 是否真的在后台执行（`Execution.IOThreads: 0` 为 false）。
    bool asynchronous() const { return async_; }

    /**
     * @brief 提交一个写盘任务，完成顺序不受约束。
     * @param step          任务所属步号，失败日志用它定位。
     * @param payload_bytes staging 数据的字节数，决定是否值得排队。
     */
    void submit(core::Index step, std::size_t payload_bytes,
                std::function<void()> task)
    {
        enqueue(step, payload_bytes, std::string{}, std::move(task),
                /*ordered=*/false);
    }

    /// 带种类标签的重载：标签只用于 drain 日志里的任务集合审计，不参与调度。
    void submit(core::Index step, std::size_t payload_bytes, const char* label,
                std::function<void()> task)
    {
        enqueue(step, payload_bytes, std::string(label ? label : ""),
                std::move(task), /*ordered=*/false);
    }

    /// 提交追加型输出任务：保证按提交顺序执行。
    void submit_ordered(core::Index step, std::size_t payload_bytes,
                        std::function<void()> task)
    {
        enqueue(step, payload_bytes, std::string{}, std::move(task),
                /*ordered=*/true);
    }

    void submit_ordered(core::Index step, std::size_t payload_bytes,
                        const char* label, std::function<void()> task)
    {
        enqueue(step, payload_bytes, std::string(label ? label : ""),
                std::move(task), /*ordered=*/true);
    }

    /// 等待全部任务结束；返回 false 表示有任务失败（已打印 ERROR）。
    bool drain()
    {
        if (async_) {
            std::unique_lock<std::mutex> lock(mutex_);
            done_cv_.wait(lock, [this] {
                return pending_ == 0 && pool_tasks_.empty() &&
                       ordered_tasks_.empty();
            });
        }
        return report();
    }

    bool failed() const
    {
        std::lock_guard<std::mutex> lock(error_mutex_);
        return failed_;
    }

    core::Index failure_step() const
    {
        std::lock_guard<std::mutex> lock(error_mutex_);
        return failure_step_;
    }

    /// 后台线程执行完的任务数（测试与日志用）。
    std::uint64_t executed_tasks() const { return executed_.load(); }
    /// 在调用线程同步执行的任务数。
    std::uint64_t inline_tasks() const { return inline_.load(); }
    /// 在调用线程同步写掉的 payload 字节数：阈值策略是否生效的度量。
    std::uint64_t inline_bytes() const { return inline_bytes_.load(); }
    /// 真正进入队列的任务数。
    std::uint64_t queued_tasks() const { return queued_.load(); }

private:
    using Item = std::pair<core::Index, std::function<void()>>;

    std::queue<Item>& lane(bool ordered)
    {
        return ordered ? ordered_tasks_ : pool_tasks_;
    }

    /// 没有普通通道线程时（单线程或同步模式），普通任务与保序任务共用一条
    /// FIFO，避免任务提交到无人消费的队列里。
    bool use_ordered_lane(bool ordered) const
    {
        return ordered || pool_workers_.empty();
    }

    void enqueue(core::Index step, std::size_t payload_bytes,
                 std::string label, std::function<void()> task, bool ordered)
    {
        if (!task)
            return;

        if (!async_ || payload_bytes < threshold_) {
            run_now(step, payload_bytes, std::move(label), std::move(task));
            return;
        }

        {
            std::lock_guard<std::mutex> lock(mutex_);
            lane(use_ordered_lane(ordered)).emplace(step, std::move(task));
            ++pending_;
        }
        {
            std::lock_guard<std::mutex> lock(label_mutex_);
            ++queued_by_label_[std::move(label)];
        }
        queued_.fetch_add(1);
        // 两个通道共用一个条件变量：notify_one 可能唤醒另一条通道的线程，
        // 真正的消费者继续睡，任务就卡在队列里。
        work_cv_.notify_all();
    }

    void run_now(core::Index step, std::size_t payload_bytes,
                 std::string label, std::function<void()> task)
    {
        inline_.fetch_add(1);
        inline_bytes_.fetch_add(payload_bytes);
        {
            std::lock_guard<std::mutex> lock(label_mutex_);
            ++inline_by_label_[std::move(label)];
        }
        guard(step, std::move(task));
    }

    void lane_loop(bool ordered)
    {
        for (;;) {
            Item item;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                work_cv_.wait(lock, [this, ordered] {
                    return stop_ || !lane(ordered).empty();
                });
                if (lane(ordered).empty()) {
                    // 只有停止标记且队列已空时才退出：退出前不能丢任务。
                    if (stop_)
                        return;
                    continue;
                }
                item = std::move(lane(ordered).front());
                lane(ordered).pop();
            }

            guard(item.first, std::move(item.second));
            executed_.fetch_add(1);

            {
                std::lock_guard<std::mutex> lock(mutex_);
                --pending_;
            }
            done_cv_.notify_all();
        }
    }

    void guard(core::Index step, std::function<void()> task)
    {
        try {
            task();
        } catch (const std::exception& e) {
            record_failure(step, e.what());
        } catch (...) {
            record_failure(step, "unknown exception");
        }
    }

    void record_failure(core::Index step, std::string message)
    {
        std::lock_guard<std::mutex> lock(error_mutex_);
        // 只保留首个失败：后续失败通常是同一个根因的连锁反应，覆盖会丢掉
        // 真正的定位信息。
        if (failed_)
            return;
        failed_ = true;
        failure_step_ = step;
        failure_message_ = std::move(message);
    }

    /// 把「种类=次数」拼成一行，供 drain 日志审计任务集合。
    static std::string label_summary(
        const std::map<std::string, std::uint64_t>& counts)
    {
        std::string summary;
        for (const auto& [label, count] : counts) {
            if (!summary.empty())
                summary += ", ";
            summary += label.empty() ? std::string("<unlabelled>") : label;
            summary += "=" + std::to_string(count);
        }
        return summary;
    }

    bool report()
    {
        const auto executed = executed_.load();
        const auto inline_count = inline_.load();
        const auto inline_bytes = inline_bytes_.load();
        const auto queued = queued_.load();

        std::string queued_summary;
        std::string inline_summary;
        {
            std::lock_guard<std::mutex> lock(label_mutex_);
            queued_summary = label_summary(queued_by_label_);
            inline_summary = label_summary(inline_by_label_);
        }

        std::lock_guard<std::mutex> lock(error_mutex_);
        if (failed_) {
            OPENCAL_ERROR("AsyncExportQueue: write task at step ",
                          static_cast<long long>(failure_step_),
                          " failed: ", failure_message_);
            return false;
        }

        const auto threads = async_
                                 ? static_cast<long long>(pool_workers_.size()) + 1
                                 : 0;
        OPENCAL_INFO("AsyncExportQueue: drained ", executed, " background task(s), ",
                     inline_count, " synchronous write(s) (", inline_bytes,
                     " bytes), ", queued, " task(s) queued, threads=", threads);
        // 任务集合是阈值策略的验收依据：这里只应出现 snapshot / checkpoint /
        // finalize / spectrum，逐点小 CSV 从不入队。
        if (!queued_summary.empty())
            OPENCAL_INFO("AsyncExportQueue: queued kinds: ", queued_summary);
        if (!inline_summary.empty())
            OPENCAL_INFO("AsyncExportQueue: synchronous kinds: ", inline_summary);
        return true;
    }

    const std::size_t threshold_;
    const bool async_;

    std::vector<std::thread> pool_workers_;
    std::thread ordered_worker_;

    std::queue<Item> pool_tasks_;
    std::queue<Item> ordered_tasks_;

    mutable std::mutex mutex_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;

    bool stop_ = false;
    std::size_t pending_ = 0;

    mutable std::mutex error_mutex_;
    bool failed_ = false;
    core::Index failure_step_ = 0;
    std::string failure_message_;

    mutable std::mutex label_mutex_;
    std::map<std::string, std::uint64_t> queued_by_label_;
    std::map<std::string, std::uint64_t> inline_by_label_;

    std::atomic<std::uint64_t> executed_{0};
    std::atomic<std::uint64_t> inline_{0};
    std::atomic<std::uint64_t> inline_bytes_{0};
    std::atomic<std::uint64_t> queued_{0};
};

} // namespace opencal::io
