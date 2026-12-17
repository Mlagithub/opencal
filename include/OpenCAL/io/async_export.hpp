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
 *     逐字节相同。保序通道不看负载阈值也不受在途上限约束：一旦某一步的行
 *     已经排队，后一步的行插到它前面就会破坏可复现性。
 *
 * 负载阈值：小于阈值的任务在调用线程同步执行，小 CSV 这类写入不值得付排队
 * 与唤醒的开销。`num_threads == 0` 表示完全同步：所有任务都在调用线程执行。
 *
 * 背压：在途任务的 staging 字节数有上限，超过上限的普通任务改为在调用线程
 * 同步执行。快照间隔调小、网格又大时，多份 staging 同时驻留会把内存吃光，
 * 而在调用线程多写一份只是把耗时挪回主线程，不会丢数据，也不会死锁。
 *
 * 失败传播：任务抛出的异常被记录（步号 + 首个失败）而不是吞掉；`drain()` 在
 * 主线程打印带步号的 ERROR 并按任务声明的策略决定结果——`Fatal` 让 `drain()`
 * 返回 false（调用方据此让运行失败），`NonFatal` 只记账（该份输出作废，运行
 * 继续）。worker 内不打日志：同一条消息由主线程在 drain 时统一输出。
 */
class AsyncExportQueue {
public:
    /// 任务失败后如何影响运行。
    enum class FailurePolicy {
        /// 该输出是本次运行的一部分，丢失即视为运行失败。
        Fatal,
        /// 该快照本身是可选的（例如断点），作废后运行继续。
        NonFatal
    };

    /**
     * @param num_threads        后台线程数，0 表示同步执行。
     * @param threshold_bytes    低于此负载的普通任务在调用线程同步执行。
     * @param max_pending_bytes  在途 staging 字节上限，超出时普通任务改为同步执行。
     */
    explicit AsyncExportQueue(int num_threads = 1,
                              std::size_t threshold_bytes = 1u << 20,
                              std::size_t max_pending_bytes = 512u << 20)
        : threshold_(threshold_bytes),
          max_pending_bytes_(max_pending_bytes),
          async_(num_threads > 0)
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
                /*ordered=*/false, FailurePolicy::Fatal);
    }

    /// 带种类标签的重载：标签只用于 drain 日志里的任务集合审计，不参与调度。
    void submit(core::Index step, std::size_t payload_bytes, const char* label,
                std::function<void()> task)
    {
        submit(step, payload_bytes, label, std::move(task), FailurePolicy::Fatal);
    }

    /// 声明失败策略的重载：`NonFatal` 只让本份输出作废，不改变运行结果。
    void submit(core::Index step, std::size_t payload_bytes,
                std::function<void()> task, FailurePolicy policy)
    {
        enqueue(step, payload_bytes, std::string{}, std::move(task),
                /*ordered=*/false, policy);
    }

    /// 声明失败策略的重载：`NonFatal` 只让本份输出作废，不改变运行结果。
    void submit(core::Index step, std::size_t payload_bytes, const char* label,
                std::function<void()> task, FailurePolicy policy)
    {
        enqueue(step, payload_bytes, std::string(label ? label : ""),
                std::move(task), /*ordered=*/false, policy);
    }

    /// 提交追加型输出任务：保证按提交顺序执行。
    void submit_ordered(core::Index step, std::size_t payload_bytes,
                        std::function<void()> task)
    {
        enqueue(step, payload_bytes, std::string{}, std::move(task),
                /*ordered=*/true, FailurePolicy::Fatal);
    }

    void submit_ordered(core::Index step, std::size_t payload_bytes,
                        const char* label, std::function<void()> task)
    {
        submit_ordered(step, payload_bytes, label, std::move(task),
                       FailurePolicy::Fatal);
    }

    void submit_ordered(core::Index step, std::size_t payload_bytes,
                        std::function<void()> task, FailurePolicy policy)
    {
        enqueue(step, payload_bytes, std::string{}, std::move(task),
                /*ordered=*/true, policy);
    }

    void submit_ordered(core::Index step, std::size_t payload_bytes,
                        const char* label, std::function<void()> task,
                        FailurePolicy policy)
    {
        enqueue(step, payload_bytes, std::string(label ? label : ""),
                std::move(task), /*ordered=*/true, policy);
    }

    /**
     * 等待全部任务结束。
     * @return false 表示至少有一个 `Fatal` 任务失败（已打印 ERROR）；
     *         `NonFatal` 失败只记入摘要，仍返回 true。
     */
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

    /// 是否有任务失败（含 `NonFatal`）。
    bool failed() const
    {
        std::lock_guard<std::mutex> lock(error_mutex_);
        return fatal_failed_ || nonfatal_failures_ > 0;
    }

    /// 首个失败的步号：`Fatal` 优先，否则取首个 `NonFatal`。
    core::Index failure_step() const
    {
        std::lock_guard<std::mutex> lock(error_mutex_);
        return fatal_failed_ ? failure_step_ : nonfatal_step_;
    }

    /// 后台线程执行完的任务数（测试与日志用）。
    std::uint64_t executed_tasks() const { return executed_.load(); }
    /// 在调用线程同步执行的任务数。
    std::uint64_t inline_tasks() const { return inline_.load(); }
    /// 在调用线程同步写掉的 payload 字节数：阈值与背压策略是否生效的度量。
    std::uint64_t inline_bytes() const { return inline_bytes_.load(); }
    /// 真正进入队列的任务数。
    std::uint64_t queued_tasks() const { return queued_.load(); }
    /// 当前在途 staging 的字节数。
    std::uint64_t pending_bytes() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return pending_bytes_;
    }

private:
    struct Item {
        core::Index step = 0;
        FailurePolicy policy = FailurePolicy::Fatal;
        std::size_t payload_bytes = 0;
        std::function<void()> task;
    };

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
                 std::string label, std::function<void()> task, bool ordered,
                 FailurePolicy policy)
    {
        if (!task)
            return;

        if (!async_) {
            run_now(step, payload_bytes, std::move(label), std::move(task),
                    policy);
            return;
        }

        bool queued = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            // 保序通道既不看阈值也不受在途上限约束：小行一旦绕过队列直接写，
            // 或大行被拉到调用线程写，都会插到已排队的行之前，同输入两次运行
            // 就不再是同一份文件。
            const bool below_threshold = !ordered && payload_bytes < threshold_;
            const bool over_budget =
                !ordered && pending_bytes_ + payload_bytes > max_pending_bytes_;
            if (!below_threshold && !over_budget) {
                lane(use_ordered_lane(ordered))
                    .push(Item{step, policy, payload_bytes, std::move(task)});
                ++pending_;
                pending_bytes_ += payload_bytes;
                queued = true;
            }
        }

        if (!queued) {
            // 在调用线程写：多写一份只是把耗时挪回主线程，既不丢任务也不
            // 占更多 staging 内存。
            run_now(step, payload_bytes, std::move(label), std::move(task),
                    policy);
            return;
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
                 std::string label, std::function<void()> task,
                 FailurePolicy policy)
    {
        inline_.fetch_add(1);
        inline_bytes_.fetch_add(payload_bytes);
        {
            std::lock_guard<std::mutex> lock(label_mutex_);
            ++inline_by_label_[std::move(label)];
        }
        guard(step, policy, std::move(task));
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

            guard(item.step, item.policy, std::move(item.task));
            executed_.fetch_add(1);

            {
                std::lock_guard<std::mutex> lock(mutex_);
                --pending_;
                pending_bytes_ -= item.payload_bytes;
            }
            done_cv_.notify_all();
        }
    }

    void guard(core::Index step, FailurePolicy policy, std::function<void()> task)
    {
        try {
            task();
        } catch (const std::exception& e) {
            record_failure(step, policy, e.what());
        } catch (...) {
            record_failure(step, policy, "unknown exception");
        }
    }

    void record_failure(core::Index step, FailurePolicy policy,
                        std::string message)
    {
        std::lock_guard<std::mutex> lock(error_mutex_);
        if (policy == FailurePolicy::NonFatal) {
            if (nonfatal_failures_++ == 0) {
                nonfatal_step_ = step;
                nonfatal_message_ = std::move(message);
            }
            return;
        }
        // 只保留首个失败：后续失败通常是同一个根因的连锁反应，覆盖会丢掉
        // 真正的定位信息。
        if (fatal_failed_)
            return;
        fatal_failed_ = true;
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
        if (fatal_failed_) {
            OPENCAL_ERROR("AsyncExportQueue: write task at step ",
                          static_cast<long long>(failure_step_),
                          " failed: ", failure_message_);
            return false;
        }
        if (nonfatal_failures_ > 0) {
            // 非致命失败只让那一份快照作废：运行继续，但必须在主线程留下
            // 可定位的记录，不能悄悄少写一个文件。
            OPENCAL_ERROR("AsyncExportQueue: ", nonfatal_failures_,
                          " non-fatal write task(s) failed at step ",
                          static_cast<long long>(nonfatal_step_), ": ",
                          nonfatal_message_,
                          "; the affected snapshot(s) are discarded and the "
                          "run continues");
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
    const std::size_t max_pending_bytes_;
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
    std::size_t pending_bytes_ = 0;

    mutable std::mutex error_mutex_;
    bool fatal_failed_ = false;
    core::Index failure_step_ = 0;
    std::string failure_message_;
    std::uint64_t nonfatal_failures_ = 0;
    core::Index nonfatal_step_ = 0;
    std::string nonfatal_message_;

    mutable std::mutex label_mutex_;
    std::map<std::string, std::uint64_t> queued_by_label_;
    std::map<std::string, std::uint64_t> inline_by_label_;

    std::atomic<std::uint64_t> executed_{0};
    std::atomic<std::uint64_t> inline_{0};
    std::atomic<std::uint64_t> inline_bytes_{0};
    std::atomic<std::uint64_t> queued_{0};
};

} // namespace opencal::io
