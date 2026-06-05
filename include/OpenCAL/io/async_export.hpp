#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/io/logger.hpp>
#include <fstream>
#include <string>
#include <vector>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <functional>
#include <future>
#include <atomic>
#include <memory>

namespace opencal::lbm::io {

/**
 * @brief Asynchronous background I/O thread pool for non-blocking export.
 *
 * Long-running LBM simulations spend significant time writing VTK/CSV files.
 * This thread pool moves I/O to background threads so computation continues
 * without blocking on file writes.  The simulation thread submits work items
 * and continues immediately; the worker thread writes files in the background.
 *
 * Usage:
 * @code
 *   AsyncExportQueue exporter(1);  // 1 background thread
 *
 *   // In main loop:
 *   exporter.submit([&, step]() {
 *       VtkXmlWriter vti("step_" + std::to_string(step) + ".vti", ...);
 *       vti.add_scalar("density", macro.rho_data());
 *       vti.add_vector("velocity", ...);
 *       vti.write();
 *   });
 *
 *   // At end of simulation:
 *   exporter.wait_all();  // wait for pending exports
 * @endcode
 */
class AsyncExportQueue {
public:
    /**
     * @param num_threads  Number of background I/O threads (default 1).
     */
    explicit AsyncExportQueue(int num_threads = 1)
        : stop_(false), pending_(0)
    {
        for (int t = 0; t < num_threads; ++t) {
            workers_.emplace_back(&AsyncExportQueue::worker_loop, this);
        }
    }

    ~AsyncExportQueue() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    /**
     * @brief Submit a callable for background execution.
     *
     * The callable is copied/moved to the worker thread.
     * Returns immediately; the work executes asynchronously.
     */
    template <typename Func>
    void submit(Func&& func) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            tasks_.emplace(std::forward<Func>(func));
            ++pending_;
        }
        cv_.notify_one();
    }

    /**
     * @brief Submit and return a future for completion tracking.
     */
    template <typename Func>
    auto submit_with_future(Func&& func) -> std::future<decltype(func())> {
        auto task = std::make_shared<std::packaged_task<decltype(func())()>>(
            std::forward<Func>(func));
        auto future = task->get_future();
        submit([task]() { (*task)(); });
        return future;
    }

    /// Wait until all pending tasks complete.
    void wait_all() {
        std::unique_lock<std::mutex> lock(mutex_);
        done_cv_.wait(lock, [this] { return pending_ == 0 && tasks_.empty(); });
    }

    /// Number of pending (queued or in-flight) tasks.
    int pending_count() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return pending_;
    }

private:
    void worker_loop() {
        while (true) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this] { return stop_ || !tasks_.empty(); });
                if (stop_ && tasks_.empty()) return;
                task = std::move(tasks_.front());
                tasks_.pop();
            }
            try {
                task();
            } catch (const std::exception& e) {
                kp::io::error("AsyncExportQueue: task threw: ", e.what());
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                --pending_;
            }
            done_cv_.notify_all();
        }
    }

    std::vector<std::thread> workers_;
    std::queue<std::function<void()>> tasks_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::atomic<bool> stop_;
    int pending_;
};

} // namespace opencal::lbm::io
