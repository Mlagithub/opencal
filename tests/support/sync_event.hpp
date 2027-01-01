#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>

namespace opencal::test_support
{
    /// 一次性信号：wait 阻塞到 notify 被调用或超时；超时返回 false。
    ///
    /// 并发用例用它替代忙等轮询与 sleep：等待方明确知道对方已经到达某一步，
    /// 超时只作为防挂起上界，不作为“没发生就算通过”的判据。
    class SyncEvent
    {
      public:
        void notify()
        {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                signaled_ = true;
            }
            condition_.notify_all();
        }

        bool wait_for(std::chrono::milliseconds timeout = std::chrono::seconds(10))
        {
            std::unique_lock<std::mutex> lock(mutex_);
            return condition_.wait_for(lock, timeout, [this] { return signaled_; });
        }

        bool signaled() const
        {
            std::lock_guard<std::mutex> lock(mutex_);
            return signaled_;
        }

      private:
        mutable std::mutex mutex_;
        std::condition_variable condition_;
        bool signaled_ = false;
    };

    /// 可重入的门：release 后所有等待者放行；用于阻塞后台任务直到测试断言完毕。
    class Latch
    {
      public:
        void release()
        {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                released_ = true;
            }
            condition_.notify_all();
        }

        bool wait(std::chrono::milliseconds timeout = std::chrono::seconds(10))
        {
            std::unique_lock<std::mutex> lock(mutex_);
            return condition_.wait_for(lock, timeout, [this] { return released_; });
        }

      private:
        std::mutex mutex_;
        std::condition_variable condition_;
        bool released_ = false;
    };
} // namespace opencal::test_support
