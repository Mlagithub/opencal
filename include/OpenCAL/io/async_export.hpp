#pragma once

#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/io/artifact.hpp>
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

namespace opencal::io
{

    /**
     * @brief 后台写盘执行器：主线程只交付已与模拟缓冲区脱钩的数据，写文件在后台完成。
     *
     * 生产者不直接面对这个类，而是经 `ExportSink` 发布产物；执行器据此只接受
     * 「已分类的产物」（`StagedArtifact`），通道与失败策略都由 `ArtifactClass`
     * 的类别表决定，调用方没有机会自行指定。
     *
     * 两个通道：
     *   - 普通通道：任务写互不相同的文件，完成顺序不影响内容；
     *   - 保序通道：单个线程按提交顺序执行，供追加型产物（能谱的
     *     `Step,Shell,Energy` 行）使用，保证同一输入两次运行的文件逐字节相同。
     *     保序通道不看负载阈值，也不能回退到调用线程同步写：一旦某一步的行已经
     *     排队，后一步的行插到它前面就会破坏可复现性。它与普通通道共用同一份
     *     在途字节预算：超预算时提交方等待预算回落，而不是让 staging 无限增长。
     *
     * 负载阈值：小于阈值的普通任务在调用线程同步执行，小 CSV 这类写入不值得付排队
     * 与唤醒的开销。`num_threads == 0` 表示完全同步：所有任务都在调用线程执行。
     *
     * 背压：在途任务的 staging 字节数有上限，超过上限的普通任务改为在调用线程
     * 同步执行。快照间隔调小、网格又大时，多份 staging 同时驻留会把内存吃光，
     * 而在调用线程多写一份只是把耗时挪回主线程，不会丢数据，也不会死锁。
     *
     * 组：`open_group` 建立一组产物的计数，成员提交时登记，记录（清单）提交时
     * 冻结该组并等待「未完成成员数 == 0」再写；任一成员失败则该记录不写。只有
     * 记录允许等待组，成员任务等待组会和服务它的线程形成环。
     *
     * 失败传播：`commit` 返回 false 或抛异常都被记录（类 + 步号 + 首个路径 +
     * 原因），`drain()` 在主线程打印并按类别策略决定结果——Fatal 让 `drain()`
     * 返回 false（调用方据此让运行失败），NonFatal 只记账（该份输出作废，运行
     * 继续）。worker 内不打日志：同一条消息由主线程在 drain 时统一输出。析构时
     * 若仍有失败从未上报，会留一条 ERROR（不抛）。
     */
    class AsyncExportQueue
    {
      public:
        /**
         * @param num_threads        后台线程数，0 表示同步执行。
         * @param threshold_bytes    低于此负载的普通任务在调用线程同步执行。
         * @param max_pending_bytes  在途 staging 字节上限，超出时普通任务改为同步执行。
         */
        explicit AsyncExportQueue(int num_threads = 1, std::size_t threshold_bytes = 1u << 20,
                                  std::size_t max_pending_bytes = 512u << 20)
            : threshold_(threshold_bytes), max_pending_bytes_(max_pending_bytes),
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
            group_cv_.notify_all();
            done_cv_.notify_all();
            for (auto &worker : pool_workers_)
                if (worker.joinable())
                    worker.join();
            if (ordered_worker_.joinable())
                ordered_worker_.join();

            // 没有走到 drain 的运行（构造失败、异常退出、分段驱动后直接销毁）不会
            // 有人读失败记录；这里留一条 ERROR，否则写失败会被静默吞掉。
            if (failed() && !drained_.load())
            {
                lost_failure_reports().fetch_add(1);
                OPENCAL_ERROR("AsyncExportQueue: destroyed without drain(); the "
                              "recorded write failure was never reported");
            }
            if (dropped_.load() > 0)
                OPENCAL_WARN("AsyncExportQueue: ", dropped_.load(),
                             " artifact(s) submitted after shutdown were dropped");
        }

        AsyncExportQueue(const AsyncExportQueue &) = delete;
        AsyncExportQueue &operator=(const AsyncExportQueue &) = delete;

        /// 是否真的在后台执行（`Execution.IOThreads: 0` 为 false）。
        bool asynchronous() const
        {
            return async_;
        }

        /**
         * @brief 提交一份产物。通道由类别表决定，失败策略同理。
         */
        void submit(const StagedArtifact &artifact)
        {
            if (!artifact.commit)
                return;
            Item item;
            item.step = artifact.step;
            item.cls = artifact.cls;
            item.path = artifact.paths.empty() ? std::string{} : artifact.paths.front();
            item.payload_bytes = artifact.bytes;
            item.commit = artifact.commit;
            enqueue(std::move(item), ordered_of(artifact.cls));
        }

        // =========================================================================
        // Groups: members first, record last
        // =========================================================================

        /// 建立一组产物，返回执行器分配的组句柄。
        std::uint64_t open_group(core::Index step, std::string name)
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const std::uint64_t gid = ++next_group_id_;
            groups_.emplace(gid, GroupState{step, std::move(name)});
            return gid;
        }

        /// 提交组成员：走普通通道，失败会记在该组上。
        void submit_group_member(std::uint64_t gid, const StagedArtifact &artifact)
        {
            if (!artifact.commit)
                return;
            Item item;
            item.step = artifact.step;
            item.cls = artifact.cls;
            item.gid = gid;
            item.path = artifact.paths.empty() ? std::string{} : artifact.paths.front();
            item.payload_bytes = artifact.bytes;
            item.commit = artifact.commit;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                auto it = groups_.find(gid);
                // 组一旦被记录冻结，就不该再有成员加入：晚到的成员不会计入等待
                // 条件，记录可能已经写完，成员失败也传不到清单上。
                ASSERT_ENSURE(it == groups_.end() || !it->second.closed, OrderViolation,
                              "AsyncExportQueue",
                              "group members must be submitted before the group "
                              "record closes the group");
                if (it != groups_.end())
                    ++it->second.pending;
            }
            enqueue(std::move(item), /*ordered=*/false);
        }

        /**
         * @brief 提交组的记录（清单）：冻结该组，等成员全部结束后再写。
         *
         * 冻结发生在提交时而不是执行时：否则「主线程还没来得及封组」和「记录已经
         * 开始等」会形成竞态，等待条件也说不清是哪一个。
         */
        void submit_group_record(std::uint64_t gid, const StagedArtifact &artifact)
        {
            if (!artifact.commit)
                return;
            Item item;
            item.step = artifact.step;
            item.cls = artifact.cls;
            item.path = artifact.paths.empty() ? std::string{} : artifact.paths.front();
            item.payload_bytes = artifact.bytes;
            item.commit = [this, gid, commit = artifact.commit]() -> bool
            {
                // 组状态由作用域退出回收：commit 抛异常时也必须释放，否则等待者
                // 会永远看不到 pending == 0，后续记录的屏障就挂在死组上。
                struct Release
                {
                    AsyncExportQueue *self = nullptr;
                    std::uint64_t gid = 0;
                    ~Release()
                    {
                        {
                            std::lock_guard<std::mutex> lock(self->mutex_);
                            self->groups_.erase(gid);
                        }
                        self->group_cv_.notify_all();
                    }
                } release{this, gid};

                bool write_record = true;
                core::Index group_step = 0;
                std::string group_name;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    group_cv_.wait(lock,
                                   [this, gid]
                                   {
                                       auto it = groups_.find(gid);
                                       return it == groups_.end() || it->second.pending == 0;
                                   });
                    auto it = groups_.find(gid);
                    if (it != groups_.end())
                    {
                        group_step = it->second.step;
                        group_name = it->second.name;
                        if (it->second.failed)
                            write_record = false;
                    }
                }
                if (!write_record)
                {
                    // 成员失败时清单不写：引用缺失分片的清单比没有清单更糟。
                    // 失败本身已经按成员的策略记过账，这里只记「哪一组没写清单」。
                    record_skipped(group_name, group_step);
                    return true;
                }
                return commit();
            };
            {
                std::lock_guard<std::mutex> lock(mutex_);
                auto it = groups_.find(gid);
                if (it != groups_.end())
                {
                    it->second.closed = true;
                    it->second.has_record = true;
                }
            }
            enqueue(std::move(item), /*ordered=*/true);
        }

        /// 封组：没有未完成成员时回收组状态，避免长跑按步累积。
        void close_group(std::uint64_t gid)
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = groups_.find(gid);
            if (it == groups_.end())
                return;
            it->second.closed = true;
            // 有记录时由记录自己回收：它还要读成员的失败位。
            if (it->second.pending == 0 && !it->second.has_record)
                groups_.erase(it);
        }

        /// 当前仍存活的组条目数（单测用来确认状态被回收）。
        std::size_t open_group_count() const
        {
            std::lock_guard<std::mutex> lock(mutex_);
            return groups_.size();
        }

        /**
         * 等待全部任务结束。
         * @return false 表示至少有一个 `Fatal` 产物失败（已打印 ERROR）；
         *         `NonFatal` 失败只记入摘要，仍返回 true。
         */
        bool drain()
        {
            if (async_)
            {
                std::unique_lock<std::mutex> lock(mutex_);
                done_cv_.wait(
                    lock, [this]
                    { return pending_ == 0 && pool_tasks_.empty() && ordered_tasks_.empty(); });
            }
            drained_.store(true);
            return report();
        }

        /// 是否有产物失败（含 `NonFatal`）。
        bool failed() const
        {
            std::lock_guard<std::mutex> lock(error_mutex_);
            return fatal_failed_ || nonfatal_failures_ > 0;
        }

        /// 首个失败的步号：`Fatal` 优先，否则取首个 `NonFatal`。
        core::Index failure_step() const
        {
            std::lock_guard<std::mutex> lock(error_mutex_);
            return fatal_failed_ ? fatal_.step : nonfatal_.step;
        }

        /// 首个失败产物的类别。
        ArtifactClass failure_class() const
        {
            std::lock_guard<std::mutex> lock(error_mutex_);
            return fatal_failed_ ? fatal_.cls : nonfatal_.cls;
        }

        /// 首个失败产物的首个路径。
        std::string failure_path() const
        {
            std::lock_guard<std::mutex> lock(error_mutex_);
            return fatal_failed_ ? fatal_.path : nonfatal_.path;
        }

        /// 首个失败的失败原因（写入方给出的文本）。
        std::string failure_detail() const
        {
            std::lock_guard<std::mutex> lock(error_mutex_);
            return fatal_failed_ ? fatal_.detail : nonfatal_.detail;
        }

        /// 从未上报就析构掉的失败记录数（测试与运行期审计用）。
        static std::atomic<std::uint64_t> &lost_failure_reports()
        {
            static std::atomic<std::uint64_t> counter{0};
            return counter;
        }

        /// 后台线程执行完的任务数（测试与日志用）。
        std::uint64_t executed_tasks() const
        {
            return executed_.load();
        }
        /// 在调用线程同步执行的任务数。
        std::uint64_t inline_tasks() const
        {
            return inline_.load();
        }
        /// 在调用线程同步写掉的 payload 字节数：阈值与背压策略是否生效的度量。
        std::uint64_t inline_bytes() const
        {
            return inline_bytes_.load();
        }
        /// 真正进入队列的任务数。
        std::uint64_t queued_tasks() const
        {
            return queued_.load();
        }
        /// 已入队的产物按类别计数：异步审计的依据（同一类别是否走了后台通道）。
        std::map<ArtifactClass, std::uint64_t> queued_kinds() const
        {
            std::lock_guard<std::mutex> lock(stats_mutex_);
            return queued_by_class_;
        }
        /// 在调用线程同步写掉的产物按类别计数。
        std::map<ArtifactClass, std::uint64_t> inline_kinds() const
        {
            std::lock_guard<std::mutex> lock(stats_mutex_);
            return inline_by_class_;
        }
        /// 当前在途 staging 的字节数。
        std::uint64_t pending_bytes() const
        {
            std::lock_guard<std::mutex> lock(mutex_);
            return pending_bytes_;
        }
        /// 停止后提交而被丢弃的产物数（正常运行时为 0）。
        std::uint64_t dropped_tasks() const
        {
            return dropped_.load();
        }

      private:
        struct Item
        {
            core::Index step = 0;
            ArtifactClass cls = ArtifactClass::SnapshotPiece;
            /// 所属组；0 表示独立产物。
            std::uint64_t gid = 0;
            std::size_t payload_bytes = 0;
            std::string path;
            std::function<bool()> commit;
        };

        struct GroupState
        {
            core::Index step = 0;
            std::string name;
            std::size_t pending = 0;
            bool closed = false;
            bool failed = false;
            /// 组里是否已有记录（清单）：有则组状态由记录回收，不再由封组回收。
            bool has_record = false;
        };

        struct Failure
        {
            ArtifactClass cls = ArtifactClass::SnapshotPiece;
            core::Index step = 0;
            std::string path;
            std::string detail;
        };

        std::queue<Item> &lane(bool ordered)
        {
            return ordered ? ordered_tasks_ : pool_tasks_;
        }

        /// 没有普通通道线程时（单线程或同步模式），普通任务与保序任务共用一条
        /// FIFO，避免任务提交到无人消费的队列里。
        bool use_ordered_lane(bool ordered) const
        {
            return ordered || pool_workers_.empty();
        }

        void enqueue(Item item, bool ordered)
        {
            if (!async_)
            {
                run_now(std::move(item));
                return;
            }

            const std::size_t payload = item.payload_bytes;
            const ArtifactClass cls = item.cls;
            bool queued = false;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                if (stop_)
                {
                    ++dropped_;
                    return;
                }
                if (ordered)
                {
                    // 保序任务不能像普通任务那样回退到调用线程：那会插到已经排队
                    // 的行前面。它同样受在途字节上限约束，超限时等待预算回落；
                    // 单份负载本身超过整个预算时，在队列空闲后放行，避免死锁。
                    done_cv_.wait(lock,
                                  [&]
                                  {
                                      return stop_ ||
                                             pending_bytes_ + payload <= max_pending_bytes_ ||
                                             (pending_bytes_ == 0 && payload > max_pending_bytes_);
                                  });
                    if (!stop_)
                    {
                        lane(true).push(std::move(item));
                        ++pending_;
                        pending_bytes_ += payload;
                        queued = true;
                    }
                    else
                    {
                        ++dropped_;
                    }
                }
                else
                {
                    // 普通通道：小任务在调用线程同步执行，超预算的任务也回退到
                    // 调用线程，既不丢数据也不占更多 staging 内存。
                    const bool below_threshold = payload < threshold_;
                    const bool over_budget = pending_bytes_ + payload > max_pending_bytes_;
                    if (!below_threshold && !over_budget)
                    {
                        lane(use_ordered_lane(false)).push(std::move(item));
                        ++pending_;
                        pending_bytes_ += payload;
                        queued = true;
                    }
                }
            }

            if (!queued)
                // 在调用线程写：多写一份只是把耗时挪回主线程，既不丢任务也不
                // 占更多 staging 内存。
                run_now(std::move(item));
            else
            {
                {
                    std::lock_guard<std::mutex> lock(stats_mutex_);
                    ++queued_by_class_[cls];
                }
                // 两个通道共用一个条件变量：notify_one 可能唤醒另一条通道的线程，
                // 真正的消费者继续睡，任务就卡在队列里。
                work_cv_.notify_all();
                queued_.fetch_add(1);
            }
        }

        void run_now(Item item)
        {
            inline_.fetch_add(1);
            inline_bytes_.fetch_add(item.payload_bytes);
            {
                std::lock_guard<std::mutex> lock(stats_mutex_);
                ++inline_by_class_[item.cls];
            }
            const bool ok = execute(item);
            complete(item, ok);
        }

        /// 执行 commit，把失败转成记录。worker 与调用线程走同一条路径。
        bool execute(Item &item)
        {
            if (!item.commit)
                return true;
            try
            {
                if (item.commit())
                    return true;
                // commit 返回 false 表示「写失败，原因由写入方自己打印」；队列只补
                // 类别、步号与路径，两条失败形式因此共用同一份记账。
                record_failure(item, std::string{});
            }
            catch (const std::exception &e)
            {
                record_failure(item, e.what());
            }
            catch (...)
            {
                record_failure(item, "unknown exception");
            }
            return false;
        }

        void complete(const Item &item, bool ok)
        {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (item.gid != 0)
                {
                    auto it = groups_.find(item.gid);
                    if (it != groups_.end())
                    {
                        if (!ok)
                            it->second.failed = true;
                        if (it->second.pending > 0)
                            --it->second.pending;
                        if (it->second.closed && it->second.pending == 0 && !it->second.has_record)
                            groups_.erase(it);
                    }
                }
            }
            group_cv_.notify_all();
        }

        void lane_loop(bool ordered)
        {
            for (;;)
            {
                Item item;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    work_cv_.wait(lock,
                                  [this, ordered] { return stop_ || !lane(ordered).empty(); });
                    if (lane(ordered).empty())
                    {
                        // 只有停止标记且队列已空时才退出：退出前不能丢任务。
                        if (stop_)
                            return;
                        continue;
                    }
                    item = std::move(lane(ordered).front());
                    lane(ordered).pop();
                }

                const std::size_t payload = item.payload_bytes;
                const bool ok = execute(item);
                complete(item, ok);
                executed_.fetch_add(1);

                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    --pending_;
                    pending_bytes_ -= payload;
                }
                done_cv_.notify_all();
            }
        }

        void record_failure(const Item &item, std::string detail)
        {
            std::lock_guard<std::mutex> lock(error_mutex_);
            if (policy_of(item.cls) == FailurePolicy::NonFatal)
            {
                if (nonfatal_failures_++ == 0)
                {
                    nonfatal_.cls = item.cls;
                    nonfatal_.step = item.step;
                    nonfatal_.path = item.path;
                    nonfatal_.detail = std::move(detail);
                }
                return;
            }
            // 只保留首个失败：后续失败通常是同一个根因的连锁反应，覆盖会丢掉
            // 真正的定位信息。
            if (fatal_failed_)
                return;
            fatal_failed_ = true;
            fatal_.cls = item.cls;
            fatal_.step = item.step;
            fatal_.path = item.path;
            fatal_.detail = std::move(detail);
        }

        /// 记一笔「清单因成员失败未写」：组名与步号进收尾摘要，便于对照缺了哪一步。
        void record_skipped(const std::string &group_name, core::Index step)
        {
            std::lock_guard<std::mutex> lock(error_mutex_);
            ++skipped_records_;
            skipped_name_ = group_name;
            skipped_step_ = step;
        }

        /// 把「类别=次数」拼成一行，供 drain 日志审计任务集合。
        static std::string class_summary(const std::map<ArtifactClass, std::uint64_t> &counts)
        {
            std::string summary;
            for (const auto &[cls, count] : counts)
            {
                if (!summary.empty())
                    summary += ", ";
                summary += artifact_class_name(cls);
                summary += "=" + std::to_string(count);
            }
            return summary;
        }

        /// 失败记录的统一文案：类 + 步号 + 首个路径 + 原因。
        static std::string failure_text(const Failure &failure)
        {
            std::string text = artifact_class_name(failure.cls);
            text += " write failed at step ";
            text += std::to_string(static_cast<long long>(failure.step));
            if (!failure.path.empty())
            {
                text += " (";
                text += failure.path;
                text += ")";
            }
            if (!failure.detail.empty())
            {
                text += ": ";
                text += failure.detail;
            }
            return text;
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
                std::lock_guard<std::mutex> lock(stats_mutex_);
                queued_summary = class_summary(queued_by_class_);
                inline_summary = class_summary(inline_by_class_);
            }

            std::lock_guard<std::mutex> lock(error_mutex_);
            if (fatal_failed_)
            {
                OPENCAL_ERROR("AsyncExportQueue: ", failure_text(fatal_));
                return false;
            }
            if (nonfatal_failures_ > 0)
            {
                // 非致命失败只让那一份产物作废：运行继续，但必须在主线程留下
                // 可定位的记录，不能悄悄少写一个文件。整句先拼好再交给日志：
                // 逐参数拼接会被日志的空格分隔拆成双空格。
                std::string text = failure_text(nonfatal_);
                if (nonfatal_failures_ > 1)
                    text = std::to_string(nonfatal_failures_) +
                           " non-fatal write failures, first: " + text;
                text += "; the affected artifact is discarded and the run continues";
                OPENCAL_ERROR("AsyncExportQueue: ", text);
            }
            if (skipped_records_ > 0)
            {
                // 清单不写是成员失败的连带后果：这里补上「哪一组、哪一步」，
                // 否则只看成员失败无法判断缺的是哪份清单。
                OPENCAL_INFO(
                    "AsyncExportQueue: ",
                    std::to_string(skipped_records_) +
                        (skipped_records_ > 1 ? " group manifests" : " group manifest") +
                        " not written because a member failed (last: " +
                        (skipped_name_.empty() ? std::string{"<unnamed>"} : skipped_name_) +
                        " at step " + std::to_string(static_cast<long long>(skipped_step_)) + ")");
            }

            const auto threads = async_ ? static_cast<long long>(pool_workers_.size()) + 1 : 0;
            OPENCAL_INFO("AsyncExportQueue: drained ", executed, " background task(s), ",
                         inline_count, " synchronous write(s) (", inline_bytes, " bytes), ", queued,
                         " task(s) queued, threads=", threads);
            // 任务集合按产物类汇总：逐点小 CSV 从不入队，这里出现的类别就是
            // 「哪些整文件产物走过异步通道」的验收依据。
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
        std::condition_variable group_cv_;

        bool stop_ = false;
        std::size_t pending_ = 0;
        std::size_t pending_bytes_ = 0;
        std::uint64_t next_group_id_ = 0;
        std::map<std::uint64_t, GroupState> groups_;

        mutable std::mutex error_mutex_;
        bool fatal_failed_ = false;
        Failure fatal_;
        std::uint64_t nonfatal_failures_ = 0;
        Failure nonfatal_;
        /// 因成员失败而未写的清单数，以及最近一组的名字与步号。
        std::uint64_t skipped_records_ = 0;
        std::string skipped_name_;
        core::Index skipped_step_ = 0;

        mutable std::mutex stats_mutex_;
        std::map<ArtifactClass, std::uint64_t> queued_by_class_;
        std::map<ArtifactClass, std::uint64_t> inline_by_class_;

        std::atomic<bool> drained_{false};
        std::atomic<std::uint64_t> executed_{0};
        std::atomic<std::uint64_t> inline_{0};
        std::atomic<std::uint64_t> inline_bytes_{0};
        std::atomic<std::uint64_t> queued_{0};
        std::atomic<std::uint64_t> dropped_{0};
    };

} // namespace opencal::io
