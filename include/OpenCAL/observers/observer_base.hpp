#pragma once
// ============================================================================
//  observer_base.hpp — generic observer scheduling state
// ============================================================================
//
//  `core::IObserver` stays a pure interface.  This base owns the parameters
//  every observer shares (interval, output path) and dispatches to a
//  subclass hook for observer-private keys:
//
//      configure(args)  [final]  -> interval_ / output_path_
//                                -> configure_impl(args)
//
//  The plan/compiler parses the generic keys once and passes them through
//  ObserverFactoryArgs; observers only read their private keys from args.config.

#include <OpenCAL/interfaces/IObserver.hpp>

#include <string>

namespace opencal::pipeline {
struct ObserverFactoryArgs;
}

namespace opencal::observers {

class IObservationServices;

/// 需要收尾输出的观察器（跨步累计量在仿真结束时一次性写出）。
///
/// 收尾由仿真在排空 IO 队列之前显式调用：写在析构里无法保证顺序，也无法
/// 报告失败，还可能发生在输出目录或队列已经销毁之后。
class IFinalizable {
public:
    virtual ~IFinalizable() = default;

    /// 冻结累计量并提交写盘任务；重复调用必须无副作用。
    virtual void finalize() = 0;
};

class ObserverBase : public core::IObserver {
public:
    explicit ObserverBase(core::Index interval = 1) : interval_(interval) {}

    /// Parses the generic scheduling keys and forwards to configure_impl().
    void configure(const pipeline::ObserverFactoryArgs& args) final;

    /// Declares whether the supplied capabilities are sufficient.  The
    /// default requires the common macro view; observers backed by an
    /// optional extension override this.
    virtual bool supports(const IObservationServices& services) const;

    core::Index interval() const override { return interval_; }
    void set_interval(core::Index inv) override { interval_ = inv; }

    bool should_execute(core::Index step) const override {
        return interval_ > 0 && (step % interval_ == 0);
    }

protected:
    /// Subclass hook: read observer-private keys from args.config.
    virtual void configure_impl(const pipeline::ObserverFactoryArgs& /*args*/) {}

    /// Output path supplied by the observation plan (before per-observer
    /// path resolution).
    const std::string& output_path() const { return output_path_; }

    core::Index interval_ = 1;

private:
    std::string output_path_;
};

} // namespace opencal::observers
