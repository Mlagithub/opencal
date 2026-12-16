#pragma once
// ============================================================================
//  observation_services.hpp — representation capabilities for observers
// ============================================================================
//
//  Observers depend on *capabilities*, not on a representation kind:
//
//    1. common capabilities  — macro views (both representations)
//    2. optional extensions  — engine-native quantities (moment today)
//    3. required extensions  — observers such as the spectrum must fail with a
//                              clear error when the capability is absent
//
//  The services object lives in SimulationAssembly and outlives every
//  observer.  Implementations are provided per representation.

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/macro_field_view.hpp>

#include <array>
#include <cstddef>
#include <optional>
#include <ostream>

namespace opencal::observers {

/// Engine-native quantities that only the moment representation can provide.
class IMomentServices {
public:
    virtual ~IMomentServices() = default;

    /// Total kinetic energy of the committed layer.
    virtual double kinetic_energy() const = 0;

    /// Append one shell-averaged spectrum block.
    virtual void write_spectrum(std::ostream& out, core::Index step) const = 0;

    /// Total wall force over every zone, already reduced across ranks.
    /// Components beyond the lattice dimension are zero.
    virtual std::array<core::real_t, 3> wall_force() const = 0;

    /// Equilibrium part of the wall force (pressure drag).
    virtual std::array<core::real_t, 3> wall_force_pressure() const
    {
        return {core::real_t(0), core::real_t(0), core::real_t(0)};
    }

    /// Non-equilibrium part of the wall force (viscous / shear drag).
    virtual std::array<core::real_t, 3> wall_force_viscous() const
    {
        return {core::real_t(0), core::real_t(0), core::real_t(0)};
    }
};

/// Capabilities every observer may query.
class IObservationServices {
public:
    virtual ~IObservationServices() = default;

    /// Optional moment extension.  Returns nullptr for other representations.
    virtual const IMomentServices* moment() const { return nullptr; }

    /// 本步的宏观快照。Both representations are expected to provide it;
    /// an unavailable block returns std::nullopt.
    ///
    /// 同一个仿真步内的多次调用返回同一份数据，实现方负责按步缓存（力矩表示
    /// 的重建与设备同步因此每步至多一次）。快照只在当前步有效：它指向模拟的
    /// 活动缓冲区或其私有副本，下一步就会被覆盖，所以调用方不得跨步保存返回
    /// 的视图，需要跨步留存时必须自己拷出数值。
    virtual std::optional<domain::MacroFieldView>
    macro(std::size_t /*block*/ = 0) const
    {
        return std::nullopt;
    }
};

/// Neutral fallback used before a representation installs its services.
class EmptyObservationServices final : public IObservationServices {};

} // namespace opencal::observers
