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

    /// Common macro view.  Both representations are expected to provide it;
    /// an unavailable block returns std::nullopt.
    virtual std::optional<domain::MacroFieldView>
    macro(std::size_t /*block*/ = 0) const
    {
        return std::nullopt;
    }
};

/// Neutral fallback used before a representation installs its services.
class EmptyObservationServices final : public IObservationServices {};

/// 取当前步的宏观场，就地刷新缓存。
///
/// PDF 的宏观场由装配层每步原地更新，配置阶段拿到的视图一直有效；力矩表示
/// 没有常驻宏观场，services 只在被调用时把当前层算进自己的缓冲区，所以采样
/// 阶段必须重新取一次，否则会一直读初始时刻的数据。
inline void refresh_macro_view(const IObservationServices *services,
                               std::optional<domain::MacroFieldView> &cached)
{
    if (services == nullptr)
        return;
    if (auto live = services->macro(0))
        cached = live;
}

} // namespace opencal::observers
