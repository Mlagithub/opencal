#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/timer.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace opencal::pipeline {

// =============================================================================
// Phase identifiers (always available)
// =============================================================================

enum class PhaseId : int {
    A  = 0,  // Pre-collision
    B1 = 1,  // Boundaries
    B2 = 2,  // Inner collision
    B3 = 3,  // Outer collision
    C  = 4,  // Post-collision
    COUNT = 5
};

constexpr size_t kNumPhases = static_cast<size_t>(PhaseId::COUNT);

// =============================================================================
// Data structures (always available)
// =============================================================================

/// Timing stats for a single sweep (accumulated between resets).
struct SweepTiming {
    std::string label;
    uint64_t total_ns = 0;       // cumulative wall-clock time in nanoseconds
    core::Index call_count = 0;  // number of times this sweep executed
};

/// Timing stats for a phase (sum of its sweeps).
struct PhaseTiming {
    uint64_t total_ns = 0;
};

// =============================================================================
// PerformanceRegistry — owned by Scheduler, read by PerformanceObserver
// =============================================================================

/// Accumulates per-phase and per-sweep timing across time steps.
///
/// Sweep indices are pre-resolved at registration time (cold path):
///   size_t id = registry.ensure_sweep("BounceBack");
///
/// Hot-path macros use the integer id for O(1) vector access:
///   registry.sweep_at(id).total_ns += delta;
class PerformanceRegistry {
public:
    PerformanceRegistry() = default;

    /// Reset all accumulators (called by PerformanceObserver after sampling).
    void reset() {
        for (auto& p : phases_) p.total_ns = 0;
        for (auto& s : sweeps_) { s.total_ns = 0; s.call_count = 0; }
        step_wall_ns_ = 0;
        elapsed_steps_ = 0;
    }

    // ---- Phase access ----
    PhaseTiming& phase(PhaseId id) { return phases_[static_cast<size_t>(id)]; }

    // ---- Sweep access ----

    /// Register a sweep label and return its persistent index (cold path).
    /// Idempotent: returns the existing index if the label was already seen.
    size_t ensure_sweep(const std::string& label) {
        if (label.empty()) return kNoSweep;
        for (size_t i = 0; i < sweeps_.size(); ++i) {
            if (sweeps_[i].label == label) return i;
        }
        size_t idx = sweeps_.size();
        sweeps_.push_back({label, 0, 0});
        return idx;
    }

    /// Sentry value for unlabeled sweeps.
    static constexpr size_t kNoSweep = ~size_t{0};

    /// Hot-path access by pre-resolved index.
    SweepTiming& sweep_at(size_t idx) { return sweeps_[idx]; }

    const std::vector<SweepTiming>& sweeps() const { return sweeps_; }

    // ---- Wall-clock step timing ----
    void record_step_wall(uint64_t ns) { step_wall_ns_ += ns; }
    uint64_t step_wall_ns() const { return step_wall_ns_; }

    // ---- Node / step counters for MLUPS ----
    void set_active_nodes(core::Index n) { active_nodes_ = n; }
    core::Index active_nodes() const { return active_nodes_; }

    void increment_steps() { ++elapsed_steps_; }
    core::Index elapsed_steps() const { return elapsed_steps_; }

private:
    std::array<PhaseTiming, kNumPhases> phases_{};
    std::vector<SweepTiming> sweeps_;
    uint64_t step_wall_ns_ = 0;
    core::Index active_nodes_ = 0;
    core::Index elapsed_steps_ = 0;
};

} // namespace opencal::pipeline

// =============================================================================
// Compile-time gate — macros expand to Timer calls or zero-overhead stubs
// =============================================================================

#ifdef OPENCAL_ENABLE_PERFORMANCE

/// Begin timing an entire time step.  Must be paired with STEP_END in the
/// same scope (both at function level in execute_step()).
#define OPENCAL_PERF_STEP_BEGIN(reg)                                     \
    ::opencal::core::Timer _perf_step_t

/// End timing an entire time step and accumulate.
#define OPENCAL_PERF_STEP_END(reg)                                       \
    do {                                                                 \
        (reg).record_step_wall(_perf_step_t.elapsed_ns());               \
        (reg).increment_steps();                                         \
    } while (0)

/// Begin timing a phase.  Must be paired with PHASE_END in the same `{}`
/// block (scheduler.cpp wraps each phase in its own scope).
#define OPENCAL_PERF_PHASE_BEGIN(reg, phase_id)                          \
    ::opencal::core::Timer _perf_phase_t

/// End timing a phase and accumulate.
#define OPENCAL_PERF_PHASE_END(reg, phase_id)                            \
    do {                                                                 \
        (reg).phase(phase_id).total_ns += _perf_phase_t.elapsed_ns();    \
    } while (0)

/// Time a single sweep execution (wraps the statement in a Timer).
/// Usage: OPENCAL_PERF_SWEEP(reg, ls.perf_id, ls.sweep->execute(p, s));
#define OPENCAL_PERF_SWEEP(reg, perf_id, stmt)                           \
    do {                                                                 \
        ::opencal::core::Timer _perf_t;                                  \
        stmt;                                                            \
        (reg).sweep_at(perf_id).total_ns += _perf_t.elapsed_ns();        \
        (reg).sweep_at(perf_id).call_count++;                             \
    } while (0)

#else  // !OPENCAL_ENABLE_PERFORMANCE

#define OPENCAL_PERF_STEP_BEGIN(reg)       ((void)0)
#define OPENCAL_PERF_STEP_END(reg)         ((void)0)
#define OPENCAL_PERF_PHASE_BEGIN(reg, id)  ((void)0)
#define OPENCAL_PERF_PHASE_END(reg, id)    ((void)0)
#define OPENCAL_PERF_SWEEP(reg, idx, stmt) stmt

#endif // OPENCAL_ENABLE_PERFORMANCE
