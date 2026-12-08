#pragma once

#include <OpenCAL/core/types.hpp>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

namespace opencal::core {

/**
 * @brief Logical operations of one update step.
 *
 * Names describe the operation rather than the storage layout, so the same
 * vocabulary applies to different representations. A backend may fuse
 * adjacent stages or omit optional ones when lowering the schedule.
 */
enum class StepStage : std::uint8_t {
    Reconstruct,
    Collide,
    ExchangeHalo,
    Stream,
    ApplyBoundary,
    EvaluateMoments,
    Swap,
    /// Fused collide-and-stream update used when a scheme cannot separate them.
    Update
};

/**
 * @brief Ordered stages a scheme needs to advance one step.
 *
 * The schedule is data rather than a hard-coded call sequence: fusion and
 * optional stages differ by backend and by scheme, while the dependency
 * order stays visible in one place.
 */
class StepSchedule {
public:
    StepSchedule() = default;
    StepSchedule(std::initializer_list<StepStage> stages) : stages_(stages) {}

    void add(StepStage stage) { stages_.push_back(stage); }

    core::span<const StepStage> stages() const {
        return core::span<const StepStage>(stages_.data(), stages_.size());
    }

    bool empty() const { return stages_.empty(); }
    std::size_t size() const { return stages_.size(); }

    bool contains(StepStage stage) const {
        for (StepStage s : stages_) {
            if (s == stage) return true;
        }
        return false;
    }

private:
    std::vector<StepStage> stages_;
};

} // namespace opencal::core
