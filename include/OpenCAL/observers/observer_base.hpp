#pragma once

#include <OpenCAL/core/interfaces/IObserver.hpp>
#include <OpenCAL/core/types.hpp>
#include <fstream>
#include <string>
#include <vector>

namespace opencal::lbm::observers {

/**
 * @brief Common base class for CSV time-series observers.
 *
 * Eliminates ~70% of the boilerplate shared by PointProbe, DragForce,
 * and future observers: file open/close, interval gating, CSV header
 * writing, and row formatting.
 *
 * Subclasses only need to implement:
 *   std::vector<core::real_t> compute(Index step, int parity) const;
 *
 * The base class automatically prepends the step number as the first column.
 */
class CsvTimeSeriesObserver : public core::IObserver {
public:
    /**
     * @param filepath   Output CSV file path.
     * @param interval   Sampling interval (process every N steps).
     * @param columns    Column names (excluding "Step" which is auto-added).
     */
    CsvTimeSeriesObserver(const std::string& filepath, core::Index interval,
                          const std::vector<std::string>& columns)
        : interval_(interval), out_(filepath)
    {
        write_header(columns);
    }

    ~CsvTimeSeriesObserver() override {
        if (out_.is_open()) {
            out_.close();
        }
    }

    void process(core::Index step, int parity) const final {
        if (step % interval_ != 0) return;
        if (!out_.is_open()) return;

        auto values = compute(step, parity);
        out_ << step;
        for (auto v : values) {
            out_ << "," << v;
        }
        out_ << "\n";
    }

protected:
    /// Write the CSV header line. Called from the constructor.
    void write_header(const std::vector<std::string>& columns) {
        if (out_.is_open()) {
            out_ << "Step";
            for (const auto& col : columns) {
                out_ << "," << col;
            }
            out_ << "\n";
        }
    }

    /// Subclass hook: compute one row of values (step auto-prepended).
    virtual std::vector<core::real_t> compute(core::Index step, int parity) const = 0;

    core::Index interval_;
    mutable std::ofstream out_;
};

} // namespace opencal::lbm::observers
