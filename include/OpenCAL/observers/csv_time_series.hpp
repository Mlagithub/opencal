#pragma once

#include <OpenCAL/core/interfaces/IObserver.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <fstream>
#include <string>
#include <vector>

namespace opencal::observers {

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
                          const std::vector<std::string>& columns,
                          bool is_global_reduced = true)
        : interval_(interval), is_global_reduced_(is_global_reduced)
    {
        std::string final_path = filepath;
        auto& mpi = communication::MpiGuard::instance();
        bool should_open = true;
        if (mpi.enabled()) {
            if (is_global_reduced_) {
                should_open = (mpi.rank() == 0);
            } else {
                final_path = mpi_safe_path(filepath);
            }
        }
        if (should_open) {
            out_.open(final_path);
            write_header(columns);
        }
    }

    ~CsvTimeSeriesObserver() override {
        if (out_.is_open()) {
            out_.close();
        }
    }

    void process(core::Index step, int parity) const final {
        if (step % interval_ != 0) return;

        auto values = compute(step, parity);
        if (out_.is_open()) {
            out_ << step;
            for (auto v : values) {
                out_ << "," << v;
            }
            out_ << "\n";
        }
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

    /// Append MPI rank suffix to prevent write conflicts across ranks.
    static std::string mpi_safe_path(const std::string& path) {
        auto& mpi = communication::MpiGuard::instance();
        if (!mpi.enabled()) return path;
        auto dot = path.find_last_of('.');
        if (dot == std::string::npos) return path + "_r" + std::to_string(mpi.rank());
        return path.substr(0, dot) + "_r" + std::to_string(mpi.rank()) + path.substr(dot);
    }

    core::Index interval_;
    bool is_global_reduced_;
    mutable std::ofstream out_;
};

} // namespace opencal::observers
