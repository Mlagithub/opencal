#pragma once

#include <OpenCAL/interfaces/IObserver.hpp>
#include <OpenCAL/observers/observer_config.hpp>
#include <OpenCAL/pipeline/observer_factory_args.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/pipeline/simulation.hpp>         // for SimulationSpec full definition
#include <OpenCAL/core/registry.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/pipeline/performance_timer.hpp>

#include <chrono>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>

namespace opencal::observers {

/**
 * @brief Periodic performance reporter.
 *
 * Reads accumulated timing stats from the Scheduler's PerformanceRegistry
 * every N steps.  Computes MLUPS and phase/Sweep breakdown, prints a
 * summary to the log, and appends a row to a CSV file.
 *
 * The registry is reset after each sample so the next interval starts fresh.
 */
class PerformanceObserver : public core::IObserver {
public:
    PerformanceObserver() = default;

    /// Legacy constructor — kept for backward compatibility.
    /// Note: scheduler_ is empty; use configure() for proper initialization.
    PerformanceObserver(pipeline::PerformanceRegistry& /*reg*/,
                        const std::string& csv_path,
                        core::Index num_nodes,
                        core::Index /*interval*/)
        : csv_path_(csv_path)
        , num_nodes_(num_nodes)
    {
        session_start_ = std::chrono::steady_clock::now();
    }

    void configure(const pipeline::ObserverFactoryArgs& args) override
    {
        csv_path_ = args.output_path;
        num_nodes_ = args.spec.grid.num_nodes();
        // Access the driver's registry via direct reference (avoiding the
        // assembly member keeps observer construction independent of layout).
        reg_ = &args.driver.perf_registry();
        session_start_ = std::chrono::steady_clock::now();
    }

    /// PerformanceObserver reads ONLY the GPU performance counters;
    /// it never touches host-side macro or PDF fields — no D2H needed.
    bool needs_host_macro() const override { return false; }

    void process(core::Index step, int /*parity*/) const override {
        if (!reg_) {
            OPENCAL_WARN("PerformanceObserver: Registry not set — skipping.");
            return;
        }
        const auto elapsed = reg_->elapsed_steps();
        if (elapsed == 0) return;

        // ---- Compute metrics ----
        const double wall_s = static_cast<double>(reg_->step_wall_ns()) * 1e-9;
        const double mlups = (wall_s > 0.0)
            ? (static_cast<double>(num_nodes_) * static_cast<double>(elapsed) * 1e-6) / wall_s
            : 0.0;

        const double total_us = wall_s * 1e6;

        auto phase_us = [&](pipeline::PhaseId id) -> double {
            return static_cast<double>(reg_->phase(id).total_ns) * 1e-3;
        };

        const double pa  = phase_us(pipeline::PhaseId::A);
        const double pb1 = phase_us(pipeline::PhaseId::B1);
        const double pb2 = phase_us(pipeline::PhaseId::B2);
        const double pb3 = phase_us(pipeline::PhaseId::B3);
        const double pc  = phase_us(pipeline::PhaseId::C);

        auto pct = [&](double us) -> double {
            return (total_us > 0.0) ? (us / total_us * 100.0) : 0.0;
        };

        // ---- Session elapsed ----
        const auto now = std::chrono::steady_clock::now();
        const double session_s = static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                now - session_start_).count()) * 1e-9;

        // ---- Log output ----
        std::ostringstream oss;
        oss << "MLUPS: " << std::fixed << std::setprecision(1) << mlups
            << " | Wall: " << std::setprecision(2) << wall_s << "s"
            << " | Session: " << std::setprecision(1) << session_s << "s"
            << " | Steps: " << elapsed;
        OPENCAL_INFO("[Perf] Step ", step, " | ", oss.str());

        // Phase breakdown
        {
            std::ostringstream ps;
            ps << std::fixed << std::setprecision(2)
               << "  Phase A  (Pre-collision):   " << pa  << " us ("
               << std::setprecision(1) << pct(pa)  << "%)";
            OPENCAL_INFO(ps.str());
        }
        {
            std::ostringstream ps;
            ps << std::fixed << std::setprecision(2)
               << "  Phase B1 (Boundaries):      " << pb1 << " us ("
               << std::setprecision(1) << pct(pb1) << "%)";
            OPENCAL_INFO(ps.str());
        }
        {
            std::ostringstream ps;
            ps << std::fixed << std::setprecision(2)
               << "  Phase B2 (Inner collision):  " << pb2 << " us ("
               << std::setprecision(1) << pct(pb2) << "%)";
            OPENCAL_INFO(ps.str());
        }
        {
            std::ostringstream ps;
            ps << std::fixed << std::setprecision(2)
               << "  Phase B3 (Outer collision):  " << pb3 << " us ("
               << std::setprecision(1) << pct(pb3) << "%)";
            OPENCAL_INFO(ps.str());
        }
        {
            std::ostringstream ps;
            ps << std::fixed << std::setprecision(2)
               << "  Phase C  (Post-collision):   " << pc  << " us ("
               << std::setprecision(1) << pct(pc)  << "%)";
            OPENCAL_INFO(ps.str());
        }

        // Per-sweep breakdown
        const auto& sweeps = reg_->sweeps();
        if (!sweeps.empty()) {
            OPENCAL_INFO("  Sweeps:");
            for (const auto& s : sweeps) {
                double us = static_cast<double>(s.total_ns) * 1e-3;
                std::ostringstream ss;
                ss << "    " << s.label << ":  "
                   << std::fixed << std::setprecision(2) << us << " us ("
                   << std::setprecision(1) << pct(us) << "%)  ["
                   << s.call_count << " calls]";
                OPENCAL_INFO(ss.str());
            }
        }

        // ---- CSV output ----
        write_csv(step, wall_s, session_s, mlups, pa, pb1, pb2, pb3, pc, sweeps);

        // ---- Reset for next interval ----
        reg_->reset();
    }

private:
    void write_csv(core::Index step,
                   double wall_s, double session_s, double mlups,
                   double pa, double pb1, double pb2, double pb3, double pc,
                   const std::vector<pipeline::SweepTiming>& sweeps) const {
        std::ofstream out(csv_path_, header_written_ ? std::ios::app : std::ios::trunc);
        if (!out.is_open()) return;

        if (!header_written_) {
            out << "Step,Wall_s,Session_s,MLUPS,PhaseA_us,PhaseB1_us,PhaseB2_us,PhaseB3_us,PhaseC_us";
            for (const auto& s : sweeps) {
                out << "," << s.label << "_us";
            }
            out << "\n";
            header_written_ = true;
        }

        out << std::fixed << std::setprecision(6)
            << step << ","
            << wall_s << ","
            << session_s << ","
            << mlups << ","
            << pa << "," << pb1 << "," << pb2 << "," << pb3 << "," << pc;
        for (const auto& s : sweeps) {
            out << "," << (static_cast<double>(s.total_ns) * 1e-3);
        }
        out << "\n";
    }

    pipeline::PerformanceRegistry* reg_ = nullptr;
    std::string csv_path_;
    core::Index num_nodes_ = 0;

    mutable bool header_written_ = false;
    mutable std::chrono::steady_clock::time_point session_start_;
};

} // namespace opencal::observers

// ── Self-registration (default constructor + configure()) ──────────
OPENCAL_REGISTER_OBSERVER(opencal::core::IObserver, opencal::observers::PerformanceObserver,
                              "PerformanceObserver", performance_observer);
