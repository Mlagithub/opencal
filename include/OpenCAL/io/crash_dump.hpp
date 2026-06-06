#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/scalar_field.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/io/vtk_xml.hpp>
#include <fstream>
#include <string>
#include <filesystem>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <ctime>

namespace opencal::io {

/**
 * @brief Crash dump — emergency state export on stability violation.
 *
 * When the Scheduler detects NaN density, negative density, or
 * Mach > c_s, CrashDump automatically writes:
 *
 *   crash_{timestamp}/
 *     metadata.txt          — human-readable crash report
 *     pdfs_parity0.bin      — raw distribution functions (parity 0)
 *     pdfs_parity1.bin      — raw distribution functions (parity 1)
 *     macro.csv             — macroscopic fields (ρ, ux, uy, uz)
 *     macro.vti             — macroscopic fields (VTK for ParaView)
 *     divergence_report.txt — per-node analysis of violation
 *
 * This enables rapid post-mortem: open macro.vti in ParaView
 * to see the flow structure at the moment of divergence.
 *
 * Usage:
 * @code
 *   CrashDump dumper("crashes/");
 *   dumper.dump(pdfs, macro, flag_field, step, parity, err_mask, Nx, Ny, Nz);
 * @endcode
 */
template <typename Lattice>
class CrashDump {
public:
    static constexpr int Q = Lattice::Q;
    static constexpr int D = Lattice::D;

    /**
     * @param crash_root  Root directory for crash dumps.
     */
    explicit CrashDump(const std::string& crash_root = "crashes")
        : crash_root_(crash_root)
    {
        std::filesystem::create_directories(crash_root_);
    }

    /**
     * @brief Perform emergency state dump.
     *
     * @param pdfs       Distribution field.
     * @param macro      Macroscopic field (carries grid dims).
     * @param flag_field Flag field.
     * @param step       Current simulation step.
     * @param parity     Current parity (0 or 1).
     * @param err_mask   Stability violation bitmask.
     * @param temperature Optional temperature field.
     * @param force_field Optional force field.
     */
    void dump(const domain::PdfView<Lattice>& pdfs,
              const domain::MacroView& macro,
              const domain::FlagField& flag_field,
              core::Index step, int parity, uint64_t err_mask,
              const domain::ScalarView* temperature = nullptr,
              const domain::ForceView* force_field = nullptr)
    {
        // Create crash directory with timestamp
        auto now = std::chrono::system_clock::now();
        auto tt   = std::chrono::system_clock::to_time_t(now);
        std::tm tm_buf;
#ifdef _WIN32
        localtime_s(&tm_buf, &tt);
#else
        localtime_r(&tt, &tm_buf);
#endif
        std::ostringstream dirname;
        dirname << crash_root_ << "/crash_"
                << std::setw(4) << std::setfill('0') << (tm_buf.tm_year + 1900)
                << std::setw(2) << (tm_buf.tm_mon + 1)
                << std::setw(2) << tm_buf.tm_mday << "_"
                << std::setw(2) << tm_buf.tm_hour
                << std::setw(2) << tm_buf.tm_min
                << std::setw(2) << tm_buf.tm_sec << "_step"
                << std::setw(8) << std::setfill('0') << step;

        std::string dir = dirname.str();
        std::filesystem::create_directories(dir);

        kp::io::error("=== CRASH DUMP at step ", std::to_string(step),
                      " err_mask=0x", std::to_string(err_mask),
                      " → ", dir, " ===");

        core::Index N = pdfs.num_nodes();

        // 1. Metadata
        {
            std::ofstream out(dir + "/metadata.txt");
            out << "Crash Dump Report\n"
                << "=================\n"
                << "Timestamp: " << std::put_time(&tm_buf, "%Y-%m-%d %H:%M:%S") << "\n"
                << "Step:      " << step << "\n"
                << "Parity:    " << parity << "\n"
                << "Grid:      " << macro.nx() << " x " << macro.ny() << " x " << macro.nz() << " (" << N << " nodes)\n"
                << "ErrorMask: 0x" << std::hex << err_mask << std::dec << "\n"
                << "  Bit 0 (neg ρ):   " << ((err_mask & 1) ? "YES" : "no") << "\n"
                << "  Bit 1 (NaN ρ):   " << ((err_mask & 2) ? "YES" : "no") << "\n"
                << "  Bit 2 (Ma≥cs):   " << ((err_mask & 4) ? "YES" : "no") << "\n";
        }

        // 2. PDFs raw binary (for potential restart from debugger)
        {
            std::ofstream out(dir + "/pdfs_parity0.bin", std::ios::binary);
            for (int q = 0; q < Q; ++q)
                for (core::Index i = 0; i < N; ++i)
                    out.write(reinterpret_cast<const char*>(&pdfs.f(i, q, 0)), sizeof(core::real_t));
        }
        {
            std::ofstream out(dir + "/pdfs_parity1.bin", std::ios::binary);
            for (int q = 0; q < Q; ++q)
                for (core::Index i = 0; i < N; ++i)
                    out.write(reinterpret_cast<const char*>(&pdfs.f(i, q, 1)), sizeof(core::real_t));
        }

        // 3. Macro VTK for ParaView visualization
        {
            VtkXmlWriter vti(dir + "/macro.vti", macro);
            vti.add_scalar("density", macro.rho_data());
            vti.add_vector("velocity", macro.ux_data(), macro.uy_data(), macro.uz_data());
            vti.set_field_data("Step", step);
            vti.set_field_data("ErrorMask", err_mask);
            vti.write();
        }

        // 4. Divergence report: find worst nodes
        {
            std::ofstream out(dir + "/divergence_report.txt");
            out << "# Divergence Report — worst 50 nodes\n"
                << "# idx,x,y,z,rho,ux,uy,uz,flag\n";

            std::vector<std::pair<double, core::Index>> bad;
            for (core::Index i = 0; i < N; ++i) {
                double score = 0.0;
                core::real_t rho = macro.rho(i);
                if (rho <= 0.0) score += 1e10 - rho;
                if (std::isnan(rho)) score += 1e12;
                double u2 = macro.ux(i)*macro.ux(i) + macro.uy(i)*macro.uy(i)
                          + macro.uz(i)*macro.uz(i);
                if (u2 > 1.0/3.0) score += u2;
                if (score > 0) bad.push_back({score, i});
            }
            std::sort(bad.begin(), bad.end(),
                [](auto& a, auto& b) { return a.first > b.first; });

            core::Index count = std::min<core::Index>(50,
                static_cast<core::Index>(bad.size()));
            const core::Index cnx = macro.nx();
            const core::Index cny = macro.ny();
            for (core::Index k = 0; k < count; ++k) {
                core::Index i = bad[k].second;
                core::Index x = i % cnx;
                core::Index yz = i / cnx;
                core::Index y = yz % cny;
                core::Index z = yz / cny;
                out << i << "," << x << "," << y << "," << z << ","
                    << macro.rho(i) << "," << macro.ux(i) << ","
                    << macro.uy(i) << "," << macro.uz(i) << ","
                    << static_cast<int>(flag_field.get_flag(i)) << "\n";
            }
        }

        kp::io::error("Crash dump complete: ", dir);
    }

private:
    std::string crash_root_;
};

} // namespace opencal::io
