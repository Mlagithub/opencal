#pragma once

#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/core/types.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/io/vtk_xml.hpp>
#include <OpenCAL/representation/pdf/view.hpp>

#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>

namespace opencal::io
{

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
    template <typename Lattice> class CrashDump
    {
      public:
        static constexpr int Q = Lattice::Q;
        static constexpr int D = Lattice::D;

        /**
         * @param crash_root  Root directory for crash dumps.
         */
        explicit CrashDump(const std::string &crash_root = "crashes") : crash_root_(crash_root)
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
        void dump(const opencal::representation::pdf::PdfView<Lattice> &pdfs,
                  const opencal::representation::pdf::MacroView &macro,
                  const domain::FlagField &flag_field, core::Index step, int parity,
                  uint64_t err_mask,
                  const opencal::representation::pdf::ScalarView *temperature = nullptr,
                  const domain::ForceView *force_field = nullptr);

      private:
        std::string crash_root_;
    };

    extern template class CrashDump<core::lattice::D2Q9>;
    extern template class CrashDump<core::lattice::D3Q19>;
    extern template class CrashDump<core::lattice::D3Q27>;

} // namespace opencal::io
