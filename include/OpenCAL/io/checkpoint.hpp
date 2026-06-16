#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>  // for Lattice::Q pattern
#include <OpenCAL/domain/field_view.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/pipeline/time_step_manager.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/io/logger.hpp>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <filesystem>
#include <algorithm>
#include <iomanip>

namespace opencal::io {

/**
 * @brief Checkpoint / Restart manager for long-running LBM simulations.
 *
 * Saves and restores complete simulation state:
 *   - PdfView (both parities, all Q populations)
 *   - MacroView (ρ, ux, uy, uz)
 *   - FlagField (per-node classification)
 *   - TimeStepManager (parity + step counter)
 *   - Optional: ScalarView (temperature), ForceView
 *
 * Binary format (.ckpt):
 *   [Header: 64 bytes magic + version + field sizes]
 *   [PdfView parity 0: N * Q * sizeof(real_t)]
 *   [PdfView parity 1: N * Q * sizeof(real_t)]
 *   [MacroView: 4 * N * sizeof(real_t)]
 *   [FlagField:  N * sizeof(uint8_t)]
 *   [TimeStep: step(8) + parity(4)]
 *   [Footer: 8 bytes checksum]
 *
 * Auto-cleanup: keeps the last `keep_count` checkpoints,
 * deletes older ones.  Checkpoint interval controlled via config.
 *
 * Usage:
 * @code
 *   CheckpointManager ckpt("output/checkpoints");
 *   // Save
 *   ckpt.save(pdfs, macro, flag_field, time_step, step);
 *   // Restore
 *   ckpt.restore(pdfs, macro, flag_field, time_step, step);
 *   // List available
 *   auto cps = ckpt.list();
 * @endcode
 */
template <typename Lattice>
class CheckpointManager {
public:
    static constexpr int Q = Lattice::Q;

    /// Magic bytes for file identification: "OPENCAL\0"
    static constexpr uint64_t MAGIC = 0x004C41434E45504FULL;  // "OPENCAL\0" LE
    /// VERSION 1: original format.  VERSION 2: added MPI block metadata.
    static constexpr uint32_t VERSION = 2;

    /**
     * @param checkpoint_dir  Directory for checkpoint files.
     * @param keep_count      Number of recent checkpoints to retain (0 = keep all).
     */
    explicit CheckpointManager(const std::string& checkpoint_dir,
                                int keep_count = 3)
        : dir_(checkpoint_dir), keep_count_(keep_count)
    {
        std::filesystem::create_directories(dir_);
    }

    // =========================================================================
    // Save
    // =========================================================================

    /**
     * @brief Save complete simulation state.
     *
     * @param pdfs          Distribution field.
     * @param macro         Macroscopic field.
     * @param flag_field    Flag field.
     * @param time_step     Current parity/step state.
     * @param temperature   Optional temperature field (nullptr = skip).
     * @param force_field   Optional force field (nullptr = skip).
     * @return true on success.
     */
    /// @param global_off_x/y/z  Block origin in the global grid (0 for serial).
    /// @param global_Nx/y/z     Total global grid dimensions (0 = use local).
    bool save(const domain::PdfView<Lattice>& pdfs,
              const domain::MacroView& macro,
              const domain::FlagField& flag_field,
              const pipeline::TimeStepManager& time_step,
              const domain::ScalarView* temperature = nullptr,
              const domain::ForceView* force_field = nullptr,
              core::Index global_off_x = 0, core::Index global_off_y = 0,
              core::Index global_off_z = 0,
              core::Index global_Nx = 0, core::Index global_Ny = 0,
              core::Index global_Nz = 0);

    // =========================================================================
    // Restore
    // =========================================================================

    /**
     * @brief Restore simulation state from the latest checkpoint.
     *
     * @param[out] pdfs        Distribution field (will be overwritten).
     * @param[out] macro       Macroscopic field.
     * @param[out] flag_field  Flag field.
     * @param[out] time_step   Will be set to restored step/parity.
     * @param[out] step         Restored step number.
     * @param[out] temperature Optional (nullptr = skip).
     * @param[out] force_field Optional (nullptr = skip).
     * @return true on success, false if no checkpoint found or checksum mismatch.
     */
    /// @param[out] out_global_off_x/y/z  Restored block origin (may be nullptr).
    /// @param[out] out_global_Nx/y/z    Restored global dims (may be nullptr).
    bool restore(domain::PdfView<Lattice>& pdfs,
                 domain::MacroView& macro,
                 domain::FlagField& flag_field,
                 pipeline::TimeStepManager& time_step,
                 core::Index& step,
                 domain::ScalarView* temperature = nullptr,
                 domain::ForceView* force_field = nullptr,
                 core::Index* out_global_off_x = nullptr,
                 core::Index* out_global_off_y = nullptr,
                 core::Index* out_global_off_z = nullptr,
                 core::Index* out_global_Nx = nullptr,
                 core::Index* out_global_Ny = nullptr,
                 core::Index* out_global_Nz = nullptr);

    /**
     * @brief Restore from a specific checkpoint file.
     */
    bool restore_from(const std::string& filepath,
                      domain::PdfView<Lattice>& pdfs,
                      domain::MacroView& macro,
                      domain::FlagField& flag_field,
                      pipeline::TimeStepManager& time_step,
                      core::Index& step,
                      domain::ScalarView* temperature = nullptr,
                      domain::ForceView* force_field = nullptr,
                      core::Index* out_global_off_x = nullptr,
                      core::Index* out_global_off_y = nullptr,
                      core::Index* out_global_off_z = nullptr,
                      core::Index* out_global_Nx = nullptr,
                      core::Index* out_global_Ny = nullptr,
                      core::Index* out_global_Nz = nullptr);

    // =========================================================================
    // Query
    // =========================================================================

    /// List available checkpoint step numbers, sorted ascending.
    std::vector<core::Index> list() const;

    /// Directory path.
    const std::string& dir() const { return dir_; }

private:
    std::string checkpoint_path(core::Index step) const;

    void cleanup();

    // Binary I/O helpers
    static void write_uint64(std::ofstream& out, uint64_t v);
    static void write_uint32(std::ofstream& out, uint32_t v);
    static void write_int32(std::ofstream& out, int32_t v);
    static void write_real(std::ofstream& out, core::real_t v);

    static uint64_t read_uint64(std::ifstream& in);
    static uint32_t read_uint32(std::ifstream& in);
    static int32_t read_int32(std::ifstream& in);
    static core::real_t read_real(std::ifstream& in);

    static uint64_t compute_checksum(std::ofstream& /*out*/);

    std::string dir_;
    int keep_count_;
};

extern template class CheckpointManager<core::lattice::D2Q9>;
extern template class CheckpointManager<core::lattice::D3Q19>;
extern template class CheckpointManager<core::lattice::D3Q27>;

} // namespace opencal::io
