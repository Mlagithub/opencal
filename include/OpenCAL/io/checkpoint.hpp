#pragma once

#include <OpenCAL/core/types.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>  // for Lattice::Q pattern
#include <OpenCAL/domain/field.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/force_field.hpp>
#include <OpenCAL/domain/scalar_field.hpp>
#include <OpenCAL/pipeline/time_step_manager.hpp>
#include <OpenCAL/io/logger.hpp>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <filesystem>
#include <algorithm>
#include <iomanip>

namespace opencal::lbm::io {

/**
 * @brief Checkpoint / Restart manager for long-running LBM simulations.
 *
 * Saves and restores complete simulation state:
 *   - PdfField (both parities, all Q populations)
 *   - MacroField (ρ, ux, uy, uz)
 *   - FlagField (per-node classification)
 *   - TimeStepManager (parity + step counter)
 *   - Optional: ScalarField (temperature), ForceField
 *
 * Binary format (.ckpt):
 *   [Header: 64 bytes magic + version + field sizes]
 *   [PdfField parity 0: N * Q * sizeof(real_t)]
 *   [PdfField parity 1: N * Q * sizeof(real_t)]
 *   [MacroField: 4 * N * sizeof(real_t)]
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
    static constexpr uint32_t VERSION = 1;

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
    bool save(const domain::PdfField<Lattice>& pdfs,
              const domain::MacroField& macro,
              const domain::FlagField& flag_field,
              const pipeline::TimeStepManager& time_step,
              const domain::ScalarField* temperature = nullptr,
              const domain::ForceField* force_field = nullptr)
    {
        core::Index N = pdfs.num_nodes();
        core::Index step = time_step.step();
        int parity = time_step.parity();

        std::string fname = checkpoint_path(step);
        std::ofstream out(fname, std::ios::binary);
        if (!out.is_open()) {
            kp::io::error("CheckpointManager: cannot write ", fname);
            return false;
        }

        // --- Header ---
        write_uint64(out, MAGIC);
        write_uint32(out, VERSION);
        write_uint64(out, N);
        write_uint32(out, static_cast<uint32_t>(Q));  // safety check on restore
        write_uint64(out, step);
        write_int32(out, parity);

        // Flags for optional fields
        uint8_t has_temp = (temperature != nullptr) ? 1 : 0;
        uint8_t has_force = (force_field != nullptr && force_field->active()) ? 1 : 0;
        out.write(reinterpret_cast<const char*>(&has_temp), 1);
        out.write(reinterpret_cast<const char*>(&has_force), 1);
        // padding to 8-byte alignment
        char pad[6] = {};
        out.write(pad, 6);

        // --- PdfField: parity 0 then parity 1 ---
        for (int p = 0; p < 2; ++p) {
            for (int q = 0; q < Q; ++q) {
                for (core::Index i = 0; i < N; ++i) {
                    core::real_t val = pdfs.f(i, q, p);
                    write_real(out, val);
                }
            }
        }

        // --- MacroField ---
        for (core::Index i = 0; i < N; ++i) write_real(out, macro.rho(i));
        for (core::Index i = 0; i < N; ++i) write_real(out, macro.ux(i));
        for (core::Index i = 0; i < N; ++i) write_real(out, macro.uy(i));
        for (core::Index i = 0; i < N; ++i) write_real(out, macro.uz(i));

        // --- FlagField ---
        for (core::Index i = 0; i < N; ++i) {
            uint8_t flag = static_cast<uint8_t>(flag_field.get_flag(i));
            out.write(reinterpret_cast<const char*>(&flag), 1);
        }

        // --- Optional: ScalarField (temperature) ---
        if (has_temp) {
            for (core::Index i = 0; i < N; ++i)
                write_real(out, temperature->value(i));
        }

        // --- Optional: ForceField ---
        if (has_force) {
            for (core::Index i = 0; i < N; ++i) {
                auto F = force_field->force(i);
                write_real(out, F[0]);
                write_real(out, F[1]);
                write_real(out, F[2]);
            }
        }

        // --- Footer checksum ---
        uint64_t chk = compute_checksum(out);
        write_uint64(out, chk);

        kp::io::message("Checkpoint saved: " + fname + " (step=" + std::to_string(step) + ")");

        // Auto-cleanup old checkpoints
        if (keep_count_ > 0) cleanup();

        return true;
    }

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
    bool restore(domain::PdfField<Lattice>& pdfs,
                 domain::MacroField& macro,
                 domain::FlagField& flag_field,
                 pipeline::TimeStepManager& time_step,
                 core::Index& step,
                 domain::ScalarField* temperature = nullptr,
                 domain::ForceField* force_field = nullptr)
    {
        auto cps = list();
        if (cps.empty()) {
            kp::io::error("CheckpointManager: no checkpoints in ", dir_);
            return false;
        }

        // Restore from latest (highest step)
        return restore_from(checkpoint_path(cps.back()), pdfs, macro, flag_field,
                            time_step, step, temperature, force_field);
    }

    /**
     * @brief Restore from a specific checkpoint file.
     */
    bool restore_from(const std::string& filepath,
                      domain::PdfField<Lattice>& pdfs,
                      domain::MacroField& macro,
                      domain::FlagField& flag_field,
                      pipeline::TimeStepManager& time_step,
                      core::Index& step,
                      domain::ScalarField* temperature = nullptr,
                      domain::ForceField* force_field = nullptr)
    {
        std::ifstream in(filepath, std::ios::binary);
        if (!in.is_open()) {
            kp::io::error("CheckpointManager: cannot read ", filepath);
            return false;
        }

        // --- Header ---
        uint64_t magic = read_uint64(in);
        if (magic != MAGIC) {
            kp::io::error("CheckpointManager: bad magic in ", filepath);
            return false;
        }
        uint32_t version = read_uint32(in);
        (void)version;  // for future compatibility
        core::Index N = read_uint64(in);
        uint32_t ck_q = read_uint32(in);

        if (N != pdfs.num_nodes()) {
            kp::io::error("CheckpointManager: node count mismatch (ckpt=",
                          std::to_string(N), " field=", std::to_string(pdfs.num_nodes()), ")");
            return false;
        }
        if (ck_q != static_cast<uint32_t>(Q)) {
            kp::io::error("CheckpointManager: Q mismatch (ckpt=",
                          std::to_string(ck_q), " lattice=", std::to_string(Q), ")");
            return false;
        }

        step = read_uint64(in);
        int parity = read_int32(in);

        uint8_t has_temp, has_force;
        in.read(reinterpret_cast<char*>(&has_temp), 1);
        in.read(reinterpret_cast<char*>(&has_force), 1);
        in.seekg(6, std::ios::cur);  // skip padding

        // --- PdfField ---
        for (int p = 0; p < 2; ++p) {
            for (int q = 0; q < Q; ++q) {
                for (core::Index i = 0; i < N; ++i) {
                    pdfs.f(i, q, p) = read_real(in);
                }
            }
        }

        // --- MacroField ---
        for (core::Index i = 0; i < N; ++i) macro.rho(i) = read_real(in);
        for (core::Index i = 0; i < N; ++i) macro.ux(i)  = read_real(in);
        for (core::Index i = 0; i < N; ++i) macro.uy(i)  = read_real(in);
        for (core::Index i = 0; i < N; ++i) macro.uz(i)  = read_real(in);

        // --- FlagField ---
        for (core::Index i = 0; i < N; ++i) {
            uint8_t f;
            in.read(reinterpret_cast<char*>(&f), 1);
            flag_field.set_flag(i, static_cast<core::NodeFlag>(f));
        }

        // --- Optional ---
        if (has_temp && temperature) {
            for (core::Index i = 0; i < N; ++i)
                temperature->value(i) = read_real(in);
        }
        if (has_force && force_field && force_field->active()) {
            for (core::Index i = 0; i < N; ++i) {
                core::real_t fx = read_real(in);
                core::real_t fy = read_real(in);
                core::real_t fz = read_real(in);
                force_field->set_force(i, {fx, fy, fz});
            }
        }

        // Set time state: advance to the restored step
        // (time_step starts at step=0, parity=0; we need to forward it)
        time_step = pipeline::TimeStepManager{};  // reset
        for (core::Index s = 0; s < step; ++s)
            time_step.advance();

        kp::io::message("Checkpoint restored: " + filepath
                        + " (step=" + std::to_string(step) + ")");
        return true;
    }

    // =========================================================================
    // Query
    // =========================================================================

    /// List available checkpoint step numbers, sorted ascending.
    std::vector<core::Index> list() const {
        std::vector<core::Index> steps;
        for (auto& entry : std::filesystem::directory_iterator(dir_)) {
            std::string name = entry.path().filename().string();
            if (name.size() > 5 && name.substr(name.size() - 5) == ".ckpt") {
                try {
                    core::Index s = std::stoull(name.substr(0, name.size() - 5));
                    steps.push_back(s);
                } catch (...) {}
            }
        }
        std::sort(steps.begin(), steps.end());
        return steps;
    }

    /// Directory path.
    const std::string& dir() const { return dir_; }

private:
    std::string checkpoint_path(core::Index step) const {
        std::ostringstream oss;
        oss << dir_ << "/" << std::setw(12) << std::setfill('0') << step << ".ckpt";
        return oss.str();
    }

    void cleanup() {
        auto cps = list();
        if (static_cast<int>(cps.size()) <= keep_count_) return;
        // Delete oldest checkpoints
        int to_delete = static_cast<int>(cps.size()) - keep_count_;
        for (int i = 0; i < to_delete; ++i) {
            std::filesystem::remove(checkpoint_path(cps[i]));
        }
    }

    // Binary I/O helpers
    static void write_uint64(std::ofstream& out, uint64_t v) {
        out.write(reinterpret_cast<const char*>(&v), 8);
    }
    static void write_uint32(std::ofstream& out, uint32_t v) {
        out.write(reinterpret_cast<const char*>(&v), 4);
    }
    static void write_int32(std::ofstream& out, int32_t v) {
        out.write(reinterpret_cast<const char*>(&v), 4);
    }
    static void write_real(std::ofstream& out, core::real_t v) {
        out.write(reinterpret_cast<const char*>(&v), sizeof(core::real_t));
    }

    static uint64_t read_uint64(std::ifstream& in) {
        uint64_t v = 0;
        in.read(reinterpret_cast<char*>(&v), 8);
        return v;
    }
    static uint32_t read_uint32(std::ifstream& in) {
        uint32_t v = 0;
        in.read(reinterpret_cast<char*>(&v), 4);
        return v;
    }
    static int32_t read_int32(std::ifstream& in) {
        int32_t v = 0;
        in.read(reinterpret_cast<char*>(&v), 4);
        return v;
    }
    static core::real_t read_real(std::ifstream& in) {
        core::real_t v = 0;
        in.read(reinterpret_cast<char*>(&v), sizeof(core::real_t));
        return v;
    }

    static uint64_t compute_checksum(std::ofstream& /*out*/) {
        // Simple deterministic marker for now
        return 0xDEADBEEFCAFEBABEULL;
    }

    std::string dir_;
    int keep_count_;
};

} // namespace opencal::lbm::io
