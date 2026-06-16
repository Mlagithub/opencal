#include <OpenCAL/io/checkpoint.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/core/assert_policy.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>

namespace opencal::io {


template <typename Lattice>
bool CheckpointManager<Lattice>::save(const domain::PdfView<Lattice>& pdfs,
          const domain::MacroView& macro,
          const domain::FlagField& flag_field,
          const pipeline::TimeStepManager& time_step,
          const domain::ScalarView* temperature,
          const domain::ForceView* force_field,
          core::Index global_off_x, core::Index global_off_y,
          core::Index global_off_z,
          core::Index global_Nx, core::Index global_Ny,
          core::Index global_Nz)
{
    core::Index N = pdfs.num_nodes();
    core::Index step = time_step.step();
    int parity = time_step.parity();

    std::string fname = checkpoint_path(step);
    std::ofstream out(fname, std::ios::binary);
    if (!out.is_open()) {
        OPENCAL_ERROR("CheckpointManager: cannot write ", fname);
        return false;
    }

    // --- Header (44 bytes) ---
    write_uint64(out, MAGIC);
    write_uint32(out, VERSION);
    write_uint64(out, N);
    write_uint32(out, static_cast<uint32_t>(Q));  // safety check on restore
    write_uint64(out, step);
    write_int32(out, parity);

    // Flags for optional fields
    uint8_t has_temp = (temperature != nullptr) ? 1 : 0;
    uint8_t has_force = (force_field != nullptr && force_field->fx_data() != nullptr) ? 1 : 0;
    out.write(reinterpret_cast<const char*>(&has_temp), 1);
    out.write(reinterpret_cast<const char*>(&has_force), 1);
    // padding to 8-byte alignment (6 bytes unused)
    char pad0[6] = {};
    out.write(pad0, 6);

    // --- V2 MPI block metadata (56 bytes) ---
    // Global offset of this block within the full domain.
    write_uint64(out, static_cast<uint64_t>(global_off_x));
    write_uint64(out, static_cast<uint64_t>(global_off_y));
    write_uint64(out, static_cast<uint64_t>(global_off_z));
    // Total global grid dimensions (0 = serial / not set).
    write_uint64(out, static_cast<uint64_t>(global_Nx));
    write_uint64(out, static_cast<uint64_t>(global_Ny));
    write_uint64(out, static_cast<uint64_t>(global_Nz));
    // MPI rank and size from the singleton.
    {
        auto& mpi = communication::MpiGuard::instance();
        write_uint32(out, static_cast<uint32_t>(mpi.rank()));
        write_uint32(out, static_cast<uint32_t>(mpi.size()));
    }

    // --- PdfView: parity 0 then parity 1 ---
    for (int p = 0; p < 2; ++p) {
        for (int q = 0; q < Q; ++q) {
            for (core::Index i = 0; i < N; ++i) {
                core::real_t val = pdfs.f(i, q, p);
                write_real(out, val);
            }
        }
    }

    // --- MacroView ---
    for (core::Index i = 0; i < N; ++i) write_real(out, macro.rho(i));
    for (core::Index i = 0; i < N; ++i) write_real(out, macro.ux(i));
    for (core::Index i = 0; i < N; ++i) write_real(out, macro.uy(i));
    for (core::Index i = 0; i < N; ++i) write_real(out, macro.uz(i));

    // --- FlagField ---
    for (core::Index i = 0; i < N; ++i) {
        uint8_t flag = static_cast<uint8_t>(flag_field.get_flag(i));
        out.write(reinterpret_cast<const char*>(&flag), 1);
    }

    // --- Optional: ScalarView (temperature) ---
    if (has_temp) {
        for (core::Index i = 0; i < N; ++i)
            write_real(out, temperature->value(i));
    }

    // --- Optional: ForceView ---
    if (has_force) {
        for (core::Index i = 0; i < N; ++i) {
            auto F = force_field->force(i);
            write_real(out, F[0]);
            write_real(out, F[1]);
            write_real(out, F[2]);
        }
    }

    // Footer checksum
    uint64_t chk = compute_checksum(out);
    write_uint64(out, chk);

    // Verify the stream is still healthy after all writes.
    if (!out.good()) {
        OPENCAL_ERROR("CheckpointManager: stream error while writing ", fname,
                      " — checkpoint may be corrupt");
        return false;
    }

    OPENCAL_INFO("Checkpoint saved: ", fname, " (step=", step, ")");

    // Auto-cleanup old checkpoints
    if (keep_count_ > 0) cleanup();

    return true;
}

template <typename Lattice>
bool CheckpointManager<Lattice>::restore(domain::PdfView<Lattice>& pdfs,
             domain::MacroView& macro,
             domain::FlagField& flag_field,
             pipeline::TimeStepManager& time_step,
             core::Index& step,
             domain::ScalarView* temperature,
             domain::ForceView* force_field,
             core::Index* out_global_off_x, core::Index* out_global_off_y,
             core::Index* out_global_off_z,
             core::Index* out_global_Nx, core::Index* out_global_Ny,
             core::Index* out_global_Nz)
{
    auto cps = list();
    if (cps.empty()) {
        OPENCAL_ERROR("CheckpointManager: no checkpoints in ", dir_);
        return false;
    }

    // Restore from latest (highest step)
    return restore_from(checkpoint_path(cps.back()), pdfs, macro, flag_field,
                        time_step, step, temperature, force_field,
                        out_global_off_x, out_global_off_y, out_global_off_z,
                        out_global_Nx, out_global_Ny, out_global_Nz);
}

template <typename Lattice>
bool CheckpointManager<Lattice>::restore_from(const std::string& filepath,
                  domain::PdfView<Lattice>& pdfs,
                  domain::MacroView& macro,
                  domain::FlagField& flag_field,
                  pipeline::TimeStepManager& time_step,
                  core::Index& step,
                  domain::ScalarView* temperature,
                  domain::ForceView* force_field,
                  core::Index* out_global_off_x, core::Index* out_global_off_y,
                  core::Index* out_global_off_z,
                  core::Index* out_global_Nx, core::Index* out_global_Ny,
                  core::Index* out_global_Nz)
{
    std::ifstream in(filepath, std::ios::binary);
    if (!in.is_open()) {
        OPENCAL_ERROR("CheckpointManager: cannot read ", filepath);
        return false;
    }

    // --- Header ---
    uint64_t magic = read_uint64(in);
    if (magic != MAGIC) {
        OPENCAL_ERROR("CheckpointManager: bad magic in ", filepath);
        return false;
    }
    uint32_t version = read_uint32(in);
    core::Index N = read_uint64(in);
    uint32_t ck_q = read_uint32(in);

    if (N != pdfs.num_nodes()) {
        OPENCAL_ERROR("CheckpointManager: node count mismatch (ckpt=",
                      std::to_string(N), " field=", std::to_string(pdfs.num_nodes()), ")");
        return false;
    }
    if (ck_q != static_cast<uint32_t>(Q)) {
        OPENCAL_ERROR("CheckpointManager: Q mismatch (ckpt=",
                      std::to_string(ck_q), " lattice=", std::to_string(Q), ")");
        return false;
    }

    step = read_uint64(in);
    int parity = read_int32(in);

    uint8_t has_temp, has_force;
    in.read(reinterpret_cast<char*>(&has_temp), 1);
    in.read(reinterpret_cast<char*>(&has_force), 1);
    in.seekg(6, std::ios::cur);  // skip padding (6 bytes)

    // --- V2 MPI block metadata ---
    if (version >= 2) {
        core::Index gox = static_cast<core::Index>(read_uint64(in));
        core::Index goy = static_cast<core::Index>(read_uint64(in));
        core::Index goz = static_cast<core::Index>(read_uint64(in));
        core::Index gnx = static_cast<core::Index>(read_uint64(in));
        core::Index gny = static_cast<core::Index>(read_uint64(in));
        core::Index gnz = static_cast<core::Index>(read_uint64(in));
        uint32_t ck_rank = read_uint32(in);
        uint32_t ck_size = read_uint32(in);

        if (out_global_off_x) *out_global_off_x = gox;
        if (out_global_off_y) *out_global_off_y = goy;
        if (out_global_off_z) *out_global_off_z = goz;
        if (out_global_Nx)    *out_global_Nx    = gnx;
        if (out_global_Ny)    *out_global_Ny    = gny;
        if (out_global_Nz)    *out_global_Nz    = gnz;

        // Validate MPI rank/size consistency
        auto& mpi = communication::MpiGuard::instance();
        if (mpi.enabled()) {
            if (ck_size != static_cast<uint32_t>(mpi.size())) {
                OPENCAL_WARN("CheckpointManager: MPI size mismatch (ckpt=",
                             ck_size, " current=", mpi.size(),
                             ") — restart may use wrong decomposition");
            }
        }
    } else {
        // V1 file — no MPI metadata, zero out the output pointers
        if (out_global_off_x) *out_global_off_x = 0;
        if (out_global_off_y) *out_global_off_y = 0;
        if (out_global_off_z) *out_global_off_z = 0;
        if (out_global_Nx)    *out_global_Nx    = 0;
        if (out_global_Ny)    *out_global_Ny    = 0;
        if (out_global_Nz)    *out_global_Nz    = 0;
    }

    // --- PdfView ---
    for (int p = 0; p < 2; ++p) {
        for (int q = 0; q < Q; ++q) {
            for (core::Index i = 0; i < N; ++i) {
                pdfs.f(i, q, p) = read_real(in);
            }
        }
    }

    // --- MacroView ---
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
    if (has_force && force_field && force_field->fx_data() != nullptr) {
        for (core::Index i = 0; i < N; ++i) {
            core::real_t fx = read_real(in);
            core::real_t fy = read_real(in);
            core::real_t fz = read_real(in);
            force_field->set_force(i, {fx, fy, fz});
        }
    }

    // Set time state: advance to the restored step.
    // NOTE: This loops step times — O(step) cost.  Warn if step is large.
    if (step > 1'000'000) {
        OPENCAL_WARN("CheckpointManager::restore_from: advancing TimeStepManager ",
                     step, " steps — this is O(n) and may be slow. "
                     "Consider adding a direct TimeStepManager::set_step() accessor.");
    }
    time_step = pipeline::TimeStepManager{};  // reset
    for (core::Index s = 0; s < step; ++s)
        time_step.advance();

    OPENCAL_INFO("Checkpoint restored: ", filepath, " (step=", step, ")");
    return true;
}

template <typename Lattice>
std::vector<core::Index> CheckpointManager<Lattice>::list() const {
    std::vector<core::Index> steps;
    std::string expected_suffix = ".ckpt";
    auto& mpi = communication::MpiGuard::instance();
    if (mpi.enabled()) {
        expected_suffix = "_r" + std::to_string(mpi.rank()) + ".ckpt";
    }

    for (auto& entry : std::filesystem::directory_iterator(dir_)) {
        std::string name = entry.path().filename().string();
        if (name.size() > expected_suffix.size() &&
            name.substr(name.size() - expected_suffix.size()) == expected_suffix) {
            try {
                core::Index s = std::stoull(name.substr(0, name.size() - expected_suffix.size()));
                steps.push_back(s);
            } catch (const std::exception& ex) {
                OPENCAL_WARN("CheckpointManager::list: failed to parse filename '",
                             name, "': ", ex.what());
            } catch (...) {
                OPENCAL_WARN("CheckpointManager::list: unknown error parsing '", name, "'");
            }
        }
    }
    std::sort(steps.begin(), steps.end());
    return steps;
}

template <typename Lattice>
std::string CheckpointManager<Lattice>::checkpoint_path(core::Index step) const {
    std::ostringstream oss;
    oss << dir_ << "/" << std::setw(12) << std::setfill('0') << step;
    // MPI: append rank suffix so ranks don't overwrite each other
    auto& mpi = communication::MpiGuard::instance();
    if (mpi.enabled())
        oss << "_r" << mpi.rank();
    oss << ".ckpt";
    return oss.str();
}

template <typename Lattice>
void CheckpointManager<Lattice>::cleanup() {
    auto cps = list();
    if (static_cast<int>(cps.size()) <= keep_count_) return;
    int to_delete = static_cast<int>(cps.size()) - keep_count_;
    for (int i = 0; i < to_delete; ++i) {
        std::string path = checkpoint_path(cps[i]);
        try {
            std::filesystem::remove(path);
            OPENCAL_DEBUG("CheckpointManager::cleanup: removed ", path);
        } catch (const std::exception& ex) {
            OPENCAL_WARN("CheckpointManager::cleanup: failed to remove '",
                         path, "': ", ex.what());
        }
    }
}

template <typename Lattice>
void CheckpointManager<Lattice>::write_uint64(std::ofstream& out, uint64_t v) {
    out.write(reinterpret_cast<const char*>(&v), 8);
}
template <typename Lattice>
void CheckpointManager<Lattice>::write_uint32(std::ofstream& out, uint32_t v) {
    out.write(reinterpret_cast<const char*>(&v), 4);
}
template <typename Lattice>
void CheckpointManager<Lattice>::write_int32(std::ofstream& out, int32_t v) {
    out.write(reinterpret_cast<const char*>(&v), 4);
}
template <typename Lattice>
void CheckpointManager<Lattice>::write_real(std::ofstream& out, core::real_t v) {
    out.write(reinterpret_cast<const char*>(&v), sizeof(core::real_t));
}

template <typename Lattice>
uint64_t CheckpointManager<Lattice>::read_uint64(std::ifstream& in) {
    uint64_t v = 0;
    in.read(reinterpret_cast<char*>(&v), 8);
    return v;
}
template <typename Lattice>
uint32_t CheckpointManager<Lattice>::read_uint32(std::ifstream& in) {
    uint32_t v = 0;
    in.read(reinterpret_cast<char*>(&v), 4);
    return v;
}
template <typename Lattice>
int32_t CheckpointManager<Lattice>::read_int32(std::ifstream& in) {
    int32_t v = 0;
    in.read(reinterpret_cast<char*>(&v), 4);
    return v;
}
template <typename Lattice>
core::real_t CheckpointManager<Lattice>::read_real(std::ifstream& in) {
    core::real_t v = 0;
    in.read(reinterpret_cast<char*>(&v), sizeof(core::real_t));
    return v;
}

template <typename Lattice>
uint64_t CheckpointManager<Lattice>::compute_checksum(std::ofstream& /*out*/) {
    // STUB: returns a fixed sentinel value, not a real checksum.
    // A real implementation should use xxHash or CRC32 over the written bytes.
    OPENCAL_DEBUG("CheckpointManager::compute_checksum: using stub sentinel 0xDEADBEEFCAFEBABE");
    return 0xDEADBEEFCAFEBABEULL;
}

// Explicit instantiations
template class CheckpointManager<core::lattice::D2Q9>;
template class CheckpointManager<core::lattice::D3Q19>;
template class CheckpointManager<core::lattice::D3Q27>;

} // namespace opencal::io
