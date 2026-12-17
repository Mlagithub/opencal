// ============================================================================
//  checkpoint.cpp — checkpoint file manager and the PDF restart codec
// ============================================================================

#include <OpenCAL/io/checkpoint.hpp>
#include <OpenCAL/io/checkpoint_codec_pdf.hpp>

#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/lattice/D3Q19.hpp>
#include <OpenCAL/core/lattice/D3Q27.hpp>
#include <OpenCAL/io/logger.hpp>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

namespace opencal::io
{

namespace
{

constexpr uint64_t kMagic = 0x004C41434E45504FULL; // "OPENCAL\0" LE
constexpr uint32_t kVersion = 2;
constexpr uint64_t kChecksumSentinel = 0xDEADBEEFCAFEBABEULL;

void write_uint64(std::ostream &out, uint64_t v)
{
    out.write(reinterpret_cast<const char *>(&v), 8);
}
void write_uint32(std::ostream &out, uint32_t v)
{
    out.write(reinterpret_cast<const char *>(&v), 4);
}
void write_int32(std::ostream &out, int32_t v)
{
    out.write(reinterpret_cast<const char *>(&v), 4);
}
void write_real(std::ostream &out, core::real_t v)
{
    out.write(reinterpret_cast<const char *>(&v), sizeof(core::real_t));
}

uint64_t read_uint64(std::istream &in)
{
    uint64_t v = 0;
    in.read(reinterpret_cast<char *>(&v), 8);
    return v;
}
uint32_t read_uint32(std::istream &in)
{
    uint32_t v = 0;
    in.read(reinterpret_cast<char *>(&v), 4);
    return v;
}
int32_t read_int32(std::istream &in)
{
    int32_t v = 0;
    in.read(reinterpret_cast<char *>(&v), 4);
    return v;
}
core::real_t read_real(std::istream &in)
{
    core::real_t v = 0;
    in.read(reinterpret_cast<char *>(&v), sizeof(core::real_t));
    return v;
}

} // namespace

// ============================================================================
//  CheckpointManager — file naming, retention, stream lifetime
// ============================================================================

CheckpointManager::CheckpointManager(std::string checkpoint_dir, int keep_count)
    : dir_(std::move(checkpoint_dir)), keep_count_(keep_count)
{
    std::filesystem::create_directories(dir_);
}

bool CheckpointManager::save(core::Index step, const ICheckpointCodec &codec)
{
    const std::string fname = path_for(step);
    const bool ok = save_to_path(fname, step, codec);
    // 保留策略放在发布成功之后：清理会列举目录，写在失败路径上只会删掉
    // 仍然有效的旧快照。
    if (ok && keep_count_ > 0)
        cleanup();
    return ok;
}

bool CheckpointManager::save_to_path(const std::string &filepath,
                                     core::Index step,
                                     const ICheckpointCodec &codec)
{
    // Write beside the target and rename: a crash mid-write must not leave a
    // truncated file that the next restore would pick as the newest snapshot.
    const std::string tmp = filepath + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out.is_open())
        {
            OPENCAL_ERROR("CheckpointManager: cannot write ", tmp);
            return false;
        }

        codec.write(out);
        out.flush();

        if (!out.good())
        {
            OPENCAL_ERROR("CheckpointManager: stream error while writing ", tmp,
                          " — discarded");
            out.close();
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            return false;
        }
    }

    std::error_code ec;
    std::filesystem::remove(filepath, ec);
    std::filesystem::rename(tmp, filepath, ec);
    if (ec)
    {
        OPENCAL_ERROR("CheckpointManager: cannot publish ", filepath, ": ",
                      ec.message());
        std::filesystem::remove(tmp, ec);
        return false;
    }

    OPENCAL_INFO("Checkpoint saved: ", filepath, " (step=", step, ")");
    return true;
}

bool CheckpointManager::restore(ICheckpointCodec &codec)
{
    auto cps = list();
    if (cps.empty())
    {
        OPENCAL_ERROR("CheckpointManager: no checkpoints in ", dir_);
        return false;
    }

    return restore_from(path_for(cps.back()), codec);
}

bool CheckpointManager::restore_from(const std::string &filepath,
                                     ICheckpointCodec &codec)
{
    std::ifstream in(filepath, std::ios::binary);
    if (!in.is_open())
    {
        OPENCAL_ERROR("CheckpointManager: cannot read ", filepath);
        return false;
    }

    try
    {
        codec.read(in);
    }
    catch (const std::exception &ex)
    {
        OPENCAL_ERROR("CheckpointManager: ", filepath, ": ", ex.what());
        return false;
    }

    OPENCAL_INFO("Checkpoint restored: ", filepath);
    return true;
}

std::vector<core::Index> CheckpointManager::list() const
{
    std::vector<core::Index> steps;
    std::string expected_suffix = ".ckpt";
    auto &mpi = communication::MpiGuard::instance();
    if (mpi.enabled())
    {
        expected_suffix = "_r" + std::to_string(mpi.rank()) + ".ckpt";
    }

    for (auto &entry : std::filesystem::directory_iterator(dir_))
    {
        std::string name = entry.path().filename().string();
        if (name.size() > expected_suffix.size() &&
            name.substr(name.size() - expected_suffix.size()) == expected_suffix)
        {
            try
            {
                core::Index s = std::stoull(name.substr(0, name.size() - expected_suffix.size()));
                steps.push_back(s);
            }
            catch (const std::exception &ex)
            {
                OPENCAL_WARN("CheckpointManager::list: failed to parse filename '",
                             name, "': ", ex.what());
            }
            catch (...)
            {
                OPENCAL_WARN("CheckpointManager::list: unknown error parsing '", name, "'");
            }
        }
    }
    std::sort(steps.begin(), steps.end());
    return steps;
}

std::string CheckpointManager::path_for(core::Index step) const
{
    std::ostringstream oss;
    oss << dir_ << "/" << std::setw(12) << std::setfill('0') << step;
    // MPI: append rank suffix so ranks don't overwrite each other
    auto &mpi = communication::MpiGuard::instance();
    if (mpi.enabled())
        oss << "_r" << mpi.rank();
    oss << ".ckpt";
    return oss.str();
}

std::vector<std::string>
CheckpointManager::stale_paths_after(core::Index incoming_step) const
{
    if (keep_count_ <= 0)
        return {};

    // 待写入的这一份也参与保留窗口：否则 keep=1 时上一份永远删不掉。
    auto steps = list();
    if (std::find(steps.begin(), steps.end(), incoming_step) == steps.end())
        steps.push_back(incoming_step);
    std::sort(steps.begin(), steps.end());
    if (static_cast<int>(steps.size()) <= keep_count_)
        return {};

    const std::size_t drop =
        steps.size() - static_cast<std::size_t>(keep_count_);
    std::vector<std::string> stale;
    stale.reserve(drop);
    for (std::size_t i = 0; i < drop; ++i)
    {
        // 乱序提交时 incoming 可能落在窗口外，但它就是刚写完的那份，不能删。
        if (steps[i] == incoming_step)
            continue;
        stale.push_back(path_for(steps[i]));
    }
    return stale;
}

void CheckpointManager::cleanup()
{
    auto cps = list();
    if (static_cast<int>(cps.size()) <= keep_count_)
        return;
    int to_delete = static_cast<int>(cps.size()) - keep_count_;
    for (int i = 0; i < to_delete; ++i)
    {
        std::string path = path_for(cps[i]);
        try
        {
            std::filesystem::remove(path);
            OPENCAL_DEBUG("CheckpointManager::cleanup: removed ", path);
        }
        catch (const std::exception &ex)
        {
            OPENCAL_WARN("CheckpointManager::cleanup: failed to remove '",
                         path, "': ", ex.what());
        }
    }
}

// ============================================================================
//  PdfCheckpointCodec — the PDF on-disk layout
// ============================================================================

template <typename Lattice>
PdfCheckpointCodec<Lattice>::PdfCheckpointCodec(
    opencal::representation::pdf::PdfView<Lattice> &pdfs,
    opencal::representation::pdf::MacroView &macro,
    domain::FlagField &flag_field,
    pipeline::TimeStepManager &time_step,
    opencal::representation::pdf::ScalarView *temperature,
    domain::ForceView *force_field,
    BlockInfo block)
    : pdfs_(pdfs), macro_(macro), flag_field_(flag_field), time_step_(time_step),
      temperature_(temperature), force_field_(force_field), block_(block)
{
}

template <typename Lattice>
RepresentationKind PdfCheckpointCodec<Lattice>::representation() const
{
    return RepresentationKind::Pdf;
}

template <typename Lattice>
void PdfCheckpointCodec<Lattice>::write(std::ostream &out) const
{
    constexpr int Q = Lattice::Q;
    const core::Index N = pdfs_.num_nodes();

    write_uint64(out, kMagic);
    write_uint32(out, kVersion);
    write_uint64(out, static_cast<uint64_t>(N));
    write_uint32(out, static_cast<uint32_t>(Q)); // safety check on restore
    write_uint64(out, static_cast<uint64_t>(time_step_.step()));
    write_int32(out, time_step_.parity());

    const uint8_t has_temp = (temperature_ != nullptr) ? 1 : 0;
    const uint8_t has_force =
        (force_field_ != nullptr && force_field_->fx_data() != nullptr) ? 1 : 0;
    out.write(reinterpret_cast<const char *>(&has_temp), 1);
    out.write(reinterpret_cast<const char *>(&has_force), 1);
    char pad0[6] = {};
    out.write(pad0, 6);

    // Global placement of this block, so a restart can validate decomposition.
    write_uint64(out, static_cast<uint64_t>(block_.off_x));
    write_uint64(out, static_cast<uint64_t>(block_.off_y));
    write_uint64(out, static_cast<uint64_t>(block_.off_z));
    write_uint64(out, static_cast<uint64_t>(block_.nx));
    write_uint64(out, static_cast<uint64_t>(block_.ny));
    write_uint64(out, static_cast<uint64_t>(block_.nz));
    {
        auto &mpi = communication::MpiGuard::instance();
        write_uint32(out, static_cast<uint32_t>(mpi.rank()));
        write_uint32(out, static_cast<uint32_t>(mpi.size()));
    }

    // Both parities, each component contiguous.
    for (int p = 0; p < 2; ++p)
        for (int q = 0; q < Q; ++q)
            for (core::Index i = 0; i < N; ++i)
                write_real(out, pdfs_.f(i, q, p));

    for (core::Index i = 0; i < N; ++i) write_real(out, macro_.rho(i));
    for (core::Index i = 0; i < N; ++i) write_real(out, macro_.ux(i));
    for (core::Index i = 0; i < N; ++i) write_real(out, macro_.uy(i));
    for (core::Index i = 0; i < N; ++i) write_real(out, macro_.uz(i));

    for (core::Index i = 0; i < N; ++i)
    {
        const uint8_t flag = static_cast<uint8_t>(flag_field_.get_flag(i));
        out.write(reinterpret_cast<const char *>(&flag), 1);
    }

    if (has_temp)
        for (core::Index i = 0; i < N; ++i)
            write_real(out, temperature_->value(i));

    if (has_force)
        for (core::Index i = 0; i < N; ++i)
        {
            auto F = force_field_->force(i);
            write_real(out, F[0]);
            write_real(out, F[1]);
            write_real(out, F[2]);
        }

    write_uint64(out, kChecksumSentinel);
}

template <typename Lattice>
void PdfCheckpointCodec<Lattice>::read(std::istream &in)
{
    constexpr int Q = Lattice::Q;

    const uint64_t magic = read_uint64(in);
    if (magic != kMagic)
        throw std::runtime_error("bad magic");

    const uint32_t version = read_uint32(in);
    const core::Index N = static_cast<core::Index>(read_uint64(in));
    const uint32_t ck_q = read_uint32(in);

    if (N != pdfs_.num_nodes())
        throw std::runtime_error(
            "node count mismatch (checkpoint=" + std::to_string(N) +
            " field=" + std::to_string(pdfs_.num_nodes()) + ")");
    if (ck_q != static_cast<uint32_t>(Q))
        throw std::runtime_error(
            "direction count mismatch (checkpoint=" + std::to_string(ck_q) +
            " lattice=" + std::to_string(Q) + ")");

    const core::Index step = static_cast<core::Index>(read_uint64(in));
    const int parity = read_int32(in);

    uint8_t has_temp = 0, has_force = 0;
    in.read(reinterpret_cast<char *>(&has_temp), 1);
    in.read(reinterpret_cast<char *>(&has_force), 1);
    in.seekg(6, std::ios::cur); // padding

    if (version >= 2)
    {
        block_.off_x = static_cast<core::Index>(read_uint64(in));
        block_.off_y = static_cast<core::Index>(read_uint64(in));
        block_.off_z = static_cast<core::Index>(read_uint64(in));
        block_.nx = static_cast<core::Index>(read_uint64(in));
        block_.ny = static_cast<core::Index>(read_uint64(in));
        block_.nz = static_cast<core::Index>(read_uint64(in));
        const uint32_t ck_rank = read_uint32(in);
        const uint32_t ck_size = read_uint32(in);
        (void)ck_rank;

        auto &mpi = communication::MpiGuard::instance();
        if (mpi.enabled() && ck_size != static_cast<uint32_t>(mpi.size()))
            OPENCAL_WARN("PdfCheckpointCodec: MPI size mismatch (checkpoint=",
                         ck_size, " current=", mpi.size(),
                         ") — restart may use wrong decomposition");
    }
    else
    {
        block_ = BlockInfo{};
    }

    for (int p = 0; p < 2; ++p)
        for (int q = 0; q < Q; ++q)
            for (core::Index i = 0; i < N; ++i)
                pdfs_.f(i, q, p) = read_real(in);

    for (core::Index i = 0; i < N; ++i) macro_.rho(i) = read_real(in);
    for (core::Index i = 0; i < N; ++i) macro_.ux(i) = read_real(in);
    for (core::Index i = 0; i < N; ++i) macro_.uy(i) = read_real(in);
    for (core::Index i = 0; i < N; ++i) macro_.uz(i) = read_real(in);

    for (core::Index i = 0; i < N; ++i)
    {
        uint8_t f = 0;
        in.read(reinterpret_cast<char *>(&f), 1);
        flag_field_.set_flag(i, static_cast<NodeFlag>(f));
    }

    if (has_temp && temperature_)
        for (core::Index i = 0; i < N; ++i)
            temperature_->value(i) = read_real(in);

    if (has_force && force_field_ && force_field_->fx_data() != nullptr)
        for (core::Index i = 0; i < N; ++i)
        {
            const core::real_t fx = read_real(in);
            const core::real_t fy = read_real(in);
            const core::real_t fz = read_real(in);
            force_field_->set_force(i, {fx, fy, fz});
        }

    if (!in.good() && !in.eof())
        throw std::runtime_error("truncated payload");

    // Restore the clock directly instead of replaying every step.
    time_step_.set_step(step, parity);
}

// Explicit instantiations
template class PdfCheckpointCodec<core::lattice::D2Q9>;
template class PdfCheckpointCodec<core::lattice::D3Q19>;
template class PdfCheckpointCodec<core::lattice::D3Q27>;

} // namespace opencal::io
