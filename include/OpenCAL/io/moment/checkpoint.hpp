#pragma once
// ============================================================================
//  checkpoint.hpp — versioned binary restart of the moment state
// ============================================================================
//
//  The file stores both layers in physical order (layer 0 then layer 1) so a
//  restore does not depend on which layer happened to be current.  The header
//  repeats every quantity needed to reject an incompatible grid or precision
//  before any buffer is touched, and a trailing checksum detects truncation.
//
//  Layout:
//
//      magic[8] version dim n_macro n_pi num_nodes macro_padded pi_padded
//      sizeof_macro sizeof_pi little_endian current step omega nx ny nz
//      layer0 macro, layer0 pi, layer1 macro, layer1 pi
//      checksum (uint64)
//
//  The checksum covers the header and payload, not itself.

#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/core/types.hpp>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace opencal::io::moment
{

    struct CheckpointInfo
    {
        std::uint64_t step{0};
        core::real_t omega{0};
        int current{0};
        int nx{0}, ny{0}, nz{0};
    };

    namespace detail
    {

        inline constexpr char kCheckpointMagic[8] = {
            'O', 'C', 'A', 'L', 'M', 'O', 'M', '\0'};
        inline constexpr std::uint32_t kCheckpointVersion = 1;

        inline bool is_little_endian()
        {
            const std::uint16_t probe = 1;
            return *reinterpret_cast<const std::uint8_t *>(&probe) == 1;
        }

        inline std::uint64_t hash_offset()
        {
            return 1469598103934665603ULL;
        }

        inline void hash_bytes(std::uint64_t &hash, const void *data,
                               std::size_t size)
        {
            const auto *bytes = static_cast<const std::uint8_t *>(data);
            for (std::size_t i = 0; i < size; ++i)
            {
                hash ^= bytes[i];
                hash *= 1099511628211ULL;
            }
        }

        class HashedWriter
        {
        public:
            explicit HashedWriter(const std::string &path)
                : out_(path, std::ios::binary | std::ios::trunc)
            {
                if (!out_)
                    throw std::runtime_error(
                        "checkpoint: cannot open " + path);
            }

            template <typename T>
            void value(const T &v)
            {
                write(&v, sizeof(T));
            }

            void bytes(const void *data, std::size_t size)
            {
                write(data, size);
            }

            /// Write a value without folding it into the checksum.
            template <typename T>
            void raw_value(const T &v)
            {
                out_.write(reinterpret_cast<const char *>(&v), sizeof(T));
                if (!out_)
                    throw std::runtime_error("checkpoint: checksum write failed");
            }

            std::uint64_t checksum() const { return hash_; }

            void close()
            {
                out_.flush();
                if (!out_)
                    throw std::runtime_error("checkpoint: flush failed");
            }

        private:
            void write(const void *data, std::size_t size)
            {
                out_.write(reinterpret_cast<const char *>(data),
                           static_cast<std::streamsize>(size));
                if (!out_)
                    throw std::runtime_error("checkpoint: write failed");
                hash_bytes(hash_, data, size);
            }

            std::ofstream out_;
            std::uint64_t hash_ = hash_offset();
        };

        class HashedReader
        {
        public:
            explicit HashedReader(const std::string &path)
                : in_(path, std::ios::binary)
            {
                if (!in_)
                    throw std::runtime_error(
                        "checkpoint: cannot open " + path);
            }

            template <typename T>
            void value(T &v)
            {
                read(&v, sizeof(T));
            }

            void bytes(void *data, std::size_t size)
            {
                read(data, size);
            }

            /// Read a value without folding it into the checksum.
            template <typename T>
            T raw_value()
            {
                T v{};
                in_.read(reinterpret_cast<char *>(&v), sizeof(T));
                if (!in_)
                    throw std::runtime_error("checkpoint: truncated checksum");
                return v;
            }

            std::uint64_t checksum() const { return hash_; }

        private:
            void read(void *data, std::size_t size)
            {
                in_.read(reinterpret_cast<char *>(data),
                         static_cast<std::streamsize>(size));
                if (!in_)
                    throw std::runtime_error("checkpoint: truncated file");
                hash_bytes(hash_, data, size);
            }

            std::ifstream in_;
            std::uint64_t hash_ = hash_offset();
        };

        inline std::size_t checked_elements(std::uint64_t padded,
                                            std::uint32_t components,
                                            std::uint32_t element_size,
                                            const char *what)
        {
            if (padded == 0 || components == 0 || element_size == 0)
                throw std::runtime_error(std::string("checkpoint: invalid ") +
                                         what + " size");
            return static_cast<std::size_t>(padded) * components * element_size;
        }

    } // namespace detail

    template <int D, class MacroT, class PiT>
    CheckpointInfo save_checkpoint(
        const std::string &path,
        const opencal::representation::moment::MomentStorage<D, MacroT, PiT> &storage,
        std::uint64_t step, core::real_t omega,
        int nx = 0, int ny = 0, int nz = 0)
    {
        using layout = opencal::representation::moment::MomentLayout<D>;

        const auto &layer0 = storage.state(0);
        const auto &layer1 = storage.state(1);

        const std::uint64_t macro_padded = layer0.macro.padded_nodes();
        const std::uint64_t pi_padded = layer0.pi.padded_nodes();
        if (layer1.macro.padded_nodes() != macro_padded ||
            layer1.pi.padded_nodes() != pi_padded)
            throw std::runtime_error("checkpoint: layers have different strides");

        const std::uint64_t macro_bytes = detail::checked_elements(
            macro_padded, layout::n_macro, sizeof(MacroT), "macro");
        const std::uint64_t pi_bytes = detail::checked_elements(
            pi_padded, layout::n_pi, sizeof(PiT), "pi");

        detail::HashedWriter writer(path);
        writer.bytes(detail::kCheckpointMagic,
                     sizeof(detail::kCheckpointMagic));

        const std::uint32_t version = detail::kCheckpointVersion;
        const std::uint32_t dim = static_cast<std::uint32_t>(D);
        const std::uint32_t n_macro =
            static_cast<std::uint32_t>(layout::n_macro);
        const std::uint32_t n_pi = static_cast<std::uint32_t>(layout::n_pi);
        const std::uint64_t num_nodes = storage.num_nodes();
        const std::uint32_t macro_size = static_cast<std::uint32_t>(sizeof(MacroT));
        const std::uint32_t pi_size = static_cast<std::uint32_t>(sizeof(PiT));
        const std::uint8_t little = detail::is_little_endian() ? 1 : 0;
        const std::int32_t current =
            static_cast<std::int32_t>(storage.current_index());
        const std::int32_t gx = nx, gy = ny, gz = nz;
        const double omega_stored = static_cast<double>(omega);

        writer.value(version);
        writer.value(dim);
        writer.value(n_macro);
        writer.value(n_pi);
        writer.value(num_nodes);
        writer.value(macro_padded);
        writer.value(pi_padded);
        writer.value(macro_size);
        writer.value(pi_size);
        writer.value(little);
        writer.value(current);
        writer.value(step);
        writer.value(omega_stored);
        writer.value(gx);
        writer.value(gy);
        writer.value(gz);

        writer.bytes(layer0.macro.data(), macro_bytes);
        writer.bytes(layer0.pi.data(), pi_bytes);
        writer.bytes(layer1.macro.data(), macro_bytes);
        writer.bytes(layer1.pi.data(), pi_bytes);

        const std::uint64_t checksum = writer.checksum();
        writer.raw_value(checksum);
        writer.close();

        return CheckpointInfo{step, omega, static_cast<int>(current), nx, ny,
                              nz};
    }

    template <int D, class MacroT, class PiT>
    CheckpointInfo load_checkpoint(
        const std::string &path,
        opencal::representation::moment::MomentStorage<D, MacroT, PiT> &storage)
    {
        using layout = opencal::representation::moment::MomentLayout<D>;
        detail::HashedReader reader(path);

        char magic[8]{};
        reader.bytes(magic, sizeof(magic));
        if (std::memcmp(magic, detail::kCheckpointMagic,
                        sizeof(detail::kCheckpointMagic)) != 0)
            throw std::runtime_error("checkpoint: bad magic in " + path);

        std::uint32_t version = 0, dim = 0, n_macro = 0, n_pi = 0;
        std::uint64_t num_nodes = 0, macro_padded = 0, pi_padded = 0;
        std::uint32_t macro_size = 0, pi_size = 0;
        std::uint8_t little = 0;
        std::int32_t current = 0;
        std::uint64_t step = 0;
        double omega = 0.0;
        std::int32_t nx = 0, ny = 0, nz = 0;

        reader.value(version);
        reader.value(dim);
        reader.value(n_macro);
        reader.value(n_pi);
        reader.value(num_nodes);
        reader.value(macro_padded);
        reader.value(pi_padded);
        reader.value(macro_size);
        reader.value(pi_size);
        reader.value(little);
        reader.value(current);
        reader.value(step);
        reader.value(omega);
        reader.value(nx);
        reader.value(ny);
        reader.value(nz);

        if (version != detail::kCheckpointVersion)
            throw std::runtime_error("checkpoint: unsupported version");
        if (dim != static_cast<std::uint32_t>(D) ||
            n_macro != static_cast<std::uint32_t>(layout::n_macro) ||
            n_pi != static_cast<std::uint32_t>(layout::n_pi))
            throw std::runtime_error("checkpoint: layout mismatch");
        if (num_nodes != storage.num_nodes())
            throw std::runtime_error("checkpoint: node count mismatch");

        auto &layer0 = storage.state(0);
        auto &layer1 = storage.state(1);
        if (macro_padded != layer0.macro.padded_nodes() ||
            pi_padded != layer0.pi.padded_nodes())
            throw std::runtime_error("checkpoint: stride mismatch");
        if (macro_size != sizeof(MacroT) || pi_size != sizeof(PiT))
            throw std::runtime_error("checkpoint: element size mismatch");
        if ((little != 0) != detail::is_little_endian())
            throw std::runtime_error("checkpoint: byte order mismatch");
        if (current != 0 && current != 1)
            throw std::runtime_error("checkpoint: invalid layer index");

        if (nx > 0 || ny > 0 || nz > 0)
        {
            const std::uint64_t extents =
                static_cast<std::uint64_t>(nx) *
                static_cast<std::uint64_t>(ny) *
                static_cast<std::uint64_t>(nz);
            if (nx <= 0 || ny <= 0 || nz <= 0 || extents != num_nodes)
                throw std::runtime_error("checkpoint: grid extent mismatch");
        }

        const std::uint64_t macro_bytes = detail::checked_elements(
            macro_padded, layout::n_macro, sizeof(MacroT), "macro");
        const std::uint64_t pi_bytes = detail::checked_elements(
            pi_padded, layout::n_pi, sizeof(PiT), "pi");

        reader.bytes(layer0.macro.data(), macro_bytes);
        reader.bytes(layer0.pi.data(), pi_bytes);
        reader.bytes(layer1.macro.data(), macro_bytes);
        reader.bytes(layer1.pi.data(), pi_bytes);

        const std::uint64_t stored = reader.raw_value<std::uint64_t>();
        if (stored != reader.checksum())
            throw std::runtime_error("checkpoint: checksum mismatch");

        storage.set_current_index(current);
        return CheckpointInfo{step, static_cast<core::real_t>(omega), current,
                              nx, ny, nz};
    }

} // namespace opencal::io::moment
