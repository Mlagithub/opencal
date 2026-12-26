// ============================================================================
//  checkpoint.cpp — assembly snapshot codec, periodic writer, restore
// ============================================================================

#include <OpenCAL/pipeline/checkpoint.hpp>

#include <OpenCAL/communication/global_reduce.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/lattice_defs.hpp>
#include <OpenCAL/domain/flag_field.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>
#include <OpenCAL/io/atomic_file.hpp>
#include <OpenCAL/io/checkpoint.hpp>
#include <OpenCAL/io/logger.hpp>
#include <OpenCAL/observers/observation_services.hpp>
#include <OpenCAL/pipeline/driver.hpp>
#include <OpenCAL/pipeline/simulation_assembly.hpp>
#include <OpenCAL/representation/moment/state.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <istream>
#include <memory>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace opencal::pipeline
{

    namespace
    {

        constexpr std::uint64_t kMagic = 0x00504B434C41434FULL; // "OCALCKP\0"
        /// 版本 3 的尾部校验和是 CRC-64/XZ，块布局与版本 2 相同；版本 4 在文件头
        /// 记录全局几何、在块记录中记录偏移/halo/层号/周期标记，读取端按版本
        /// 区分新旧布局。版本 1 是“每 rank 恰好一块”的格式，读取时仍然接受。
        constexpr std::uint32_t kVersion = 4;
        constexpr std::uint32_t kGeometryVersion = 4;
        constexpr std::uint32_t kCrcVersion = 3;
        constexpr std::uint32_t kBlockVersion = 2;
        constexpr std::uint32_t kSingleBlockVersion = 1;
        constexpr std::uint64_t kFnvOffset = 1469598103934665603ULL;
        constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
        /// CRC-64/XZ 使用 ECMA-182 多项式的反射形式。
        constexpr std::uint64_t kCrc64Polynomial = 0xC96C5795D7870F42ULL;

        struct Crc64Tables
        {
            std::uint64_t entries[8][256]{};

            constexpr Crc64Tables()
            {
                for (std::uint32_t i = 0; i < 256; ++i)
                {
                    std::uint64_t crc = i;
                    for (int bit = 0; bit < 8; ++bit)
                        crc = (crc >> 1) ^
                              ((crc & 1ULL) ? kCrc64Polynomial : 0ULL);
                    entries[0][i] = crc;
                }
                for (std::uint32_t i = 0; i < 256; ++i)
                {
                    std::uint64_t crc = entries[0][i];
                    for (int k = 1; k < 8; ++k)
                    {
                        crc = entries[0][crc & 0xFF] ^ (crc >> 8);
                        entries[k][i] = crc;
                    }
                }
            }
        };

        inline constexpr Crc64Tables kCrc64Tables{};

        /// 版本 1/2 文件尾部的逐字节 FNV-1a，读取这些版本时使用。
        void fnv1a_update(std::uint64_t &hash, const void *data, std::size_t size)
        {
            const auto *bytes = static_cast<const std::uint8_t *>(data);
            for (std::size_t i = 0; i < size; ++i)
            {
                hash ^= bytes[i];
                hash *= kFnvPrime;
            }
        }

        /// 一次折叠 8 字节：8 张 256 项表让每次迭代的查表互不依赖，整块
        /// 吞吐不落在单个字节的串行乘法链上。小端下先读入字再异或进程值；
        /// 大端退回逐字节表项。
        void crc64_update(std::uint64_t &crc, const void *data, std::size_t size)
        {
            const auto *bytes = static_cast<const std::uint8_t *>(data);
            const auto &table = kCrc64Tables.entries;
            if constexpr (std::endian::native == std::endian::little)
            {
                while (size >= sizeof(std::uint64_t))
                {
                    std::uint64_t word = 0;
                    std::memcpy(&word, bytes, sizeof(word));
                    word ^= crc;
                    crc = table[7][word & 0xFF] ^
                          table[6][(word >> 8) & 0xFF] ^
                          table[5][(word >> 16) & 0xFF] ^
                          table[4][(word >> 24) & 0xFF] ^
                          table[3][(word >> 32) & 0xFF] ^
                          table[2][(word >> 40) & 0xFF] ^
                          table[1][(word >> 48) & 0xFF] ^
                          table[0][(word >> 56) & 0xFF];
                    bytes += sizeof(std::uint64_t);
                    size -= sizeof(std::uint64_t);
                }
            }
            while (size != 0)
            {
                crc = table[0][(crc ^ *bytes) & 0xFF] ^ (crc >> 8);
                ++bytes;
                --size;
            }
        }

        /// 校验和状态：版本 3 用 CRC-64/XZ，版本 1/2 用 FNV-1a。
        class Checksum
        {
        public:
            enum class Algorithm
            {
                Fnv1a,
                Crc64
            };

            explicit Checksum(Algorithm algorithm = Algorithm::Crc64)
                : algorithm_(algorithm)
            {
            }

            void reset(Algorithm algorithm)
            {
                algorithm_ = algorithm;
                fnv_ = kFnvOffset;
                crc_ = ~std::uint64_t{0};
            }

            void update(const void *data, std::size_t size)
            {
                if (algorithm_ == Algorithm::Crc64)
                    crc64_update(crc_, data, size);
                else
                    fnv1a_update(fnv_, data, size);
            }

            std::uint64_t value() const
            {
                return algorithm_ == Algorithm::Crc64 ? (crc_ ^ ~std::uint64_t{0})
                                                      : fnv_;
            }

        private:
            Algorithm algorithm_;
            std::uint64_t fnv_ = kFnvOffset;
            std::uint64_t crc_ = ~std::uint64_t{0};
        };

        /// Stream writer that folds every byte into a running checksum.
        class Writer
        {
        public:
            explicit Writer(std::ostream &out) : out_(out) {}

            template <typename T>
            void value(const T &v)
            {
                bytes(&v, sizeof(T));
            }

            void bytes(const void *data, std::size_t size)
            {
                out_.write(static_cast<const char *>(data),
                           static_cast<std::streamsize>(size));
                if (!out_)
                    throw std::runtime_error("checkpoint: write failed");
                hash_.update(data, size);
            }

            void reals(const core::real_t *data, std::size_t count)
            {
                bytes(data, count * sizeof(core::real_t));
            }

            std::uint64_t checksum() const { return hash_.value(); }

            void trailer(std::uint64_t checksum)
            {
                out_.write(reinterpret_cast<const char *>(&checksum),
                           sizeof(checksum));
                if (!out_)
                    throw std::runtime_error("checkpoint: trailer write failed");
            }

        private:
            std::ostream &out_;
            Checksum hash_;
        };

        /// 内存写入器：把快照序列化到一块连续缓冲区，校验和由落盘任务补齐。
        /// 主线程用它做 staging，后台任务只拿得到这份拷贝。
        class BufferWriter
        {
        public:
            explicit BufferWriter(std::vector<char> &out) : out_(out) {}

            template <typename T>
            void value(const T &v)
            {
                bytes(&v, sizeof(T));
            }

            void bytes(const void *data, std::size_t size)
            {
                const auto *first = static_cast<const char *>(data);
                out_.insert(out_.end(), first, first + size);
            }

            void reals(const core::real_t *data, std::size_t count)
            {
                bytes(data, count * sizeof(core::real_t));
            }

        private:
            std::vector<char> &out_;
        };

        /// Reader that recomputes the same checksum while reading.
        class Reader
        {
        public:
            explicit Reader(std::istream &in) : in_(in) {}

            /// 读取但不计入校验和：文件头的版本决定尾部用的是哪种算法。
            template <typename T>
            T raw_value()
            {
                T v{};
                in_.read(reinterpret_cast<char *>(&v), sizeof(T));
                if (!in_)
                    throw std::runtime_error("checkpoint: truncated file");
                return v;
            }

            void start_checksum(Checksum::Algorithm algorithm)
            {
                hash_.reset(algorithm);
            }

            void feed_checksum(const void *data, std::size_t size)
            {
                hash_.update(data, size);
            }

            template <typename T>
            T value()
            {
                T v{};
                bytes(&v, sizeof(T));
                return v;
            }

            void bytes(void *data, std::size_t size)
            {
                in_.read(static_cast<char *>(data),
                         static_cast<std::streamsize>(size));
                if (!in_)
                    throw std::runtime_error("checkpoint: truncated file");
                hash_.update(data, size);
            }

            void reals(core::real_t *data, std::size_t count)
            {
                bytes(data, count * sizeof(core::real_t));
            }

            /// 跳过一段不计入目标缓冲的字节，但仍逐块喂给校验和：校验遍历
            /// 与正式读取看到的是同一份字节流。
            void skip(std::size_t size)
            {
                std::array<char, 4096> chunk{};
                while (size != 0)
                {
                    const std::size_t n = std::min(size, chunk.size());
                    in_.read(chunk.data(), static_cast<std::streamsize>(n));
                    if (!in_)
                        throw std::runtime_error("checkpoint: truncated file");
                    hash_.update(chunk.data(), n);
                    size -= n;
                }
            }

            std::uint64_t checksum() const { return hash_.value(); }

            std::uint64_t trailer()
            {
                std::uint64_t stored = 0;
                in_.read(reinterpret_cast<char *>(&stored), sizeof(stored));
                if (!in_)
                    throw std::runtime_error("checkpoint: truncated checksum");
                return stored;
            }

        private:
            std::istream &in_;
            Checksum hash_;
        };

        template <class WriterT>
        void write_components(WriterT &writer, const domain::FieldStorage &storage)
        {
            const std::uint64_t count =
                static_cast<std::uint64_t>(storage.padded_nodes());
            for (core::Index c = 0; c < storage.num_components(); ++c)
                writer.reals(storage.component(c), static_cast<std::size_t>(count));
        }

        /// apply=false 时只检验并消费字节，不触碰 storage：恢复前的校验
        /// 遍历失败时目标状态必须保持原样，调用方才能安全地回到初始状态。
        void read_components(Reader &reader, domain::FieldStorage &storage,
                             bool apply)
        {
            const std::size_t count =
                static_cast<std::size_t>(storage.padded_nodes());
            const std::size_t bytes = count * sizeof(core::real_t);
            for (core::Index c = 0; c < storage.num_components(); ++c)
            {
                if (apply)
                    reader.reals(storage.component(c), count);
                else
                    reader.skip(bytes);
            }
        }

        std::string storage_name(const SimulationAssembly::Distribution &d)
        {
            return d.name;
        }

        /// 读取 moment 状态记录；返回文件声明的当前层号，apply=false 时不
        /// 改状态层号，供校验遍历与块间一致性检查使用。
        int read_moment_state(Reader &reader,
                              SimulationAssembly::Distribution &d,
                              const std::string &name, bool apply)
        {
            const std::uint64_t nodes = reader.value<std::uint64_t>();
            const std::uint32_t dim = reader.value<std::uint32_t>();
            const std::uint32_t n_macro = reader.value<std::uint32_t>();
            const std::uint32_t n_pi = reader.value<std::uint32_t>();
            const std::uint32_t current = reader.value<std::uint32_t>();

            int layer = 0;
            std::visit(
                [&](auto &storage)
                {
                    using storage_t = std::decay_t<decltype(storage)>;
                    if constexpr (std::is_same_v<storage_t, std::monostate>)
                    {
                        throw std::runtime_error(
                            "checkpoint: case has no moment storage for '" +
                            name + "'");
                    }
                    else
                    {
                        auto &state = storage.storage();
                        using layout =
                            typename std::decay_t<decltype(state)>::layout;
                        if (nodes != state.num_nodes() || dim != layout::dim ||
                            n_macro != layout::n_macro ||
                            n_pi != layout::n_pi)
                            throw std::runtime_error(
                                "checkpoint: moment layout mismatch for '" +
                                name + "'");
                        if (current != 0 && current != 1)
                            throw std::runtime_error(
                                "checkpoint: invalid moment layer for '" +
                                name + "'");
                        for (int l = 0; l < 2; ++l)
                        {
                            read_components(reader, state.state(l).macro,
                                            apply);
                            read_components(reader, state.state(l).pi, apply);
                        }
                        if (apply)
                            state.set_current_index(
                                static_cast<int>(current));
                        layer = static_cast<int>(current);
                    }
                },
                d.moment_storage);
            return layer;
        }

        // ── 块级记录：块是快照的单位，一个 rank 可能持有多块 ──────────────

        template <class WriterT>
        void write_distribution(WriterT &writer,
                                const SimulationAssembly::Distribution &d,
                                core::Index num_nodes)
        {
            const std::string name = storage_name(d);
            writer.value(static_cast<std::uint32_t>(name.size()));
            writer.bytes(name.data(), name.size());
            writer.value(static_cast<std::uint32_t>(d.lattice_tag));
            writer.value(static_cast<std::uint8_t>(d.representation));

            const bool pdf = d.representation == RepresentationKind::Pdf;
            const bool has_macro = pdf && d.macro_storage != nullptr;
            const bool has_force = pdf && d.force_storage != nullptr;
            writer.value(static_cast<std::uint8_t>(has_macro ? 1 : 0));
            writer.value(static_cast<std::uint8_t>(has_force ? 1 : 0));
            writer.value(static_cast<std::uint8_t>(0));
            writer.value(static_cast<std::uint8_t>(0));
            writer.value(static_cast<std::uint32_t>(d.scalar_views.size()));

            if (pdf)
            {
                const auto &pdfs = *d.pdf_storage();
                writer.value(static_cast<std::uint64_t>(pdfs.num_nodes()));
                writer.value(static_cast<std::uint64_t>(pdfs.padded_nodes()));
                writer.value(static_cast<std::uint32_t>(pdfs.num_components()));
                write_components(writer, pdfs);
                if (has_macro)
                    write_components(writer, *d.macro_storage);
                if (has_force)
                    write_components(writer, *d.force_storage);

                std::vector<std::string> names;
                names.reserve(d.scalar_views.size());
                for (const auto &entry : d.scalar_views)
                    names.push_back(entry.first);
                std::sort(names.begin(), names.end());
                for (const auto &scalar : names)
                {
                    writer.value(static_cast<std::uint32_t>(scalar.size()));
                    writer.bytes(scalar.data(), scalar.size());
                    writer.reals(d.scalar_views.at(scalar).data(),
                                 static_cast<std::size_t>(num_nodes));
                }
            }
            else
            {
                // Moment state: rho/u and the deviatoric second moment in two
                // layers, so a restore does not depend on which layer was live.
                std::visit(
                    [&](const auto &storage)
                    {
                        using storage_t = std::decay_t<decltype(storage)>;
                        if constexpr (std::is_same_v<storage_t, std::monostate>)
                        {
                            throw std::runtime_error(
                                "checkpoint: moment distribution has no storage");
                        }
                        else
                        {
                            auto &state = storage.storage();
                            using layout =
                                typename std::decay_t<decltype(state)>::layout;
                            writer.value(static_cast<std::uint64_t>(
                                state.num_nodes()));
                            writer.value(
                                static_cast<std::uint32_t>(layout::dim));
                            writer.value(
                                static_cast<std::uint32_t>(layout::n_macro));
                            writer.value(static_cast<std::uint32_t>(layout::n_pi));
                            writer.value(static_cast<std::uint32_t>(
                                state.current_index()));
                            for (int layer = 0; layer < 2; ++layer)
                            {
                                write_components(writer,
                                                 state.state(layer).macro);
                                write_components(writer, state.state(layer).pi);
                            }
                        }
                    },
                    d.moment_storage);
            }
        }

        /// 返回 moment 分布声明的当前层号；PDF 分布返回空。
        std::optional<int> read_distribution(
            Reader &reader, SimulationAssembly::Distribution &d,
            core::Index num_nodes, bool apply)
        {
            const auto name_size = reader.value<std::uint32_t>();
            std::string name(name_size, '\0');
            reader.bytes(name.data(), name.size());
            const auto lattice = reader.value<std::uint32_t>();
            const auto representation =
                static_cast<RepresentationKind>(reader.value<std::uint8_t>());
            const bool has_macro = reader.value<std::uint8_t>() != 0;
            const bool has_force = reader.value<std::uint8_t>() != 0;
            (void)reader.value<std::uint8_t>();
            (void)reader.value<std::uint8_t>();
            const auto n_scalars = reader.value<std::uint32_t>();

            if (name != storage_name(d))
                throw std::runtime_error("checkpoint: distribution '" + name +
                                         "' does not exist in this case");
            if (lattice != static_cast<std::uint32_t>(d.lattice_tag))
                throw std::runtime_error("checkpoint: lattice mismatch for '" +
                                         name + "'");
            if (representation != d.representation)
                throw std::runtime_error("checkpoint: representation mismatch for '" +
                                         name + "'");

            if (representation == RepresentationKind::Pdf)
            {
                const std::uint64_t nodes = reader.value<std::uint64_t>();
                const std::uint64_t padded = reader.value<std::uint64_t>();
                const std::uint32_t components = reader.value<std::uint32_t>();

                auto &pdfs = *d.pdf_storage();
                if (nodes != pdfs.num_nodes() || padded != pdfs.padded_nodes() ||
                    components != pdfs.num_components())
                    throw std::runtime_error(
                        "checkpoint: layout mismatch for distribution '" + name +
                        "'");
                read_components(reader, pdfs, apply);

                if (has_macro)
                {
                    if (!d.macro_storage)
                        throw std::runtime_error(
                            "checkpoint: case has no macro field for '" + name +
                            "'");
                    read_components(reader, *d.macro_storage, apply);
                }
                if (has_force)
                {
                    if (!d.force_storage)
                        throw std::runtime_error(
                            "checkpoint: case has no force field for '" + name +
                            "'");
                    read_components(reader, *d.force_storage, apply);
                }

                if (n_scalars != d.scalar_views.size())
                    throw std::runtime_error(
                        "checkpoint: scalar field count mismatch for '" + name +
                        "'");
                const std::size_t scalar_bytes =
                    static_cast<std::size_t>(num_nodes) *
                    sizeof(core::real_t);
                for (std::uint32_t s = 0; s < n_scalars; ++s)
                {
                    const auto scalar_size = reader.value<std::uint32_t>();
                    std::string scalar(scalar_size, '\0');
                    reader.bytes(scalar.data(), scalar.size());
                    auto it = d.scalar_views.find(scalar);
                    if (it == d.scalar_views.end())
                        throw std::runtime_error(
                            "checkpoint: unknown scalar field '" + scalar + "'");
                    if (apply)
                        reader.reals(it->second.data(),
                                     static_cast<std::size_t>(num_nodes));
                    else
                        reader.skip(scalar_bytes);
                }
                return std::nullopt;
            }
            return read_moment_state(reader, d, name, apply);
        }

        template <class WriterT>
        void write_block(WriterT &writer,
                         const SimulationAssembly::BlockState &blk)
        {
            writer.value(static_cast<std::uint32_t>(blk.block_id()));
            const domain::BlockDomain block_domain = blk.domain();
            writer.value(static_cast<std::uint64_t>(block_domain.off_x()));
            writer.value(static_cast<std::uint64_t>(block_domain.off_y()));
            writer.value(static_cast<std::uint64_t>(block_domain.off_z()));
            writer.value(static_cast<std::uint32_t>(block_domain.halo_x()));
            writer.value(static_cast<std::uint32_t>(block_domain.halo_y()));
            writer.value(static_cast<std::uint32_t>(block_domain.halo_z()));
            writer.value(static_cast<std::uint32_t>(block_domain.level()));
            writer.value(static_cast<std::uint32_t>((block_domain.per_x() ? 1u : 0u) |
                                                    (block_domain.per_y() ? 2u : 0u) |
                                                    (block_domain.per_z() ? 4u : 0u)));
            writer.value(static_cast<std::uint64_t>(blk.nx));
            writer.value(static_cast<std::uint64_t>(blk.ny));
            writer.value(static_cast<std::uint64_t>(blk.nz));
            writer.value(
                static_cast<std::uint32_t>(blk.distributions.size()));
            for (const auto &d : blk.distributions)
                write_distribution(writer, d, blk.num_nodes());

            if (blk.flag_field)
            {
                const core::Index n = blk.flag_field->num_nodes();
                writer.value(static_cast<std::uint64_t>(n));
                std::vector<std::uint8_t> flags(static_cast<std::size_t>(n));
                for (core::Index i = 0; i < n; ++i)
                    flags[static_cast<std::size_t>(i)] =
                        static_cast<std::uint8_t>(blk.flag_field->get_flag(i));
                writer.bytes(flags.data(), flags.size());
            }
            else
            {
                writer.value(static_cast<std::uint64_t>(0));
            }
        }

        void read_block_flags(Reader &reader,
                              SimulationAssembly::BlockState &blk, bool apply)
        {
            const std::uint64_t n_flags = reader.value<std::uint64_t>();
            if (blk.flag_field)
            {
                if (n_flags != blk.flag_field->num_nodes())
                    throw std::runtime_error("checkpoint: flag count mismatch");
                if (apply)
                {
                    std::vector<std::uint8_t> flags(
                        static_cast<std::size_t>(n_flags));
                    reader.bytes(flags.data(), flags.size());
                    for (core::Index i = 0; i < blk.flag_field->num_nodes(); ++i)
                        blk.flag_field->set_flag(
                            i, static_cast<NodeFlag>(
                                   flags[static_cast<std::size_t>(i)]));
                }
                else
                {
                    reader.skip(static_cast<std::size_t>(n_flags));
                }
            }
            else
            {
                reader.skip(static_cast<std::size_t>(n_flags));
            }
        }

        void read_block_body(Reader &reader,
                             SimulationAssembly::BlockState &blk, bool apply,
                             std::optional<int> &moment_layer)
        {
            const std::uint64_t nx = reader.value<std::uint64_t>();
            const std::uint64_t ny = reader.value<std::uint64_t>();
            const std::uint64_t nz = reader.value<std::uint64_t>();
            const std::uint32_t n_dist = reader.value<std::uint32_t>();

            if (nx != blk.nx || ny != blk.ny || nz != blk.nz)
                throw std::runtime_error(
                    "checkpoint: grid extent mismatch for block " +
                    std::to_string(blk.block_id()));
            if (n_dist != blk.distributions.size())
                throw std::runtime_error(
                    "checkpoint: distribution count mismatch for block " +
                    std::to_string(blk.block_id()) + " (file=" +
                    std::to_string(n_dist) + ", case=" +
                    std::to_string(blk.distributions.size()) + ")");

            for (auto &d : blk.distributions)
            {
                const auto layer =
                    read_distribution(reader, d, blk.num_nodes(), apply);
                if (layer)
                {
                    // 同一块内的多个 moment 分布共用一套层号；与其它块也要
                    // 一致，恢复后才能按同一个 parity 读写权威层。
                    if (moment_layer && *moment_layer != *layer)
                        throw std::runtime_error(
                            "checkpoint: moment layers disagree across blocks");
                    moment_layer = *layer;
                }
            }
            read_block_flags(reader, blk, apply);
        }

        /// 解析一份完整的快照字节流。apply=false 只做元数据、块号、层号与
        /// 校验和的校验，不写入任何模拟缓冲；apply=true 才把数据落到装配里。
        /// 两遍读取使用同一个解析器，校验通过的内容与真正应用的内容一致。
        CheckpointSummary parse_snapshot_body(SimulationAssembly &sim,
                                              std::istream &in, bool apply)
        {
            Reader reader(in);

            const std::uint64_t magic = reader.raw_value<std::uint64_t>();
            if (magic != kMagic)
                throw std::runtime_error("checkpoint: bad magic");

            const std::uint32_t version = reader.raw_value<std::uint32_t>();
            if (version < kSingleBlockVersion || version > kVersion)
                throw std::runtime_error("checkpoint: unsupported version " +
                                         std::to_string(version));

            // 文件头本身也在校验和覆盖范围内：先按版本选算法，再把刚读出的
            // 8 + 4 字节补进去，后面每个字段继续走同一状态。
            reader.start_checksum(version >= kCrcVersion ? Checksum::Algorithm::Crc64
                                                         : Checksum::Algorithm::Fnv1a);
            reader.feed_checksum(&magic, sizeof(magic));
            reader.feed_checksum(&version, sizeof(version));

            const std::uint32_t real_size = reader.value<std::uint32_t>();
            if (real_size != sizeof(core::real_t))
                throw std::runtime_error(
                    "checkpoint: precision mismatch (file=" +
                    std::to_string(real_size) + " bytes, build=" +
                    std::to_string(sizeof(core::real_t)) + " bytes)");

            CheckpointSummary summary;
            std::optional<int> moment_layer;

            // 版本 2/3/4：每块一条记录，按块号匹配本地块恢复，本地块的排列
            // 顺序不影响匹配结果。版本 4 起文件头携带全局几何、块记录携带
            // 偏移/halo/层号/周期标记，旧版本保持兼容读取。
            if (version >= kBlockVersion && version <= kVersion)
            {
                summary.step = static_cast<core::Index>(
                    reader.value<std::uint64_t>());
                summary.parity =
                    static_cast<int>(reader.value<std::int32_t>());
                const std::uint32_t n_blocks = reader.value<std::uint32_t>();
                const std::uint32_t rank = reader.value<std::uint32_t>();
                const std::uint32_t size = reader.value<std::uint32_t>();

                auto &mpi = communication::MpiGuard::instance();
                if (apply && mpi.enabled() &&
                    size != static_cast<std::uint32_t>(mpi.size()))
                    OPENCAL_WARN("Checkpoint: MPI size mismatch (file=", size,
                                 ", run=", mpi.size(),
                                 ") — the restored blocks may not match this decomposition");
                (void)rank;

                bool global_geometry_valid = true;
                if (version >= kGeometryVersion)
                {
                    const std::uint64_t global_nx = reader.value<std::uint64_t>();
                    const std::uint64_t global_ny = reader.value<std::uint64_t>();
                    const std::uint64_t global_nz = reader.value<std::uint64_t>();
                    const std::uint32_t periodic_mask = reader.value<std::uint32_t>();
                    core::real_t domain_min[3] = {};
                    core::real_t spacing[3] = {};
                    for (int axis = 0; axis < 3; ++axis)
                        domain_min[axis] = reader.value<core::real_t>();
                    for (int axis = 0; axis < 3; ++axis)
                        spacing[axis] = reader.value<core::real_t>();

                    const domain::GridGeometry global_geometry(sim.global_domain);
                    const std::uint32_t expected_mask = (sim.global_domain.per_x ? 1u : 0u) |
                                                        (sim.global_domain.per_y ? 2u : 0u) |
                                                        (sim.global_domain.per_z ? 4u : 0u);
                    if (global_nx != static_cast<std::uint64_t>(global_geometry.dims().x) ||
                        global_ny != static_cast<std::uint64_t>(global_geometry.dims().y) ||
                        global_nz != static_cast<std::uint64_t>(global_geometry.dims().z) ||
                        periodic_mask != expected_mask)
                    {
                        global_geometry_valid = false;
                    }
                    for (int axis = 0; axis < 3; ++axis)
                    {
                        if (domain_min[axis] != sim.global_domain.domain_min[axis] ||
                            spacing[axis] != sim.global_domain.dx[axis])
                            global_geometry_valid = false;
                    }
                    if (!global_geometry_valid)
                        throw std::runtime_error(
                            "checkpoint: global geometry mismatch (extent, periodicity or "
                            "domain spacing differs from the compiled case)");
                }

                if (n_blocks != sim.blocks.size())
                    throw std::runtime_error(
                        "checkpoint: block count mismatch (file=" +
                        std::to_string(n_blocks) + ", case=" +
                        std::to_string(sim.blocks.size()) + ")");

                std::unordered_map<core::Index,
                                   SimulationAssembly::BlockState *>
                    by_id;
                for (auto &blk : sim.blocks)
                {
                    if (!by_id.emplace(blk.block_id(), &blk).second)
                        throw std::runtime_error(
                            "checkpoint: duplicate local block id " +
                            std::to_string(blk.block_id()));
                }

                for (std::uint32_t b = 0; b < n_blocks; ++b)
                {
                    const auto file_id = static_cast<core::Index>(
                        reader.value<std::uint32_t>());
                    auto it = by_id.find(file_id);
                    if (it == by_id.end())
                        throw std::runtime_error(
                            "checkpoint: block " + std::to_string(file_id) +
                            " in the file is not owned by this rank");
                    if (version >= kGeometryVersion)
                    {
                        const std::uint64_t off_x = reader.value<std::uint64_t>();
                        const std::uint64_t off_y = reader.value<std::uint64_t>();
                        const std::uint64_t off_z = reader.value<std::uint64_t>();
                        const std::uint32_t halo_x = reader.value<std::uint32_t>();
                        const std::uint32_t halo_y = reader.value<std::uint32_t>();
                        const std::uint32_t halo_z = reader.value<std::uint32_t>();
                        const std::uint32_t level = reader.value<std::uint32_t>();
                        const std::uint32_t block_periodic_mask = reader.value<std::uint32_t>();
                        const domain::BlockDomain expected_domain = it->second->domain();
                        const std::uint32_t expected_block_mask =
                            (expected_domain.per_x() ? 1u : 0u) |
                            (expected_domain.per_y() ? 2u : 0u) |
                            (expected_domain.per_z() ? 4u : 0u);
                        if (off_x != static_cast<std::uint64_t>(expected_domain.off_x()) ||
                            off_y != static_cast<std::uint64_t>(expected_domain.off_y()) ||
                            off_z != static_cast<std::uint64_t>(expected_domain.off_z()) ||
                            halo_x != static_cast<std::uint32_t>(expected_domain.halo_x()) ||
                            halo_y != static_cast<std::uint32_t>(expected_domain.halo_y()) ||
                            halo_z != static_cast<std::uint32_t>(expected_domain.halo_z()) ||
                            level != static_cast<std::uint32_t>(expected_domain.level()) ||
                            block_periodic_mask != expected_block_mask)
                        {
                            throw std::runtime_error(
                                "checkpoint: block geometry mismatch for block " +
                                std::to_string(file_id) +
                                " (offset, halo, level or periodicity differs)");
                        }
                    }
                    read_block_body(reader, *it->second, apply, moment_layer);
                    by_id.erase(it);
                }
            }
            else
            {
                summary.step = static_cast<core::Index>(
                    reader.value<std::uint64_t>());
                summary.parity =
                    static_cast<int>(reader.value<std::int32_t>());
                // 版本 1 的快照没有块号，只对应“本 rank 恰好一块”的算例。
                if (sim.blocks.size() != 1)
                    throw std::runtime_error(
                        "checkpoint: a version-1 snapshot holds one block, but "
                        "this case owns " +
                        std::to_string(sim.blocks.size()));
                auto &blk = sim.blocks.front();

                const std::uint32_t n_dist = reader.value<std::uint32_t>();
                const std::uint64_t nx = reader.value<std::uint64_t>();
                const std::uint64_t ny = reader.value<std::uint64_t>();
                const std::uint64_t nz = reader.value<std::uint64_t>();
                const std::uint32_t rank = reader.value<std::uint32_t>();
                const std::uint32_t size = reader.value<std::uint32_t>();

                if (n_dist != blk.distributions.size())
                    throw std::runtime_error(
                        "checkpoint: distribution count mismatch (file=" +
                        std::to_string(n_dist) + ", case=" +
                        std::to_string(blk.distributions.size()) + ")");
                if (nx != blk.nx || ny != blk.ny || nz != blk.nz)
                    throw std::runtime_error("checkpoint: grid extent mismatch");

                auto &mpi = communication::MpiGuard::instance();
                if (apply && mpi.enabled() &&
                    size != static_cast<std::uint32_t>(mpi.size()))
                    OPENCAL_WARN("Checkpoint: MPI size mismatch (file=", size,
                                 ", run=", mpi.size(),
                                 ") — the restored blocks may not match this decomposition");
                (void)rank;

                for (auto &d : blk.distributions)
                {
                    const auto layer = read_distribution(
                        reader, d, blk.num_nodes(), apply);
                    if (layer)
                    {
                        if (moment_layer && *moment_layer != *layer)
                            throw std::runtime_error(
                                "checkpoint: moment layers disagree across "
                                "blocks");
                        moment_layer = *layer;
                    }
                }
                read_block_flags(reader, blk, apply);
            }

            const std::uint64_t stored = reader.trailer();
            if (stored != reader.checksum())
                throw std::runtime_error("checkpoint: checksum mismatch");

            // 文件头记录的 parity 必须等于数据实际所在的层号：恢复后时钟按
            // parity 发布，若两者不同就会从错误的一层继续推进。
            if (moment_layer && *moment_layer != summary.parity)
                throw std::runtime_error(
                    "checkpoint: moment state layer disagrees with snapshot "
                    "parity");
            return summary;
        }

    } // namespace

    // ── 后台落盘：主线程 staging，任务只持有拷贝 ──────────────────────────

    namespace
    {
        /// 编码读取的是宿主缓冲，而设备权威的方案把已提交的当前层留在设备上：
        /// 观察器命中时的抓取回调只覆盖运行循环，显式保存 API 直接编码，所以
        /// 在写入/序列化前统一同步一次。重复同步由各方案去重。
        void sync_scheme_host(SimulationAssembly &sim)
        {
            if (sim.scheme)
                sim.scheme->sync_host_state();
        }

        /// 文件头里的版本决定尾部校验和算法，发布函数因此也能处理仍在
        /// 外部的版本 1/2 快照字节。调用方保证 body 以 kMagic + version
        /// 开头（BufferWriter 的写入顺序如此）；头部不足时版本按 0 处理，
        /// 退回 FNV-1a。
        Checksum::Algorithm checksum_algorithm_of(const std::vector<char> &body)
        {
            std::uint32_t version = 0;
            constexpr std::size_t offset = sizeof(std::uint64_t);
            if (body.size() >= offset + sizeof(version))
                std::memcpy(&version, body.data() + offset, sizeof(version));
            return version >= kCrcVersion ? Checksum::Algorithm::Crc64 : Checksum::Algorithm::Fnv1a;
        }

        std::uint64_t checksum_of(const std::vector<char> &body)
        {
            Checksum hash(checksum_algorithm_of(body));
            if (!body.empty())
                hash.update(body.data(), body.size());
            return hash.value();
        }

        /// 临时文件 + 原子重命名。后台线程调用：不创建目录、不写日志、不读
        /// MPI 状态。返回 false 表示该次快照作废（临时文件已删除，目录里不会
        /// 留下可被 restore 选中的残件）。
        ///
        /// 替换语义与整文件文本产物一致：先 flush 并检查流状态，再替换到最终
        /// 名。不先删除目标再改名——那会让已有快照短暂消失，rename 失败的窗口
        /// 里 restore 会看不到它。
        bool write_payload_atomically(const std::string &path,
                                      const std::vector<char> &body,
                                      std::uint64_t checksum)
        {
            const std::string tmp = path + ".tmp";
            {
                std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
                if (!out.is_open())
                    return false;
                out.write(body.data(),
                          static_cast<std::streamsize>(body.size()));
                out.write(reinterpret_cast<const char *>(&checksum),
                          sizeof(checksum));
                out.flush();
                if (!out.good())
                {
                    out.close();
                    std::error_code ec;
                    std::filesystem::remove(tmp, ec);
                    return false;
                }
                out.close();
                if (out.fail())
                {
                    std::error_code ec;
                    std::filesystem::remove(tmp, ec);
                    return false;
                }
            }

            if (!io::replace_file(path, tmp))
            {
                std::error_code ec;
                std::filesystem::remove(tmp, ec);
                return false;
            }
            return true;
        }

        /// 头部 + 块记录。写入器有两套（流式、内存），这里只描述字节布局，
        /// 保证两条路径产出的内容完全相同。
        template <class WriterT>
        void write_snapshot_body(WriterT &writer, const SimulationAssembly &sim,
                                 const CheckpointSummary &summary)
        {
            auto &mpi = communication::MpiGuard::instance();

            writer.value(kMagic);
            writer.value(kVersion);
            writer.value(static_cast<std::uint32_t>(sizeof(core::real_t)));
            writer.value(static_cast<std::uint64_t>(summary.step));
            writer.value(static_cast<std::int32_t>(summary.parity));
            const domain::GridGeometry global_geometry(sim.global_domain);
            writer.value(static_cast<std::uint32_t>(sim.blocks.size()));
            writer.value(static_cast<std::uint32_t>(mpi.rank()));
            writer.value(static_cast<std::uint32_t>(mpi.size()));
            writer.value(static_cast<std::uint64_t>(global_geometry.dims().x));
            writer.value(static_cast<std::uint64_t>(global_geometry.dims().y));
            writer.value(static_cast<std::uint64_t>(global_geometry.dims().z));
            writer.value(static_cast<std::uint32_t>((sim.global_domain.per_x ? 1u : 0u) |
                                                    (sim.global_domain.per_y ? 2u : 0u) |
                                                    (sim.global_domain.per_z ? 4u : 0u)));
            for (int axis = 0; axis < 3; ++axis)
                writer.value(sim.global_domain.domain_min[axis]);
            for (int axis = 0; axis < 3; ++axis)
                writer.value(sim.global_domain.dx[axis]);

            // 每块一条独立记录：尺寸、分布与标志场都只在本块内有意义，写成
            // 一条 rank 级记录会让第二块覆盖第一块。
            for (const auto &blk : sim.blocks)
                write_block(writer, blk);
        }
    } // namespace

    std::string checkpoint_directory(const CheckpointSpec &spec,
                                     const std::string &output_dir)
    {
        std::filesystem::path dir(spec.directory);
        if (dir.is_relative())
            dir = std::filesystem::path(output_dir) / dir;
        return dir.string();
    }

    // ========================================================================
    //  AssemblyCheckpointCodec
    // ========================================================================

    AssemblyCheckpointCodec::AssemblyCheckpointCodec(SimulationAssembly &sim,
                                                     core::Index step,
                                                     int parity)
        : sim_(sim)
    {
        summary_.step = step;
        summary_.parity = parity;
    }

    RepresentationKind AssemblyCheckpointCodec::representation() const
    {
        for (const auto &blk : sim_.blocks)
            for (const auto &d : blk.distributions)
                if (d.representation == RepresentationKind::Moment)
                    return RepresentationKind::Moment;
        return RepresentationKind::Pdf;
    }

    void AssemblyCheckpointCodec::write(std::ostream &out) const
    {
        sync_scheme_host(sim_);
        Writer writer(out);
        write_snapshot_body(writer, sim_, summary_);
        writer.trailer(writer.checksum());
    }

    void AssemblyCheckpointCodec::encode(std::vector<char> &body) const
    {
        sync_scheme_host(sim_);
        BufferWriter writer(body);
        write_snapshot_body(writer, sim_, summary_);
    }

    void AssemblyCheckpointCodec::read(std::istream &in)
    {
        const std::streampos start = in.tellg();
        if (start < std::streampos(0))
            throw std::runtime_error(
                "checkpoint: input stream is not seekable");
        // 第一遍只校验元数据、块号、层号与整份校验和，不写任何状态；只有
        // 整份文件都与当前装配匹配才回卷并真正写入，拒绝不匹配快照时调用方
        // 看到的装配保持原样。
        (void)parse_snapshot_body(sim_, in, false);
        in.clear();
        in.seekg(start);
        if (!in)
            throw std::runtime_error(
                "checkpoint: cannot rewind checkpoint stream");
        summary_ = parse_snapshot_body(sim_, in, true);
    }

    // ========================================================================
    //  Driver-facing helpers
    // ========================================================================

    bool publish_staged_snapshot(const std::string &path,
                                 const std::vector<char> &body)
    {
        return write_payload_atomically(path, body, checksum_of(body));
    }

    bool save_checkpoint(SimulationAssembly &sim, core::Index step, int parity,
                         const CheckpointSpec &spec,
                         const std::string &output_dir)
    {
        if (!sim.driver)
            return false;
        io::CheckpointManager manager(checkpoint_directory(spec, output_dir),
                                      spec.keep);
        AssemblyCheckpointCodec codec(sim, step, parity);
        return manager.save(step, codec);
    }

    void cleanup_checkpoints(const CheckpointSpec &spec,
                             const std::string &output_dir)
    {
        if (spec.keep <= 0)
            return;
        io::CheckpointManager manager(checkpoint_directory(spec, output_dir),
                                      spec.keep);
        manager.cleanup();
    }

    bool restore_checkpoint(SimulationAssembly &sim, const CheckpointSpec &spec,
                            const std::string &output_dir,
                            CheckpointSummary &summary)
    {
        io::CheckpointManager manager(checkpoint_directory(spec, output_dir),
                                      spec.keep);
        const auto steps = manager.list();
        const bool local_had_files = !steps.empty();
        std::ifstream in;
        std::string path;
        CheckpointSummary local_summary;
        bool ok = false;
        if (!local_had_files)
        {
            OPENCAL_INFO("No checkpoint in ", manager.dir(),
                         " — starting from step 0");
        }
        else
        {
            path = manager.path_for(steps.back());
            in.open(path, std::ios::binary);
            if (!in.is_open())
            {
                OPENCAL_ERROR("CheckpointManager: cannot read ", path);
            }
            else
            {
                try
                {
                    // 先完整校验但不写状态，等所有 rank 对「能否恢复、恢复到
                    // 哪一步」达成一致后才真正应用；任何一步不一致都不会让
                    // 某些 rank 带着快照状态、另一些带着初始状态继续推进。
                    local_summary = parse_snapshot_body(sim, in, false);
                    ok = true;
                }
                catch (const std::exception &ex)
                {
                    OPENCAL_ERROR("CheckpointManager: ", path, ": ", ex.what());
                }
            }
        }

        const bool any = communication::global_lor(local_had_files);
        if (!any)
            return false;
        const bool all_ok = communication::global_land(ok);
        if (!all_ok)
        {
            OPENCAL_ERROR("Checkpoint restore failed on at least one rank; "
                          "all ranks start from step 0");
            return false;
        }

        // 各 rank 选中的文件可能不同（例如某个 rank 缺较大步号的文件）：
        // 步号或层号不一致同样拒绝，避免不同 rank 从不同时刻继续推进。
        std::array<core::real_t, 4> extremes{
            static_cast<core::real_t>(local_summary.step),
            -static_cast<core::real_t>(local_summary.step),
            static_cast<core::real_t>(local_summary.parity),
            -static_cast<core::real_t>(local_summary.parity)};
        communication::global_max_array(core::span<core::real_t>(
            extremes.data(), extremes.size()));
        const bool same_step =
            extremes[0] == static_cast<core::real_t>(local_summary.step) &&
            extremes[0] == -extremes[1];
        const bool same_parity =
            extremes[2] == static_cast<core::real_t>(local_summary.parity) &&
            extremes[2] == -extremes[3];
        if (!same_step || !same_parity)
        {
            OPENCAL_ERROR("Checkpoint restore picked different steps or layers "
                          "across ranks; all ranks start from step 0");
            return false;
        }

        in.clear();
        in.seekg(0);
        if (!in)
            throw std::runtime_error(
                "checkpoint: cannot rewind validated checkpoint '" + path + "'");
        // 校验遍历已确认整份字节与当前装配匹配；这里写入失败属于磁盘错误，
        // 直接抛出终止运行，不退回第 0 步掩盖半份恢复状态。
        const CheckpointSummary applied = parse_snapshot_body(sim, in, true);
        summary = applied;
        OPENCAL_INFO("Checkpoint restored: ", path);
        return true;
    }

    void publish_restored_state(SimulationAssembly &sim, core::Index step,
                                int parity)
    {
        if (sim.scheme)
        {
            sim.scheme->set_clock(step, parity);
            sim.scheme->state_restored();
        }
        // 恢复可能落在与已缓存快照相同的 (step, parity) 上：内容已被替换而键
        // 没变，必须在发布时钟前撤销观测服务的同步标记与宏观快照。
        if (sim.observation_services)
            sim.observation_services->state_restored();
        if (sim.driver)
            sim.driver->set_clock(step, parity);

#ifdef OPENCAL_ENABLE_CUDA
        if (sim.device_assemblies.empty())
            return;
        auto &device = sim.device_assemblies.front();
        // 设备分布按块顺序平铺：块的分布依次接在前一块之后，恢复时按同一
        // 顺序对齐，不能只看第一块。没有引擎或非 PDF 的分布不会在设备上
        // 建立镜像，跳过它们时不能推进设备下标，否则后续分布会整体错位。
        std::size_t dev_index = 0;
        for (auto &host_block : sim.blocks)
        {
            for (const auto &host : host_block.distributions)
            {
                if (!host.engine)
                    continue;
                if (host.representation != RepresentationKind::Pdf || !host.state)
                    continue;
                // 只为设备编译时实际建立镜像的碰撞类型推进下标，与镜像创建
                // 共用同一判据，其余分布跳过而不是整体错位。
                if (!backend::collision_has_device_mirror(host.collision_type))
                    continue;
                if (dev_index >= device.distributions.size())
                {
                    OPENCAL_ERROR("publish_restored_state: device has no mirror "
                                  "for host distribution '",
                                  host.name, "'");
                    return;
                }
                auto &dev = device.distributions[dev_index++];
                dev.pdf_storage.copy_from_host(*host.pdf_storage());
                if (host.macro_storage)
                    dev.macro_storage.copy_from_host(*host.macro_storage);
                if (host.force_storage && dev.force_storage)
                    dev.force_storage->copy_from_host(*host.force_storage);
                for (const auto &entry : host.scalar_views)
                {
                    auto it = dev.scalar_storages.find(entry.first);
                    if (it == dev.scalar_storages.end())
                        continue;
                    it->second.copy_from_host(
                        entry.second.data(),
                        static_cast<core::Index>(entry.second.num_nodes()));
                }
            }
        }
        if (dev_index != device.distributions.size())
            OPENCAL_WARN("publish_restored_state: device holds ",
                         device.distributions.size(),
                         " distributions but only ", dev_index,
                         " match host distributions");
#endif
    }

    // ========================================================================
    //  CheckpointObserver
    // ========================================================================

    CheckpointObserver::CheckpointObserver(SimulationAssembly &sim,
                                           CheckpointSpec spec,
                                           std::string output_dir)
        : sim_(sim),
          spec_(spec),
          output_dir_(std::move(output_dir)),
          sink_(sim.export_sink())
    {
        // 目录在主线程建好：后台任务只写已存在的目录，不做事先的目录创建。
        std::error_code ec;
        std::filesystem::create_directories(
            checkpoint_directory(spec_, output_dir_), ec);
        if (ec)
            OPENCAL_ERROR("CheckpointObserver: cannot create ",
                          checkpoint_directory(spec_, output_dir_), ": ",
                          ec.message());
    }

    bool CheckpointObserver::should_execute(core::Index step) const
    {
        return spec_.interval > 0 && step > 0 && step % spec_.interval == 0;
    }

    void CheckpointObserver::process(core::Index step, int parity) const
    {
        io::CheckpointManager manager(
            checkpoint_directory(spec_, output_dir_), spec_.keep);

        // 保留策略只由主线程执行：后台任务只写自己那一步的文件（临时文件 +
        // rename），既不列举目录也不删除。目录里尚未出现的在途快照不参与
        // 本次裁剪，因此不会删掉仍在写的步号。
        manager.cleanup();

        // 主线程只做 staging：整份快照先序列化到内存，后台任务拿到的是这份
        // 拷贝。路径与 rank 后缀都在这里定死，后台线程只写字节。
        std::vector<char> body;
        AssemblyCheckpointCodec codec(sim_, step, parity);
        codec.encode(body);

        const std::string path = manager.path_for(step);

        auto payload = std::make_shared<std::vector<char>>(std::move(body));
        const std::size_t payload_bytes = payload->size();

        // 快照是可选的：失败只让这一份作废。类别表把它定为 NonFatal，未绑定
        // 执行器时记 ERROR、绑定执行器后由 drain 带步号上报，运行都继续。
        sink_.publish(io::staged_artifact_with(
            io::ArtifactClass::Checkpoint, step, {path}, payload_bytes,
            std::move(payload),
            [path](const std::vector<char>& bytes) {
                return publish_staged_snapshot(path, bytes);
            }));
    }

} // namespace opencal::pipeline
