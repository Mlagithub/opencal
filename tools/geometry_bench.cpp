// Geometry micro-benchmarks for topology queries, projector partitioning,
// geometry mapping and sampling index arithmetic.
//
// Build: cmake --build --preset cpu-release --target opencal_geometry_bench
// Run:   build/cpu-release/bin/opencal_geometry_bench.exe [options]
//        (see --help; --json-out writes a machine-readable report)

#include <OpenCAL/boundaries/moment/boundary_kind_traits.hpp>
#include <OpenCAL/communication/mpi_environment.hpp>
#include <OpenCAL/core/lattice_index.hpp>
#include <OpenCAL/domain/block.hpp>
#include <OpenCAL/domain/block_geometry.hpp>
#include <OpenCAL/domain/decomposition_topology.hpp>
#include <OpenCAL/domain/grid_geometry.hpp>

#include <OpenCAL/pipeline/moment/moment_block_projector.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace core = opencal::core;
namespace domain = opencal::domain;
namespace moment_proj = opencal::pipeline::moment;
using core::Index;
using core::LatticeIndex;

namespace
{
    constexpr Index kInnerWidth = 2;
    constexpr double kMedianAverageWeight = 0.5;
    constexpr double kSpeedupEpsilon = 1e-12;
    constexpr int kJsonPrecision = 9;
    constexpr int kChecksumWidth = 16;
    constexpr int kMaxCliValue = 1000000;
    constexpr int kDefaultSamples = 5;
    constexpr int kDefaultWarmup = 1;
    constexpr int kDefaultColumns = 32;
    constexpr int kDefaultRows = 32;
    constexpr int kDefaultDepth = 1;
    constexpr int kDefaultHalo = 1;
    constexpr int kOwnerRepeats = 30;
    constexpr int kPartitionRepeats = 10;
    constexpr int kProjectRepeats = 5;
    constexpr int kGeometryRepeats = 10;
    constexpr int kSamplingRepeats = 20;
    constexpr int kTopologyRepeats = 1;
    constexpr std::uint64_t kChecksumSeed = 1469598103934665603ULL;
    constexpr std::uint64_t kChecksumPrime = 1099511628211ULL;
    constexpr Index kUnusedOwner = std::numeric_limits<Index>::max();

    struct BenchOptions
    {
        int samples = kDefaultSamples;
        int warmup = kDefaultWarmup;
        int columns = kDefaultColumns;
        int rows = kDefaultRows;
        int depth = kDefaultDepth;
        int halo = kDefaultHalo;
        std::string json_output;
    };

    struct Measurement
    {
        double cold_ms = 0.0;
        double warm_ms = 0.0;
    };

    struct BenchRow
    {
        std::string name;
        Measurement timing;
        std::uint64_t checksum = 0;
        std::string detail;
    };

    domain::BlockDomain make_block(Index id, Index nx, Index ny, Index nz, int halo_x, int halo_y,
                                   int halo_z, Index offset_x, Index offset_y, Index offset_z)
    {
        return domain::BlockDomain(id, nx, ny, nz, halo_x, halo_y, halo_z, offset_x, offset_y,
                                   offset_z, 0, false, false, false);
    }

    bool baseline_contains_inner(const domain::BlockDomain &block, const LatticeIndex &cell)
    {
        const int width = static_cast<int>(block.inner_x_end() - block.inner_x_begin());
        const int height = static_cast<int>(block.inner_y_end() - block.inner_y_begin());
        const int depth = static_cast<int>(block.inner_z_end() - block.inner_z_begin());
        const int start_x = static_cast<int>(block.off_x());
        const int start_y = static_cast<int>(block.off_y());
        const int start_z = static_cast<int>(block.off_z());
        return cell.x >= start_x && cell.x < start_x + width && cell.y >= start_y &&
               cell.y < start_y + height && cell.z >= start_z && cell.z < start_z + depth;
    }

    Index baseline_local_index(const domain::BlockDomain &block, const LatticeIndex &cell)
    {
        const Index local_x = static_cast<Index>(cell.x) - block.off_x() + block.halo_x();
        const Index local_y = static_cast<Index>(cell.y) - block.off_y() + block.halo_y();
        const Index local_z = static_cast<Index>(cell.z) - block.off_z() + block.halo_z();
        return local_x + block.nx() * (local_y + block.ny() * local_z);
    }

    Index linear_owner(const std::vector<domain::BlockDomain> &blocks, const LatticeIndex &cell)
    {
        for (const domain::BlockDomain &block : blocks)
        {
            if (baseline_contains_inner(block, cell))
                return block.block_id();
        }
        return kUnusedOwner;
    }

    double median(std::vector<double> values)
    {
        std::sort(values.begin(), values.end());
        const std::size_t count = values.size();
        if (count % 2 == 1)
            return values[count / 2];
        return kMedianAverageWeight * (values[count / 2 - 1] + values[count / 2]);
    }

    template <class Function>
    Measurement measure(Function &&function, int repeats, int samples, int warmup)
    {
        const auto cold_start = std::chrono::steady_clock::now();
        function();
        const auto cold_end = std::chrono::steady_clock::now();
        const double cold_ms =
            std::chrono::duration<double, std::milli>(cold_end - cold_start).count();
        for (int i = 0; i < warmup; ++i)
            function();
        std::vector<double> elapsed;
        elapsed.reserve(static_cast<std::size_t>(samples));
        for (int sample = 0; sample < samples; ++sample)
        {
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < repeats; ++i)
                function();
            const auto end = std::chrono::steady_clock::now();
            const double total_ms = std::chrono::duration<double, std::milli>(end - start).count();
            elapsed.push_back(total_ms / static_cast<double>(repeats));
        }
        return Measurement{cold_ms, median(std::move(elapsed))};
    }

    std::uint64_t mix_checksum(std::uint64_t checksum, std::uint64_t value)
    {
        checksum ^= value;
        return checksum * kChecksumPrime;
    }

    bool parse_positive(const char *text, int &value)
    {
        char *end = nullptr;
        const long parsed = std::strtol(text, &end, 10);
        if (end == text || *end != '\0' || parsed <= 0 || parsed > kMaxCliValue)
            return false;
        value = static_cast<int>(parsed);
        return true;
    }

    bool parse_options(int argc, char **argv, BenchOptions &options)
    {
        for (int i = 1; i < argc; ++i)
        {
            const std::string argument = argv[i];
            if (argument == "--help")
            {
                std::cout << "usage: geometry_bench [--samples N] [--warmup N] "
                             "[--cols N] [--rows N] [--depth N] [--halo N] [--json-out PATH]\n";
                return false;
            }
            if (argument == "--json-out" && i + 1 < argc)
            {
                options.json_output = argv[++i];
                continue;
            }
            int value = 0;
            const bool has_value = i + 1 < argc && parse_positive(argv[i + 1], value);
            if (!has_value)
            {
                std::cerr << "invalid or missing value for " << argument << "\n";
                return false;
            }
            ++i;
            if (argument == "--samples")
                options.samples = value;
            else if (argument == "--warmup")
                options.warmup = value;
            else if (argument == "--cols")
                options.columns = value;
            else if (argument == "--rows")
                options.rows = value;
            else if (argument == "--depth")
                options.depth = value;
            else if (argument == "--halo")
                options.halo = value;
            else
            {
                std::cerr << "unknown option: " << argument << "\n";
                return false;
            }
        }
        return true;
    }

    std::vector<domain::BlockDomain> build_blocks(const BenchOptions &options)
    {
        const Index halo = static_cast<Index>(options.halo);
        const Index nx = kInnerWidth + static_cast<Index>(2 * options.halo);
        const Index ny = nx;
        const Index nz = options.depth > 1 ? nx : 1;
        const int halo_z = options.depth > 1 ? options.halo : 0;
        std::vector<domain::BlockDomain> blocks;
        blocks.reserve(static_cast<std::size_t>(options.columns * options.rows * options.depth));
        for (int layer = 0; layer < options.depth; ++layer)
            for (int row = 0; row < options.rows; ++row)
                for (int column = 0; column < options.columns; ++column)
                {
                    const Index id =
                        static_cast<Index>((layer * options.rows + row) * options.columns + column);
                    blocks.push_back(make_block(id, nx, ny, nz, options.halo, options.halo, halo_z,
                                                static_cast<Index>(column) * kInnerWidth,
                                                static_cast<Index>(row) * kInnerWidth,
                                                static_cast<Index>(layer) * kInnerWidth));
                }
        return blocks;
    }

    domain::GridGeometry make_global_grid(const BenchOptions &options)
    {
        const Index nz = options.depth > 1 ? static_cast<Index>(options.depth) * kInnerWidth : 1;
        return domain::GridGeometry(static_cast<Index>(options.columns) * kInnerWidth,
                                    static_cast<Index>(options.rows) * kInnerWidth, nz);
    }

    BenchRow run_topology_bench(const std::vector<domain::BlockDomain> &blocks,
                                const domain::GridGeometry &grid, const BenchOptions &options)
    {
        std::uint64_t checksum = kChecksumSeed;
        const Measurement timing = measure(
            [&]()
            {
                const auto topology =
                    domain::DecompositionTopology::build(blocks, blocks, {}, grid);
                checksum = mix_checksum(checksum,
                                        static_cast<std::uint64_t>(topology.global_block_count()));
            },
            kTopologyRepeats, options.samples, options.warmup);
        return BenchRow{"topology_build", timing, checksum, ""};
    }

    BenchRow run_owner_bench(const std::vector<domain::BlockDomain> &blocks,
                             const domain::GridGeometry &grid,
                             const domain::DecompositionTopology &topology,
                             const BenchOptions &options)
    {
        std::vector<LatticeIndex> cells;
        cells.reserve(static_cast<std::size_t>(grid.num_nodes()));
        for (Index flat = 0; flat < grid.num_nodes(); ++flat)
            cells.push_back(grid.coords(flat));

        std::uint64_t baseline_checksum = kChecksumSeed;
        const Measurement baseline = measure(
            [&]()
            {
                Index total = 0;
                for (const LatticeIndex &cell : cells)
                    total += linear_owner(blocks, cell);
                baseline_checksum =
                    mix_checksum(baseline_checksum, static_cast<std::uint64_t>(total));
            },
            kOwnerRepeats, options.samples, options.warmup);
        std::uint64_t current_checksum = kChecksumSeed;
        const Measurement current = measure(
            [&]()
            {
                Index total = 0;
                for (const LatticeIndex &cell : cells)
                {
                    const auto owner = topology.owner_of(cell);
                    total += owner.has_value() ? owner->value() : kUnusedOwner;
                }
                current_checksum =
                    mix_checksum(current_checksum, static_cast<std::uint64_t>(total));
            },
            kOwnerRepeats, options.samples, options.warmup);
        std::ostringstream detail;
        detail << "baseline_ms=" << baseline.warm_ms
               << " speedup=" << baseline.warm_ms / std::max(current.warm_ms, kSpeedupEpsilon);
        return BenchRow{"owner_lookup", current, current_checksum, detail.str()};
    }

    BenchRow run_partition_bench(const domain::BlockDomain *blocks_data, std::size_t block_count,
                                 const domain::GridGeometry &grid,
                                 const moment_proj::MomentBlockProjector &projector,
                                 const BenchOptions &options)
    {
        std::vector<core::SurfaceData> links;
        links.reserve(static_cast<std::size_t>(grid.num_nodes()));
        for (Index flat = 0; flat < grid.num_nodes(); ++flat)
        {
            const LatticeIndex cell = grid.coords(flat);
            const Index wall_x = cell.x + 1 < static_cast<int>(grid.box().hi.x) ? flat + 1 : flat;
            core::SurfaceData link;
            link.fluid_idx = flat;
            link.wall_idx = wall_x;
            link.zone_id = cell.x;
            links.push_back(link);
        }
        std::uint64_t baseline_checksum = kChecksumSeed;
        const Measurement baseline = measure(
            [&]()
            {
                Index total = 0;
                for (const core::SurfaceData &link : links)
                {
                    const LatticeIndex cell = grid.coords(link.fluid_idx);
                    const Index owner = linear_owner(
                        std::vector<domain::BlockDomain>(blocks_data, blocks_data + block_count),
                        cell);
                    if (owner == kUnusedOwner)
                        continue;
                    total += baseline_local_index(blocks_data[owner], cell);
                }
                baseline_checksum =
                    mix_checksum(baseline_checksum, static_cast<std::uint64_t>(total));
            },
            kPartitionRepeats, options.samples, options.warmup);
        std::uint64_t current_checksum = kChecksumSeed;
        const Measurement current = measure(
            [&]()
            {
                const auto partition = projector.partition_cut_links(links);
                Index total = 0;
                for (const auto &bucket : partition.links)
                    total += static_cast<Index>(bucket.size());
                current_checksum =
                    mix_checksum(current_checksum, static_cast<std::uint64_t>(total));
            },
            kPartitionRepeats, options.samples, options.warmup);
        std::ostringstream detail;
        detail << "baseline_ms=" << baseline.warm_ms
               << " speedup=" << baseline.warm_ms / std::max(current.warm_ms, kSpeedupEpsilon);
        return BenchRow{"partition_cut_links", current, current_checksum, detail.str()};
    }

    BenchRow run_project_bench(const std::vector<domain::BlockDomain> &blocks,
                               const domain::GridGeometry &grid,
                               const moment_proj::MomentBlockProjector &projector,
                               const BenchOptions &options)
    {
        opencal::boundaries::moment::BoundarySpec spec;
        spec.name = "bench";
        spec.patch.reserve(static_cast<std::size_t>(grid.num_nodes()));
        spec.node_velocity.reserve(static_cast<std::size_t>(grid.num_nodes()));
        for (Index flat = 0; flat < grid.num_nodes(); ++flat)
        {
            spec.patch.push_back({flat, 0, false});
            spec.node_velocity.push_back({static_cast<core::real_t>(flat), 0, 0});
        }
        std::uint64_t baseline_checksum = kChecksumSeed;
        const Measurement baseline = measure(
            [&]()
            {
                Index total = 0;
                for (const domain::BlockDomain &block : blocks)
                    for (const auto &node : spec.patch)
                    {
                        const LatticeIndex cell = grid.coords(node.node);
                        if (baseline_contains_inner(block, cell))
                            total += baseline_local_index(block, cell);
                    }
                baseline_checksum =
                    mix_checksum(baseline_checksum, static_cast<std::uint64_t>(total));
            },
            kProjectRepeats, options.samples, options.warmup);
        std::uint64_t current_checksum = kChecksumSeed;
        const Measurement current = measure(
            [&]()
            {
                const auto projection = projector.project_boundary_spec(
                    {"bench", "VelocityInlet", opencal::BoundaryKind::VelocityInlet, &spec});
                Index total = 0;
                for (const auto &local : projection.specs)
                    total += static_cast<Index>(local.patch.size());
                current_checksum =
                    mix_checksum(current_checksum, static_cast<std::uint64_t>(total));
            },
            kProjectRepeats, options.samples, options.warmup);
        std::ostringstream detail;
        detail << "baseline_ms=" << baseline.warm_ms
               << " speedup=" << baseline.warm_ms / std::max(current.warm_ms, kSpeedupEpsilon)
               << " patch=" << spec.patch.size();
        return BenchRow{"project_boundary_spec", current, current_checksum, detail.str()};
    }

    BenchRow run_geometry_bench(const std::vector<domain::BlockDomain> &blocks,
                                const domain::GridGeometry &grid, const BenchOptions &options)
    {
        std::uint64_t checksum = kChecksumSeed;
        const Measurement timing = measure(
            [&]()
            {
                std::uint64_t local_checksum = kChecksumSeed;
                for (Index flat = 0; flat < grid.num_nodes(); ++flat)
                {
                    const LatticeIndex cell = grid.coords(flat);
                    local_checksum = mix_checksum(
                        local_checksum, static_cast<std::uint64_t>(grid.flat_index(cell)));
                }
                for (const domain::BlockDomain &block : blocks)
                {
                    const domain::BlockGeometry geometry(block, grid);
                    const domain::GridGeometry local_grid(block.nx(), block.ny(), block.nz());
                    for (Index node = 0; node < block.total_nodes(); ++node)
                    {
                        const LatticeIndex memory_cell = local_grid.coords(node);
                        const LatticeIndex global_cell = geometry.to_global(memory_cell);
                        const auto status = geometry.to_memory(global_cell);
                        local_checksum = mix_checksum(
                            local_checksum,
                            static_cast<std::uint64_t>(static_cast<int>(status.status)));
                    }
                }
                checksum = local_checksum;
            },
            kGeometryRepeats, options.samples, options.warmup);
        return BenchRow{"geometry_mapping", timing, checksum, ""};
    }

    BenchRow run_sampling_bench(const domain::BlockDomain *blocks_data, std::size_t block_count,
                                const domain::GridGeometry &grid, const BenchOptions &options)
    {
        const int nx = static_cast<int>(grid.dims().x);
        const int ny = static_cast<int>(grid.dims().y);
        std::uint64_t checksum = kChecksumSeed;
        const Measurement timing = measure(
            [&]()
            {
                std::uint64_t local_checksum = kChecksumSeed;
                for (std::size_t block_index = 0; block_index < block_count; ++block_index)
                {
                    const domain::BlockDomain &block = blocks_data[block_index];
                    const domain::GridGeometry local_grid(block.nx(), block.ny(), block.nz());
                    for (Index node = 0; node < block.total_nodes(); ++node)
                    {
                        const LatticeIndex memory_cell = local_grid.coords(node);
                        const int global_x = static_cast<int>(memory_cell.x) - block.halo_x() +
                                             static_cast<int>(block.off_x());
                        const int global_y = static_cast<int>(memory_cell.y) - block.halo_y() +
                                             static_cast<int>(block.off_y());
                        const int global_z = static_cast<int>(memory_cell.z) - block.halo_z() +
                                             static_cast<int>(block.off_z());
                        local_checksum =
                            mix_checksum(local_checksum,
                                         static_cast<std::uint64_t>(core::lattice_flat_index(
                                             LatticeIndex{global_x, global_y, global_z}, nx, ny)));
                    }
                }
                checksum = local_checksum;
            },
            kSamplingRepeats, options.samples, options.warmup);
        return BenchRow{"sampling_index", timing, checksum, ""};
    }

    void write_json(std::ostream &out, const BenchOptions &options, int mpi_rank, int mpi_size,
                    const std::vector<BenchRow> &rows)
    {
        out << "{\n";
        out << "  \"schema\": 1,\n";
        out << "  \"real_t_bytes\": " << sizeof(core::real_t) << ",\n";
        out << "  \"mpi_rank\": " << mpi_rank << ",\n";
        out << "  \"mpi_size\": " << mpi_size << ",\n";
        out << "  \"options\": {\"samples\": " << options.samples
            << ", \"warmup\": " << options.warmup << ", \"cols\": " << options.columns
            << ", \"rows\": " << options.rows << ", \"depth\": " << options.depth
            << ", \"halo\": " << options.halo << "},\n";
        out << "  \"results\": [\n";
        for (std::size_t i = 0; i < rows.size(); ++i)
        {
            const BenchRow &row = rows[i];
            out << "    {\"name\": \"" << row.name
                << "\", \"cold_ms\": " << std::setprecision(kJsonPrecision) << row.timing.cold_ms
                << ", \"warm_ms\": " << row.timing.warm_ms << ", \"checksum\": \"" << std::hex
                << std::setw(kChecksumWidth) << std::setfill('0') << row.checksum << std::dec
                << "\"";
            if (!row.detail.empty())
                out << ", \"detail\": \"" << row.detail << "\"";
            out << "}" << (i + 1 == rows.size() ? "" : ",") << "\n";
        }
        out << "  ]\n";
        out << "}\n";
    }
} // namespace

int main(int argc, char **argv)
{
    BenchOptions options;
    if (argc > 1 && std::string(argv[1]) == "--help")
    {
        parse_options(argc, argv, options);
        return 0;
    }
    if (!parse_options(argc, argv, options))
        return 2;

    int mpi_rank = 0;
    int mpi_size = 1;
#ifdef OPENCAL_ENABLE_MPI
    opencal::communication::MpiEnvironment environment;
    const auto &mpi = opencal::communication::MpiGuard::instance();
    mpi_rank = mpi.rank();
    mpi_size = mpi.size();
#endif

    const std::vector<domain::BlockDomain> blocks = build_blocks(options);
    const domain::GridGeometry grid = make_global_grid(options);
    const domain::DecompositionTopology topology =
        domain::DecompositionTopology::build(blocks, blocks, {}, grid);

    std::vector<std::vector<std::uint8_t>> solids_storage(blocks.size());
    for (std::size_t i = 0; i < blocks.size(); ++i)
        solids_storage[i].assign(static_cast<std::size_t>(blocks[i].total_nodes()), 0);
    std::vector<const std::vector<std::uint8_t> *> solid_views;
    solid_views.reserve(blocks.size());
    for (const auto &solid : solids_storage)
        solid_views.push_back(&solid);
    const auto traits = opencal::boundaries::moment::make_builtin_moment_boundary_traits();
    const moment_proj::MomentBlockProjector projector(topology, solid_views, traits);

    std::vector<BenchRow> rows;
    rows.push_back(run_topology_bench(blocks, grid, options));
    rows.push_back(run_owner_bench(blocks, grid, topology, options));
    rows.push_back(run_partition_bench(blocks.data(), blocks.size(), grid, projector, options));
    rows.push_back(run_project_bench(blocks, grid, projector, options));
    rows.push_back(run_geometry_bench(blocks, grid, options));
    rows.push_back(run_sampling_bench(blocks.data(), blocks.size(), grid, options));

    if (mpi_rank == 0)
    {
        for (const BenchRow &row : rows)
        {
            std::cout << row.name << " cold_ms=" << row.timing.cold_ms
                      << " warm_ms=" << row.timing.warm_ms << " checksum=0x" << std::hex
                      << std::setw(kChecksumWidth) << std::setfill('0') << row.checksum << std::dec;
            if (!row.detail.empty())
                std::cout << " " << row.detail;
            std::cout << "\n";
        }
        std::cout << "environment mpi_size=" << mpi_size << " mpi_rank=" << mpi_rank
                  << " real_t_bytes=" << sizeof(core::real_t) << " samples=" << options.samples
                  << " warmup=" << options.warmup << "\n";
    }
    if (!options.json_output.empty() && mpi_rank == 0)
    {
        std::ofstream output(options.json_output);
        if (!output)
        {
            std::cerr << "failed to open " << options.json_output << "\n";
            return 1;
        }
        write_json(output, options, mpi_rank, mpi_size, rows);
    }
    return 0;
}
