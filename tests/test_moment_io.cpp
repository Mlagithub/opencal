#include <gtest/gtest.h>
#include <OpenCAL/core/lattice/D2Q9.hpp>
#include <OpenCAL/core/enums.hpp>
#include <OpenCAL/representation/moment/storage.hpp>
#include <OpenCAL/representation/moment/view.hpp>
#include <OpenCAL/domain/force_accumulator.hpp>
#include <OpenCAL/io/moment/moment_io.hpp>
#include <OpenCAL/scheme/moment_scheme.hpp>
#include <OpenCAL/representation/moment/state.hpp>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

namespace core = opencal::core;
namespace io = opencal::io::moment;
namespace pipeline = opencal::pipeline;
namespace representation = opencal::representation;
using opencal::RepresentationKind;
using opencal::core::Index;
using opencal::domain::ForceAccumulator;
using opencal::domain::ForceReference;

namespace
{

    using Storage2 = opencal::representation::moment::MomentStorage<2, opencal::core::real_t, opencal::core::real_t>;
    using View2 = opencal::representation::moment::MomentView<2, opencal::core::real_t, opencal::core::real_t>;

    /// The writer names the element type it is handed, and the export surface
    /// only accepts compute-precision storage, so the expected name follows the
    /// build's precision instead of being fixed.
    const std::string kScalarType =
        std::is_same_v<opencal::core::real_t, float> ? "float" : "double";

    /// Values travel through real_t, so a comparison against a double literal
    /// has to leave room for the rounding of a single-precision build.
    constexpr double kRealTol =
        std::is_same_v<opencal::core::real_t, float> ? 1e-5 : 1e-12;

    std::string temp_path(const std::string &name)
    {
        return (std::filesystem::temp_directory_path() / name).string();
    }

    std::string read_file(const std::string &path)
    {
        std::ifstream in(path, std::ios::binary);
        std::ostringstream buffer;
        buffer << in.rdbuf();
        return buffer.str();
    }

    void fill_distinct(Storage2 &storage, int nx, int ny)
    {
        auto fill = [&](View2 view) {
            for (Index n = 0; n < view.num_nodes(); ++n)
            {
                view.set_rho(n, 1.0 + 0.01 * static_cast<double>(n));
                view.set_u(n, 0, 0.001 * static_cast<double>(n));
                view.set_u(n, 1, -0.002 * static_cast<double>(n));
                for (int c = 0; c < 3; ++c)
                    view.set_pi(n, c,
                                0.0001 * static_cast<double>(n + c));
            }
        };
        (void)nx;
        (void)ny;
        fill(View2(storage.state(0)));
        fill(View2(storage.state(1)));
    }

    void fill_moment_sentinel(Storage2 &storage, core::real_t value, int layer_index)
    {
        for (int layer = 0; layer < 2; ++layer)
        {
            View2 view(storage.state(layer));
            for (Index n = 0; n < view.num_nodes(); ++n)
            {
                view.set_rho(n, value);
                view.set_u(n, 0, value);
                view.set_u(n, 1, value);
                for (int c = 0; c < 3; ++c)
                    view.set_pi(n, c, value);
            }
        }
        storage.set_current_index(layer_index);
    }

    void expect_moment_sentinel(Storage2 &storage, core::real_t value, int layer_index)
    {
        EXPECT_EQ(storage.current_index(), layer_index);
        for (int layer = 0; layer < 2; ++layer)
        {
            View2 view(storage.state(layer));
            for (Index n = 0; n < view.num_nodes(); ++n)
            {
                EXPECT_EQ(view.rho(n), value);
                EXPECT_EQ(view.u(n, 0), value);
                EXPECT_EQ(view.u(n, 1), value);
                for (int c = 0; c < 3; ++c)
                    EXPECT_EQ(view.pi(n, c), value);
            }
        }
    }

    std::vector<char> read_moment_file(const std::string &path)
    {
        std::ifstream in(path, std::ios::binary);
        return std::vector<char>(std::istreambuf_iterator<char>(in),
                                 std::istreambuf_iterator<char>());
    }

    void write_moment_file(const std::string &path, const std::vector<char> &bytes)
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        ASSERT_TRUE(out.good());
    }

} // namespace

TEST(MomentIo, VtkWritersProduceExpectedFields)
{
    const int nx = 4, ny = 3, nz = 1;
    const Index count = static_cast<Index>(nx) * ny * nz;

    Storage2 storage(count);
    fill_distinct(storage, nx, ny);
    View2 view(storage.state(0));

    std::vector<std::uint8_t> solid(count, 0);
    solid[2] = 1;
    solid[7] = 1;

    io::GridExtent grid;
    grid.nx = nx;
    grid.ny = ny;
    grid.nz = nz;
    grid.origin = {0.5, 0.25, 0.0};
    grid.spacing = {1.0, 2.0, 1.0};

    const std::string legacy = temp_path("opencal_moment_legacy.vtk");
    io::write_vtk_legacy(legacy, view, solid, grid);
    const std::string legacy_text = read_file(legacy);
    EXPECT_NE(legacy_text.find("# vtk DataFile Version 3.0"),
              std::string::npos);
    EXPECT_NE(legacy_text.find("DIMENSIONS 4 3 1"), std::string::npos);
    EXPECT_NE(legacy_text.find("SCALARS rho " + kScalarType + " 1"),
              std::string::npos);
    EXPECT_NE(legacy_text.find("VECTORS velocity " + kScalarType),
              std::string::npos);
    EXPECT_NE(legacy_text.find("SCALARS pi_xx " + kScalarType + " 1"),
              std::string::npos);
    EXPECT_NE(legacy_text.find("SCALARS pi_yy " + kScalarType + " 1"),
              std::string::npos);
    EXPECT_NE(legacy_text.find("SCALARS solid unsigned_char 1"),
              std::string::npos);

    const std::string vtu = temp_path("opencal_moment_piece.vtu");
    io::write_vtu(vtu, view, solid, grid);
    const std::string vtu_text = read_file(vtu);
    EXPECT_NE(vtu_text.find("<VTKFile type=\"UnstructuredGrid\""),
              std::string::npos);
    EXPECT_NE(vtu_text.find("NumberOfPoints=\"12\""), std::string::npos);
    EXPECT_NE(vtu_text.find("Name=\"velocity\" NumberOfComponents=\"3\""),
              std::string::npos);
    EXPECT_NE(vtu_text.find("Name=\"pi_xy\""), std::string::npos);
    EXPECT_NE(vtu_text.find("Name=\"solid\" NumberOfComponents=\"1\""),
              std::string::npos);

    const std::string pvtu = temp_path("opencal_moment_master.pvtu");
    io::write_pvtu(pvtu, {"opencal_moment_piece.vtu"}, 2, true);
    const std::string pvtu_text = read_file(pvtu);
    EXPECT_NE(pvtu_text.find("<PUnstructuredGrid"), std::string::npos);
    EXPECT_NE(pvtu_text.find("<Piece Source=\"opencal_moment_piece.vtu\"/>"),
              std::string::npos);
    EXPECT_NE(pvtu_text.find("Name=\"pi_yy\""), std::string::npos);
    EXPECT_NE(pvtu_text.find("Name=\"solid\""), std::string::npos);

    std::filesystem::remove(legacy);
    std::filesystem::remove(vtu);
    std::filesystem::remove(pvtu);
}

TEST(MomentIo, ForceCsvWritesTotalAndZones)
{
    ForceReference<2> reference;
    reference.rho = 1.0;
    reference.u = 2.0;
    reference.length = 1.0;
    // Dynamic area = 0.5 * 1 * 4 * 1 = 2.

    ForceAccumulator<2> accumulator(reference);
    accumulator.reset();
    accumulator.add_zone(0, {2.0, 1.0}, {1.0, 0.5}, {1.0, 0.5},
                         {0.0, 0.0, 3.0});
    accumulator.add_zone(1, {4.0, 2.0}, {2.0, 1.0}, {2.0, 1.0},
                         {0.0, 0.0, 6.0});

    const std::string path = temp_path("opencal_force.csv");
    {
        io::ForceCsvWriter<2> writer(path);
        writer.write(0, accumulator);
        writer.write(1, accumulator);
    }

    const std::string text = read_file(path);
    std::istringstream lines(text);
    std::string header;
    std::getline(lines, header);
    EXPECT_EQ(header, "step,cd,cl,cm,z0_cd,z0_cl,z0_cm,z1_cd,z1_cl,z1_cm");

    std::string row;
    std::getline(lines, row);
    std::istringstream cells(row);
    std::string cell;
    std::vector<double> values;
    std::getline(cells, cell, ',');
    EXPECT_EQ(cell, "0");
    while (std::getline(cells, cell, ','))
        values.push_back(std::stod(cell));

    EXPECT_EQ(values.size(), 9u);
    EXPECT_NEAR(values[0], 3.0, 1e-12);  // total cd = 6 / 2
    EXPECT_NEAR(values[1], 1.5, 1e-12);  // total cl = 3 / 2
    EXPECT_NEAR(values[2], 4.5, 1e-12);  // total cm = (3 + 6) / 2
    EXPECT_NEAR(values[3], 1.0, 1e-12);  // zone 0 cd = 2 / 2
    EXPECT_NEAR(values[4], 0.5, 1e-12);
    EXPECT_NEAR(values[5], 1.5, 1e-12);  // zone 0 cm = 3 / 2
    EXPECT_NEAR(values[6], 2.0, 1e-12);  // zone 1 cd = 4 / 2
    EXPECT_NEAR(values[7], 1.0, 1e-12);
    EXPECT_NEAR(values[8], 3.0, 1e-12);  // zone 1 cm = 6 / 2

    std::filesystem::remove(path);
}

TEST(MomentIo, CheckpointRoundTripsState)
{
    const int nx = 4, ny = 2, nz = 1;
    const Index count = static_cast<Index>(nx) * ny * nz;

    Storage2 storage(count);
    fill_distinct(storage, nx, ny);
    storage.set_current_index(1);

    const std::string path = temp_path("opencal_moment.ckpt");
    const auto saved =
        io::save_checkpoint(path, storage, 42, 1.8, nx, ny, nz);
    EXPECT_EQ(saved.step, 42u);
    EXPECT_EQ(saved.current, 1);
    EXPECT_EQ(saved.nx, nx);

    storage.set_current_index(0);
    for (int layer = 0; layer < 2; ++layer)
    {
        View2 view(storage.state(layer));
        for (Index n = 0; n < view.num_nodes(); ++n)
        {
            view.set_rho(n, -1.0);
            view.set_u(n, 0, -1.0);
            view.set_u(n, 1, -1.0);
            for (int c = 0; c < 3; ++c)
                view.set_pi(n, c, -1.0);
        }
    }

    const auto loaded = io::load_checkpoint(path, storage);
    EXPECT_EQ(loaded.step, 42u);
    EXPECT_EQ(loaded.current, 1);
    EXPECT_NEAR(loaded.omega, 1.8, kRealTol);
    EXPECT_EQ(storage.current_index(), 1);

    for (int layer = 0; layer < 2; ++layer)
    {
        View2 view(storage.state(layer));
        for (Index n = 0; n < view.num_nodes(); ++n)
        {
            EXPECT_NEAR(view.rho(n), 1.0 + 0.01 * static_cast<double>(n), kRealTol);
            EXPECT_NEAR(view.u(n, 0), 0.001 * static_cast<double>(n), kRealTol);
            EXPECT_NEAR(view.u(n, 1), -0.002 * static_cast<double>(n), kRealTol);
            for (int c = 0; c < 3; ++c)
                EXPECT_NEAR(view.pi(n, c),
                            0.0001 * static_cast<double>(n + c), kRealTol);
        }
    }

    // A wrong grid extent is rejected before the payload is committed.
    const std::string bad_grid = temp_path("opencal_moment_bad_grid.ckpt");
    io::save_checkpoint(bad_grid, storage, 1, 1.9, nx + 1, ny, nz);
    EXPECT_THROW(io::load_checkpoint(bad_grid, storage), std::runtime_error);

    // A damaged magic is rejected as well.
    {
        std::fstream file(path, std::ios::binary | std::ios::in |
                                    std::ios::out);
        EXPECT_TRUE(file.good());
        file.seekp(0);
        file.put('X');
    }
    EXPECT_THROW(io::load_checkpoint(path, storage), std::runtime_error);

    std::filesystem::remove(path);
    std::filesystem::remove(bad_grid);
}

TEST(MomentIo, LegacyVersionOneCheckpointIsReadable)
{
    const int nx = 4, ny = 2, nz = 1;
    const Index count = static_cast<Index>(nx) * ny * nz;
    Storage2 source(count);
    fill_distinct(source, nx, ny);
    source.set_current_index(1);

    std::vector<char> body;
    const auto append_bytes = [&body](const void *data, std::size_t size)
    {
        const auto *first = static_cast<const char *>(data);
        body.insert(body.end(), first, first + size);
    };
    const auto append_value = [&](auto value) { append_bytes(&value, sizeof(value)); };
    const char magic[8] = {'O', 'C', 'A', 'L', 'M', 'O', 'M', '\0'};
    append_bytes(magic, sizeof(magic));
    append_value(static_cast<std::uint32_t>(1));
    append_value(static_cast<std::uint32_t>(2));
    append_value(static_cast<std::uint32_t>(3));
    append_value(static_cast<std::uint32_t>(3));
    append_value(static_cast<std::uint64_t>(count));
    append_value(static_cast<std::uint64_t>(source.state(0).macro.padded_nodes()));
    append_value(static_cast<std::uint64_t>(source.state(0).pi.padded_nodes()));
    append_value(static_cast<std::uint32_t>(sizeof(core::real_t)));
    append_value(static_cast<std::uint32_t>(sizeof(core::real_t)));
    append_value(static_cast<std::uint8_t>(1));
    append_value(static_cast<std::int32_t>(1));
    append_value(static_cast<std::uint64_t>(77));
    append_value(static_cast<double>(1.8));
    append_value(static_cast<std::int32_t>(nx));
    append_value(static_cast<std::int32_t>(ny));
    append_value(static_cast<std::int32_t>(nz));
    const std::size_t macro_bytes =
        static_cast<std::size_t>(source.state(0).macro.padded_nodes()) * 3 * sizeof(core::real_t);
    const std::size_t pi_bytes =
        static_cast<std::size_t>(source.state(0).pi.padded_nodes()) * 3 * sizeof(core::real_t);
    append_bytes(source.state(0).macro.data(), macro_bytes);
    append_bytes(source.state(0).pi.data(), pi_bytes);
    append_bytes(source.state(1).macro.data(), macro_bytes);
    append_bytes(source.state(1).pi.data(), pi_bytes);
    std::uint64_t hash = 1469598103934665603ULL;
    for (unsigned char byte : body)
    {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    append_value(static_cast<std::uint64_t>(hash));

    const std::string path = temp_path("opencal_moment_v1.ckpt");
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(out.is_open());
        out.write(body.data(), static_cast<std::streamsize>(body.size()));
        ASSERT_TRUE(out.good());
    }

    Storage2 target(count);
    target.set_current_index(0);
    for (int layer = 0; layer < 2; ++layer)
    {
        View2 view(target.state(layer));
        for (Index n = 0; n < view.num_nodes(); ++n)
        {
            view.set_rho(n, -1.0);
            view.set_u(n, 0, -1.0);
            view.set_u(n, 1, -1.0);
            for (int c = 0; c < 3; ++c)
                view.set_pi(n, c, -1.0);
        }
    }
    const auto loaded = io::load_checkpoint(path, target);
    EXPECT_EQ(loaded.step, 77u);
    EXPECT_EQ(loaded.current, 1);
    EXPECT_EQ(loaded.nx, nx);
    EXPECT_EQ(target.current_index(), 1);
    for (int layer = 0; layer < 2; ++layer)
    {
        View2 view(target.state(layer));
        for (Index n = 0; n < view.num_nodes(); ++n)
        {
            EXPECT_NEAR(view.rho(n), 1.0 + 0.01 * static_cast<double>(n), kRealTol);
            EXPECT_NEAR(view.u(n, 0), 0.001 * static_cast<double>(n), kRealTol);
            EXPECT_NEAR(view.u(n, 1), -0.002 * static_cast<double>(n), kRealTol);
            for (int c = 0; c < 3; ++c)
                EXPECT_NEAR(view.pi(n, c), 0.0001 * static_cast<double>(n + c), kRealTol);
        }
    }
    std::filesystem::remove(path);
}

TEST(MomentIo, CorruptCurrentAndLegacyCheckpointsLeaveStateUntouched)
{
    const int nx = 4, ny = 2, nz = 1;
    const Index count = static_cast<Index>(nx) * ny * nz;
    constexpr core::real_t kSentinel = core::real_t(-7.25);
    const std::string path = temp_path("opencal_moment_atomic.ckpt");

    Storage2 source(count);
    fill_distinct(source, nx, ny);
    source.set_current_index(1);
    io::save_checkpoint(path, source, 42, 1.8, nx, ny, nz);
    const std::vector<char> body = read_moment_file(path);

    Storage2 target(count);
    fill_moment_sentinel(target, kSentinel, 0);

    auto tampered = body;
    tampered[tampered.size() / 2] ^= 0x01;
    write_moment_file(path, tampered);
    EXPECT_THROW(io::load_checkpoint(path, target), std::runtime_error);
    expect_moment_sentinel(target, kSentinel, 0);

    write_moment_file(path, std::vector<char>(body.begin(), body.begin() + body.size() / 2));
    EXPECT_THROW(io::load_checkpoint(path, target), std::runtime_error);
    expect_moment_sentinel(target, kSentinel, 0);

    // Legacy version one: corrupt the trailing FNV checksum after the layers.
    std::vector<char> legacy;
    const auto append_bytes = [&legacy](const void *data, std::size_t size)
    {
        const auto *first = static_cast<const char *>(data);
        legacy.insert(legacy.end(), first, first + size);
    };
    const auto append_value = [&append_bytes](auto value) { append_bytes(&value, sizeof(value)); };
    const char magic[8] = {'O', 'C', 'A', 'L', 'M', 'O', 'M', '\0'};
    append_bytes(magic, sizeof(magic));
    append_value(static_cast<std::uint32_t>(1));
    append_value(static_cast<std::uint32_t>(2));
    append_value(static_cast<std::uint32_t>(3));
    append_value(static_cast<std::uint32_t>(3));
    append_value(static_cast<std::uint64_t>(count));
    append_value(static_cast<std::uint64_t>(source.state(0).macro.padded_nodes()));
    append_value(static_cast<std::uint64_t>(source.state(0).pi.padded_nodes()));
    append_value(static_cast<std::uint32_t>(sizeof(core::real_t)));
    append_value(static_cast<std::uint32_t>(sizeof(core::real_t)));
    append_value(static_cast<std::uint8_t>(1));
    append_value(static_cast<std::int32_t>(1));
    append_value(static_cast<std::uint64_t>(77));
    append_value(static_cast<double>(1.8));
    append_value(static_cast<std::int32_t>(nx));
    append_value(static_cast<std::int32_t>(ny));
    append_value(static_cast<std::int32_t>(nz));
    const std::size_t macro_bytes =
        static_cast<std::size_t>(source.state(0).macro.padded_nodes()) * 3 * sizeof(core::real_t);
    const std::size_t pi_bytes =
        static_cast<std::size_t>(source.state(0).pi.padded_nodes()) * 3 * sizeof(core::real_t);
    append_bytes(source.state(0).macro.data(), macro_bytes);
    append_bytes(source.state(0).pi.data(), pi_bytes);
    append_bytes(source.state(1).macro.data(), macro_bytes);
    append_bytes(source.state(1).pi.data(), pi_bytes);
    std::uint64_t hash = 1469598103934665603ULL;
    for (unsigned char byte : legacy)
    {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    append_value(static_cast<std::uint64_t>(hash));
    legacy.back() ^= 0x01;
    write_moment_file(path, legacy);
    EXPECT_THROW(io::load_checkpoint(path, target), std::runtime_error);
    expect_moment_sentinel(target, kSentinel, 0);

    std::filesystem::remove(path);
}

TEST(MomentIo, ProbeRecorderWritesLongRows)
{
    const int nx = 4, ny = 3;
    const Index count = static_cast<Index>(nx) * ny;
    Storage2 storage(count);
    fill_distinct(storage, nx, ny);
    View2 view(storage.state(0));

    const std::string path = temp_path("opencal_probes.csv");
    {
        io::ProbeRecorder<2, opencal::core::real_t, opencal::core::real_t> recorder(path);
        recorder.add("upstream", 0);
        recorder.add("wake point", 5);
        recorder.record(0, view);
        recorder.record(2, view);
    }

    const std::string text = read_file(path);
    std::istringstream lines(text);
    std::string header;
    std::getline(lines, header);
    EXPECT_EQ(header, "step,probe,rho,ux,uy,pi_xx,pi_xy,pi_yy");

    std::vector<std::string> rows;
    std::string row;
    while (std::getline(lines, row))
        if (!row.empty())
            rows.push_back(row);
    EXPECT_EQ(rows.size(), 4u);
    EXPECT_NE(rows[0].find("\"upstream\""), std::string::npos);
    EXPECT_NE(rows[1].find("\"wake point\""), std::string::npos);

    std::filesystem::remove(path);
}

TEST(MomentIo, StateStorageAdapterMirrorsPdfState)
{
    // The moment state must be reachable through the same read-only interface
    // a PDF state uses, so a cold-path consumer never needs the lattice.
    opencal::representation::moment::MomentStateStorage<2, opencal::core::real_t, opencal::core::real_t> state(6);
    {
        View2 cur(state.storage().current());
        cur.set_rho(1, 1.5);
        cur.set_u(1, 0, 0.25);
        cur.set_u(1, 1, -0.5);
        for (int c = 0; c < 3; ++c)
            cur.set_pi(1, c, 0.0);
        cur.set_pi(1, 0, 1, 0.125);
    }

    auto adapter = state.state_view();
    const core::IStateStorage &base = adapter;
    EXPECT_EQ(base.representation(), RepresentationKind::Moment);
    EXPECT_EQ(base.num_nodes(), 6u);
    EXPECT_EQ(base.num_components(), 6); // rho, ux, uy, pi_xx, pi_xy, pi_yy

    const auto field = base.field_view();
    EXPECT_EQ(std::string(field.name(0)), "rho");
    EXPECT_EQ(std::string(field.name(1)), "ux");
    EXPECT_EQ(std::string(field.name(2)), "uy");
    EXPECT_EQ(std::string(field.name(3)), "pi_xx");
    EXPECT_EQ(std::string(field.name(4)), "pi_xy");
    EXPECT_EQ(std::string(field.name(5)), "pi_yy");

    EXPECT_DOUBLE_EQ(field.data(0)[1], 1.5);
    EXPECT_DOUBLE_EQ(field.data(1)[1], 0.25);
    EXPECT_DOUBLE_EQ(field.data(2)[1], -0.5);
    EXPECT_DOUBLE_EQ(field.data(4)[1], 0.125);

    EXPECT_EQ(field.num_vec_groups(), 1);
    const auto vg = field.vec_group(0);
    EXPECT_STREQ(vg.name, "Velocity");
    EXPECT_EQ(vg.x_idx, 1);
    EXPECT_EQ(vg.y_idx, 2);
    EXPECT_EQ(vg.z_idx, -1);
}

TEST(MomentIo, SimulationExposesMomentStateStorage)
{
    using Lattice = core::lattice::D2Q9;
    using Simulation = opencal::scheme::HOMEEngine<Lattice, opencal::core::real_t, opencal::core::real_t>;

    Simulation::grid_t grid;
    grid.nx = 2;
    grid.ny = 2;
    grid.nz = 1;
    grid.periodic = {true, true, true};

    std::vector<std::uint8_t> solid(4, 0);
    std::vector<core::SurfaceData> links;
    Simulation simulation(grid, solid, links, 1.9);

    auto state = simulation.moment_state();
    EXPECT_EQ(state.representation(), RepresentationKind::Moment);
    EXPECT_EQ(state.num_nodes(), 4u);
    EXPECT_EQ(state.num_components(), 6);
}

TEST(MomentIo, SimulationHostSyncHookIsCalled)
{
    using Lattice = core::lattice::D2Q9;
    using Simulation = opencal::scheme::HOMEEngine<Lattice, opencal::core::real_t, opencal::core::real_t>;

    const int nx = 4, ny = 4;
    const Index count = static_cast<Index>(nx) * ny;

    Simulation::grid_t grid;
    grid.nx = nx;
    grid.ny = ny;
    grid.nz = 1;
    grid.periodic = {true, true, true};

    std::vector<std::uint8_t> solid(count, 0);
    std::vector<core::SurfaceData> links;

    Simulation simulation(grid, solid, links, 1.9);
    auto init = [&](View2 view) {
        for (Index n = 0; n < view.num_nodes(); ++n)
        {
            view.set_rho(n, 1.0);
            view.set_u(n, 0, 0.0);
            view.set_u(n, 1, 0.0);
            for (int c = 0; c < 3; ++c)
                view.set_pi(n, c, 0.0);
        }
    };
    auto cur = simulation.current_view();
    init(cur);
    auto nxt = simulation.next_view();
    init(nxt);

    EXPECT_FALSE(simulation.has_host_sync());

    int calls = 0;
    simulation.set_host_sync([&]() { ++calls; });
    EXPECT_TRUE(simulation.has_host_sync());

    simulation.begin_step();
    simulation.collide_emit_pass();
    simulation.exchange_begin();
    simulation.exchange_end();
    simulation.stream_commit_pass();
    simulation.swap_stage();
    simulation.sync_to_host();
    EXPECT_EQ(calls, 1);

    io::GridExtent extent;
    extent.nx = nx;
    extent.ny = ny;
    extent.nz = 1;
    const std::string path = temp_path("opencal_sim_state.vtu");
    io::write_vtu(path, simulation.current_view(),
                  simulation.solid_mask(), extent);
    EXPECT_FALSE(read_file(path).empty());

    std::filesystem::remove(path);
}
