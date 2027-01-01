#include "output_naming_test_helpers.hpp"

namespace
{
    /// 同 rank 多块的真实落盘：两份 piece 都写成且互不覆盖。
    TEST(OutputNaming, MultiBlockPiecesAreWrittenSeparately)
    {
        const auto dir = fresh_dir("opencal_output_naming_pieces");
        ObserverOutput out(dir.string());

        TestField f1(2, 2, 1);
        TestField f2(2, 2, 1);
        auto m1 = view_of(f1, 2, 2, 1);
        auto m2 = view_of(f2, 2, 2, 1);

        std::vector<AnyFieldView> fields1{m1.field()};
        std::vector<AnyFieldView> fields2{m2.field()};
        out.write_vti_snapshot("field", m1, 7, 1.0, 1.0, 1.0, fields1, 4,
                               PieceKey{0, 3, true, true});
        out.write_vti_snapshot("field", m2, 7, 1.0, 1.0, 1.0, fields2, 4,
                               PieceKey{0, 4, true, true});

        const auto piece3 = dir / "field_step_0007_r0_b3.vti";
        const auto piece4 = dir / "field_step_0007_r0_b4.vti";
        ASSERT_TRUE(std::filesystem::exists(piece3));
        ASSERT_TRUE(std::filesystem::exists(piece4));
        EXPECT_GT(written_bytes(piece3), 0u);
        EXPECT_GT(written_bytes(piece4), 0u);

        // 清单引用的名字与落盘文件同名：命名只有一个来源。
        EXPECT_EQ(piece3.filename().string(), opencal::observers::naming::piece_stem(
                                                  "field", 7, 4, PieceKey{0, 3, true, true}) +
                                                  ".vti");

        std::filesystem::remove_all(dir);
    }

    /// 分解快照的完整落盘：两片 + extras 写两个 .vti 与一个 .pvti，清单里的
    /// Source 全部命中磁盘，WholeExtent 与 piece 边界来自显式布局而不是块尺寸。
    TEST(OutputNaming, DecomposedSnapshotWritesPiecesAndManifestFromLayout)
    {
        const auto dir = fresh_dir("opencal_output_naming_decomposed");
        ObserverOutput out(dir.string());

        TestField f1(2, 2, 1);
        TestField f2(2, 2, 1);
        ScalarField s1(4);
        ScalarField s2(4);
        s1.values = {1.0, 2.0, 3.0, 4.0};
        s2.values = {5.0, 6.0, 7.0, 8.0};

        std::vector<opencal::observers::PieceSpec> pieces{
            {view_of(f1, 2, 2, 1), PieceKey{0, 3, true, true}},
            {view_of(f2, 2, 2, 1), PieceKey{0, 4, true, true}}};
        std::vector<std::vector<opencal::observers::SnapshotField>> extras{
            {{AnyFieldView(s1), ""}}, {{AnyFieldView(s2), ""}}};

        opencal::observers::SnapshotLayout layout;
        layout.global = {{0, 0, 0}, {4, 2, 1}};
        layout.halo = {1, 1, 0};
        layout.pieces = {{PieceKey{0, 3, true, true}, {{0, 0, 0}, {2, 2, 1}}},
                         {PieceKey{0, 4, true, true}, {{2, 0, 0}, {4, 2, 1}}}};

        ASSERT_TRUE(out.write_vti_snapshot("field", pieces, 7, 1.0, 1.0, 1.0, extras, layout, 4));

        const auto piece3 = dir / "field_step_0007_r0_b3.vti";
        const auto piece4 = dir / "field_step_0007_r0_b4.vti";
        const auto manifest = dir / "field_step_0007.pvti";
        ASSERT_TRUE(std::filesystem::exists(piece3));
        ASSERT_TRUE(std::filesystem::exists(piece4));
        ASSERT_TRUE(std::filesystem::exists(manifest));

        // 附加字段与主宏观场一起落盘：基线（单块同步写）的 DataArray 集合相同。
        std::vector<AnyFieldView> baseline_fields{AnyFieldView(f1), AnyFieldView(s1)};
        out.write_vti_snapshot("baseline", view_of(f1, 2, 2, 1), 7, 1.0, 1.0, 1.0, baseline_fields,
                               4);
        const auto expected = array_names(read_text(dir / "baseline_step_0007.vti"));
        EXPECT_EQ(array_names(read_text(piece3)), expected);
        EXPECT_EQ(array_names(read_text(piece4)), expected);

        // 清单只声明一片的字段，但 Source 必须全部指向真实落盘文件；WholeExtent
        // 与每片的 Extent 来自 layout（含 halo），不是块内数组尺寸。
        const std::string pvti = read_text(manifest);
        const char *real_type =
            sizeof(opencal::core::real_t) == sizeof(double) ? "Float64" : "Float32";
        const std::string expected_pvti =
            std::string("<?xml version=\"1.0\"?>\n"
                        "<VTKFile type=\"PImageData\" version=\"1.0\" byte_order=\"BigEndian\">\n"
                        "  <PImageData WholeExtent=\"-1 4 -1 2 0 0\" GhostLevel=\"0\" "
                        "Origin=\"0 0 0\" Spacing=\"1 1 1\">\n"
                        "    <PPointData Scalars=\"rho\" Vectors=\"Velocity\">\n"
                        "      <PDataArray type=\"") +
            real_type +
            "\" Name=\"rho\" NumberOfComponents=\"1\"/>\n"
            "      <PDataArray type=\"" +
            real_type +
            "\" Name=\"pressure\" NumberOfComponents=\"1\"/>\n"
            "      <PDataArray type=\"" +
            real_type +
            "\" Name=\"Velocity\" NumberOfComponents=\"3\"/>\n"
            "    </PPointData>\n"
            "    <Piece Extent=\"0 1 0 1 0 0\" Source=\"field_step_0007_r0_b3.vti\"/>\n"
            "    <Piece Extent=\"2 3 0 1 0 0\" Source=\"field_step_0007_r0_b4.vti\"/>\n"
            "  </PImageData>\n"
            "</VTKFile>\n";
        EXPECT_EQ(pvti, expected_pvti);
        // 清单没有 FieldData 段（Step 只属于每片），其余数组集合与 piece 一致。
        auto manifest_names = array_names(pvti);
        manifest_names.erase(std::remove(manifest_names.begin(), manifest_names.end(), "Step"),
                             manifest_names.end());
        auto piece_names = expected;
        piece_names.erase(std::remove(piece_names.begin(), piece_names.end(), "Step"),
                          piece_names.end());
        EXPECT_EQ(manifest_names, piece_names);

        for (const char *source : {"field_step_0007_r0_b3.vti", "field_step_0007_r0_b4.vti"})
            EXPECT_TRUE(std::filesystem::exists(dir / source));

        std::filesystem::remove_all(dir);
    }

    /// rank 0 没有任何本地片时仍需发布清单，否则其它 rank 的片在 PVTI 中不可见。
    TEST(OutputNaming, RankZeroWithoutPiecesStillPublishesManifest)
    {
        const auto dir = fresh_dir("opencal_output_naming_empty_rank");
        ObserverOutput out(dir.string());
        std::vector<opencal::observers::PieceSpec> pieces;
        std::vector<std::vector<opencal::observers::SnapshotField>> extras;
        opencal::observers::SnapshotLayout layout;
        layout.global = {{0, 0, 0}, {4, 2, 1}};
        layout.halo = {1, 1, 0};
        layout.pieces = {{PieceKey{0, 3, true, true}, {{0, 0, 0}, {2, 2, 1}}},
                         {PieceKey{0, 4, true, true}, {{2, 0, 0}, {4, 2, 1}}}};

        EXPECT_FALSE(out.write_vti_snapshot("field", pieces, 7, 1.0, 1.0, 1.0, extras, layout, 4));
        const auto manifest = dir / "field_step_0007.pvti";
        ASSERT_TRUE(std::filesystem::exists(manifest));
        const std::string pvti = read_text(manifest);
        EXPECT_NE(pvti.find("Source=\"field_step_0007_r0_b3.vti\""), std::string::npos);
        EXPECT_NE(pvti.find("Source=\"field_step_0007_r0_b4.vti\""), std::string::npos);
        std::filesystem::remove_all(dir);
    }

    /// 分布式清单引用的每个片都必须能在 layout 中找到，缺片时显式失败。
    TEST(OutputNaming, DistributedPieceMissingFromLayoutFails)
    {
        const auto dir = fresh_dir("opencal_output_naming_missing_piece");
        ObserverOutput out(dir.string());
        constexpr Index kMissingBlock = 9;
        TestField f1(2, 2, 1);
        std::vector<opencal::observers::PieceSpec> pieces{
            {view_of(f1, 2, 2, 1), PieceKey{0, kMissingBlock, true, true}}};
        std::vector<std::vector<opencal::observers::SnapshotField>> extras(1);
        opencal::observers::SnapshotLayout layout;
        layout.global = {{0, 0, 0}, {4, 2, 1}};
        layout.halo = {1, 1, 0};
        layout.pieces = {{PieceKey{0, 3, true, true}, {{0, 0, 0}, {2, 2, 1}}}};

        EXPECT_THROW(out.write_vti_snapshot("field", pieces, 7, 1.0, 1.0, 1.0, extras, layout, 4),
                     opencal::ConfigValidationFailed);
        std::filesystem::remove_all(dir);
    }

    /// 空盒与尺寸失配的 VTK/PVTI 几何在写盘前显式拒绝。
    TEST(OutputNaming, VtkAdaptersRejectEmptyOrMismatchedPieceGeometry)
    {
        opencal::io::VtkImageSnapshot snapshot =
            opencal::io::VtkImageSnapshot::piece("dummy.vti", 2, 2, 1);
        EXPECT_THROW(snapshot.set_region({{0, 0, 0}, {3, 2, 1}}, {{0, 0, 0}, {4, 2, 1}}, {0, 0, 0}),
                     opencal::ConfigValidationFailed);
        EXPECT_THROW(snapshot.set_region({{0, 0, 0}, {2, 2, 1}}, {{0, 0, 0}, {0, 0, 0}}, {0, 0, 0}),
                     opencal::ConfigValidationFailed);
        EXPECT_THROW(
            snapshot.set_region({{0, 0, 0}, {2, 2, 1}}, {{0, 0, 0}, {4, 2, 1}}, {-1, 0, 0}),
            opencal::ConfigValidationFailed);

        EXPECT_THROW(opencal::io::VtkPvtiWriter("dummy.pvti", {{0, 0, 0}, {0, 0, 0}}, {0, 0, 0}),
                     opencal::ConfigValidationFailed);
        opencal::io::VtkPvtiWriter pvti("dummy.pvti", {{0, 0, 0}, {4, 2, 1}}, {1, 1, 0});
        EXPECT_THROW(pvti.add_piece("a.vti", {{0, 0, 0}, {0, 2, 1}}),
                     opencal::ConfigValidationFailed);
        EXPECT_THROW(pvti.add_piece("a.vti", {{0, 0, 0}, {6, 2, 1}}),
                     opencal::ConfigValidationFailed);
        EXPECT_THROW(pvti.add_piece("", {{0, 0, 0}, {2, 2, 1}}), opencal::ConfigValidationFailed);
    }

    /// 同一 rank 上的块必须共享同一 halo 宽度，异构 halo 在配置期拒绝。
    TEST(OutputNaming, FieldSnapshotRejectsHeterogeneousHalo)
    {
        constexpr Index kHeteroGlobalNx = 8;
        constexpr int kHeteroSteps = 10;
        const auto dir = fresh_dir("opencal_output_naming_hetero_halo");
        opencal::SimulationAssembly sim;
        sim.global_domain.Nx = kHeteroGlobalNx;
        sim.global_domain.Ny = 4;
        sim.global_domain.Nz = 1;
        sim.mpi_blocks.push_back(
            MpiBlockInfo{BlockDomain(0, 4, 4, 1, 1, 1, 0, 0, 0, 0, 0, false, false, false), 0});
        sim.mpi_blocks.push_back(
            MpiBlockInfo{BlockDomain(1, 4, 4, 1, 2, 1, 0, 2, 0, 0, 0, false, false, false), 1});

        opencal::Config run_config;
        opencal::preprocessing::PreprocessingResult prep;
        opencal::pipeline::Driver driver;
        opencal::observers::EmptyObservationServices services;
        opencal::pipeline::ObserverFactoryArgs args{cfg::View{nullptr},
                                                    kHeteroSteps,
                                                    std::string("field"),
                                                    dir.string(),
                                                    sim,
                                                    run_config,
                                                    prep,
                                                    driver,
                                                    services};
        opencal::observers::FieldSnapshotObserver observer;
        EXPECT_THROW(observer.configure_impl(args), opencal::ConfigValidationFailed);
        std::filesystem::remove_all(dir);
    }

} // namespace
