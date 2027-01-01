#include "output_naming_test_helpers.hpp"

namespace
{
    /// 串行单块：文件名必须与未分解时的既有布局一致。
    TEST(OutputNaming, SingleBlockSerialKeepsExistingNames)
    {
        const PieceKey key{}; // rank 0、块 0、既不分解也只有一块
        EXPECT_EQ(opencal::observers::naming::piece_stem("field", 5, 4, key), "field_step_0005");
        EXPECT_EQ(opencal::observers::naming::tagged_path("t_mean_velocity.csv", key),
                  "t_mean_velocity.csv");
        EXPECT_EQ(opencal::observers::naming::tagged_path("perf.csv", key), "perf.csv");
    }

    /// 分解运行的单块：只多出 rank，块号不进入名字。
    TEST(OutputNaming, DistributedSingleBlockAddsRankOnly)
    {
        const PieceKey key{2, 0, /*distributed=*/true, /*multi_block=*/false};
        EXPECT_EQ(opencal::observers::naming::piece_stem("field", 5, 4, key), "field_step_0005_r2");
        EXPECT_EQ(opencal::observers::naming::tagged_path("perf.csv", key), "perf_r2.csv");
    }

    /// 同一 rank 的多个块必须得到不同名字；rank 与块号都不冲突时才允许重名。
    TEST(OutputNaming, SameRankMultipleBlocksGetDistinctNames)
    {
        const PieceKey block3{0, 3, /*distributed=*/true, /*multi_block=*/true};
        const PieceKey block4{0, 4, /*distributed=*/true, /*multi_block=*/true};
        EXPECT_EQ(opencal::observers::naming::piece_stem("field", 12, 5, block3),
                  "field_step_00012_r0_b3");
        EXPECT_EQ(opencal::observers::naming::piece_stem("field", 12, 5, block4),
                  "field_step_00012_r0_b4");
        EXPECT_NE(opencal::observers::naming::tagged_path("t_mean_velocity.csv", block3),
                  opencal::observers::naming::tagged_path("t_mean_velocity.csv", block4));
    }

    /// 空块与有节点的块只差拓扑尺寸，命名结论必须一样。
    TEST(OutputNaming, EmptyBlockDoesNotChangeNames)
    {
        opencal::SimulationAssembly sim;
        sim.blocks.resize(1);
        sim.mpi_blocks.push_back(MpiBlockInfo{BlockDomain(2, 4, 4, 1, 0, 0, 0), 0});
        sim.mpi_blocks.push_back(MpiBlockInfo{BlockDomain(5, 4, 4, 1, 0, 0, 0), 0});
        ASSERT_TRUE(opencal::observers::naming::multi_block_output(sim));

        const std::string with_nodes =
            opencal::observers::naming::piece_stem("field", 1, 3, PieceKey{0, 5, true, true});

        // 把第二个块换成没有自有区节点的空块：块列表与归属未变，名字不能变。
        sim.mpi_blocks[1].block = BlockDomain(sim.mpi_blocks[1].block_id(), 2, 2, 1, 1, 0, 0);
        EXPECT_EQ(sim.mpi_blocks[1].block.num_inner_nodes(), 0u);
        EXPECT_TRUE(opencal::observers::naming::multi_block_output(sim));
        EXPECT_EQ(opencal::observers::naming::piece_stem("field", 1, 3, PieceKey{0, 5, true, true}),
                  with_nodes);
    }

    /// 单块运行不因分解结束而丢掉 rank：同一进程里多块时块号必须出现。
    TEST(OutputNaming, LocalBlocksAloneForceBlockSuffix)
    {
        opencal::SimulationAssembly sim;
        sim.blocks.resize(2);
        EXPECT_TRUE(opencal::observers::naming::multi_block_output(sim));
    }

    /// 目录名里的点不是扩展名：后缀必须插在文件名上。
    TEST(OutputNaming, RankSuffixIgnoresDotsInDirectoryNames)
    {
        const PieceKey key{1, 0, true, false};
        EXPECT_EQ(opencal::observers::naming::tagged_path("res.v2/perf.csv", key),
                  "res.v2/perf_r1.csv");
        EXPECT_EQ(opencal::observers::naming::tagged_path("perf", key), "perf_r1");
    }

    /// 性能日志每 rank 一份：两个 rank 的文件名必须不同，串行运行保持原名。
    TEST(OutputNaming, PerformanceFileIsUniquePerRank)
    {
        const auto name0 =
            opencal::observers::naming::tagged_path("perf.csv", PieceKey{0, 0, true, false});
        const auto name1 =
            opencal::observers::naming::tagged_path("perf.csv", PieceKey{1, 0, true, false});
        EXPECT_EQ(name0, "perf_r0.csv");
        EXPECT_EQ(name1, "perf_r1.csv");
        EXPECT_NE(name0, name1);
    }

    /// 复合网格的混合层输出（时间平均场）沿用块后缀，单层快照则按层各自判定：
    /// 两层共享块号，只有混合通道必须带后缀避免覆盖。
    TEST(OutputNaming, CompositeOutputUsesBlockSuffixOnlyForMixedChannels)
    {
        opencal::SimulationAssembly sim;
        sim.blocks.resize(1);
        sim.blocks[0].nx = 4;
        sim.blocks[0].ny = 4;
        sim.blocks[0].nz = 1;
        EXPECT_FALSE(opencal::observers::naming::multi_block_output(sim));
        EXPECT_FALSE(opencal::observers::naming::level_multi_block(sim));

        sim.fine_level = std::make_shared<opencal::SimulationAssembly>();
        sim.fine_level->blocks.resize(1);
        sim.fine_level->blocks[0].nx = 4;
        sim.fine_level->blocks[0].ny = 4;
        sim.fine_level->blocks[0].nz = 1;
        EXPECT_TRUE(opencal::observers::naming::multi_block_output(sim));
        EXPECT_FALSE(opencal::observers::naming::level_multi_block(sim));
        EXPECT_FALSE(opencal::observers::naming::level_multi_block(*sim.fine_level));
    }

    /// 串行运行保持原名：同一条 configure_impl 路径在无 MPI 时不加后缀。
    TEST(OutputNaming, PerformanceObserverKeepsPlainNameWhenSerial)
    {
        opencal::SimulationAssembly sim;
        sim.blocks.resize(1);
        sim.blocks[0].nx = 2;
        sim.blocks[0].ny = 2;
        sim.blocks[0].nz = 1;

        opencal::Config run_config;
        opencal::preprocessing::PreprocessingResult prep;
        opencal::pipeline::Driver driver;
        opencal::observers::EmptyObservationServices services;
        opencal::pipeline::ObserverFactoryArgs args{cfg::View{nullptr},
                                                    10,
                                                    std::string("perf.csv"),
                                                    std::string("out"),
                                                    sim,
                                                    run_config,
                                                    prep,
                                                    driver,
                                                    services};

        opencal::observers::PerformanceObserver observer;
        observer.configure_impl(args);

        EXPECT_EQ(observer.output_path(), "perf.csv");
        EXPECT_EQ(observer.counted_nodes(), 4u);
    }

    /// 吞吐分母只统计自有区：halo 是相邻块的副本，计入会把其他 rank 的格子算到
    /// 本进程头上，也会让 MLUPS 随分解方式漂移。
    TEST(OutputNaming, ThroughputDenominatorCountsOwnedNodesOnly)
    {
        opencal::SimulationAssembly sim;
        sim.blocks.resize(2);
        for (std::size_t i = 0; i < sim.blocks.size(); ++i)
        {
            sim.blocks[i].distributed = true;
            // nx=6 且 x 向 halo=1：自有区 4 个，y 向 4 个。块尺寸与 domain() 保持
            // 一致，避免 num_nodes() 与自有区节点数讲两个故事。
            sim.blocks[i].info.block = BlockDomain(static_cast<Index>(i), 6, 4, 1, 1, 0, 0);
            sim.blocks[i].nx = 6;
            sim.blocks[i].ny = 4;
            sim.blocks[i].nz = 1;
            EXPECT_EQ(sim.blocks[i].num_nodes(), 24u);
            EXPECT_EQ(sim.blocks[i].domain().num_inner_nodes(), 16u);
        }
        EXPECT_EQ(opencal::observers::SamplingView().owning_node_count(sim), 32u);

        // 静态加密的细层块也被推进：分母必须把细层自有区计入，否则复合网格
        // 的 MLUPS 被高估。
        sim.fine_level = std::make_shared<opencal::SimulationAssembly>();
        sim.fine_level->blocks.resize(1);
        sim.fine_level->blocks[0].distributed = true;
        sim.fine_level->blocks[0].info.block = BlockDomain(0, 8, 4, 1, 1, 0, 0);
        sim.fine_level->blocks[0].nx = 8;
        sim.fine_level->blocks[0].ny = 4;
        sim.fine_level->blocks[0].nz = 1;
        EXPECT_EQ(sim.fine_level->blocks[0].domain().num_inner_nodes(), 24u);
        EXPECT_EQ(opencal::observers::SamplingView().owning_node_count(sim), 56u);
    }
} // namespace
