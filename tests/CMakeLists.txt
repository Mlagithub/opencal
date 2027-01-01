include(GoogleTest)

# PCH 顺序固定：项目头在前，gtest 最后，确保 assertor 的 ASSERT_* 宏被 gtest
# 的同名宏覆盖。所有测试目标都走同一份 PCH，不再有按文件跳过 PCH 的例外。
set(OPENCAL_TEST_PCH
    <OpenCAL/OpenCAL.hpp>
    <OpenCAL/domain/block_id.hpp>
    <OpenCAL/domain/block_transform.hpp>
    <OpenCAL/domain/block_geometry.hpp>
    <OpenCAL/domain/grid_geometry.hpp>
    <OpenCAL/domain/decomposition_topology.hpp>
    <OpenCAL/domain/any_field_view.hpp>
    <OpenCAL/domain/macro_field_view.hpp>
    <OpenCAL/domain/grid_classifier.hpp>
    <OpenCAL/dynamics/relaxation/moment_relaxation_kernel.hpp>
    <OpenCAL/dynamics/rules/bgk_rule.hpp>
    <OpenCAL/dynamics/moment_collision_operator.hpp>
    <OpenCAL/pipeline/moment/moment_block_projector.hpp>
    <gtest/gtest.h>
)

function(opencal_add_test_target target label)
    cmake_parse_arguments(ARG "CUDA_ONLY;EXCLUDE_FROM_ALL" "TEST_FILTER" "SOURCES" ${ARGN})
    if(ARG_CUDA_ONLY AND NOT OPENCAL_ENABLE_CUDA)
        return()
    endif()
    add_executable(${target} ${ARG_SOURCES})
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/support)
    target_compile_definitions(${target} PRIVATE OPENCAL_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    if(OPENCAL_ENABLE_CUDA)
        target_link_libraries(${target} PRIVATE OpenCAL_Cuda gtest_main yaml-cpp)
    else()
        target_link_libraries(${target} PRIVATE OpenCAL++ gtest_main yaml-cpp)
    endif()
    if(MSVC)
        # 测试代码只需要验证行为，不参与发布性能；/O1 显著缩短模板密集测试的编译
        # 时间（验收指标：unit 目标全量编译 CPU 秒 <= 700），同时保留基本优化以
        # 使断言与辅助计算足够快。库本身仍按 Release /O2 编译。
        target_compile_options(${target} PRIVATE /O1)
    endif()
    target_precompile_headers(${target} PRIVATE ${OPENCAL_TEST_PCH})
    if(ARG_EXCLUDE_FROM_ALL)
        set_target_properties(${target} PROPERTIES EXCLUDE_FROM_ALL TRUE)
    else()
        if(ARG_TEST_FILTER)
            gtest_discover_tests(${target} TEST_FILTER "${ARG_TEST_FILTER}"
                                 PROPERTIES TIMEOUT 120 LABELS "${label}")
        else()
            gtest_discover_tests(${target} PROPERTIES TIMEOUT 120 LABELS "${label}")
        endif()
    endif()
endfunction()

# 细粒度单测：无完整 Simulation、无真实 MPI 通信的组件级测试。
opencal_add_test_target(opencal_tests_unit unit
    SOURCES
    unit/boundaries/test_boundary_condition.cpp
    unit/boundaries/test_boundary_spec.cpp
    unit/boundaries/test_moment_boundaries.cpp
    unit/boundaries/test_moment_boundary_groups.cpp
    unit/boundaries/test_wall_periodic_neighbour.cpp
    unit/communication/test_block_halo_plan.cpp
    unit/communication/test_domain_decomposer.cpp
    unit/communication/test_global_reduce.cpp
    unit/communication/test_halo_message_stats.cpp
    unit/communication/test_halo_tag_codec.cpp
    unit/core/test_compile_time_contracts.cpp
    unit/core/test_face_direction.cpp
    unit/core/test_index_lists.cpp
    unit/core/test_moment_storage.cpp
    unit/core/test_storage_precision.cpp
    unit/domain/test_block.cpp
    unit/domain/test_cut_link_index.cpp
    unit/domain/test_cut_link_plan.cpp
    unit/domain/test_domain_geometry.cpp
    unit/domain/test_domain_scalability.cpp
    unit/domain/test_force_accumulator.cpp
    unit/domain/test_force_snapshot.cpp
    unit/domain/test_geometry_builder.cpp
    unit/domain/test_grid_validation.cpp
    unit/domain/test_initial_conditions.cpp
    unit/domain/test_link_patch_consistency.cpp
    unit/domain/test_octree_forest.cpp
    unit/domain/test_preprocessing_blocks.cpp
    unit/dynamics/test_capability_matrix.cpp
    unit/dynamics/test_capability_table.cpp
    unit/dynamics/test_cross_representation_bgk.cpp
    unit/dynamics/test_cross_representation_rules.cpp
    unit/dynamics/test_force_momentum.cpp
    unit/dynamics/test_force_rule.cpp
    unit/dynamics/test_isothermal_physics_config.cpp
    unit/dynamics/test_material_property.cpp
    unit/dynamics/test_model_definition.cpp
    unit/dynamics/test_moment_collision.cpp
    unit/dynamics/test_moment_kernel.cpp
    unit/dynamics/test_moment_les.cpp
    unit/dynamics/test_moment_transform.cpp
    unit/dynamics/test_physics_config.cpp
    unit/dynamics/test_relaxation_kernel_equivalence.cpp
    unit/dynamics/test_rules_bgk.cpp
    unit/dynamics/test_rules_central_moment.cpp
    unit/dynamics/test_rules_cumulant.cpp
    unit/dynamics/test_stage3_acceptance.cpp
    unit/dynamics/test_thermal_kernel.cpp
    unit/dynamics/test_trt_equivalence.cpp
    unit/io/test_async_export.cpp
    unit/io/test_checkpoint_moment_legacy.cpp
    unit/io/test_checkpoint_pdf_formats.cpp
    unit/io/test_checkpoint_snapshot_lifecycle.cpp
    unit/io/test_checkpoint_snapshot_validation.cpp
    unit/io/test_csv_format.cpp
    unit/io/test_export_sink.cpp
    unit/io/test_halo_codec.cpp
    unit/io/test_moment_io.cpp
    unit/io/test_output_baseline.cpp
    unit/io/test_output_naming_serial.cpp
    unit/io/test_output_naming_snapshot_a.cpp
    unit/io/test_output_naming_snapshot_b.cpp
    unit/observers/test_convergence_monitor.cpp
    unit/observers/test_cutting_plane_flow_rate.cpp
    unit/observers/test_driver_observer_gating.cpp
    unit/observers/test_macro_observation_services.cpp
    unit/observers/test_observer_probe_geometry.cpp
    unit/observers/test_sampling_targets.cpp
    unit/observers/test_time_averaged_field.cpp
    unit/pipeline/test_channel_registry.cpp
    unit/pipeline/test_config_schema.cpp
    unit/pipeline/test_coupling_dag.cpp
    unit/pipeline/test_grid_transfer_operator.cpp
    unit/pipeline/test_moment_block_assembly.cpp
    unit/pipeline/test_moment_halo_pack.cpp
    unit/pipeline/test_moment_scheme.cpp
    unit/pipeline/test_pdf_collision_operator.cpp
    unit/pipeline/test_pdf_single_buffer_pipeline.cpp
    unit/pipeline/test_pdf_stability.cpp
    unit/pipeline/test_scheme_factory.cpp
    unit/pipeline/test_state_layer_conformance.cpp
    unit/pipeline/test_step_schedule.cpp
    unit/repo/test_install_headers.cpp
    TEST_FILTER "-GlobalReduce.PackedSumCrossesRanks:GlobalReduce.PackedMaxCrossesRanks:GlobalReduce.PackedSumIsIndependentOfValueCount:MpiStability.NonCheckStepFailureWaitsForCollectiveCheck:MpiStability.IntervalAtMostOneReducesEveryStep:MpiStability.RestoreClearsPendingErrorMask:MpiStability.FlushPendingFailureReportsStabilityFailure:MpiStability.RestoreResetsCheckCadence"
)


# 装配级集成测试：通过 Simulation::init / Driver 运行完整算例。
opencal_add_test_target(opencal_tests_simulation simulation
    SOURCES
    integration/ibm/test_ibm_fsi.cpp
    integration/observers/test_observer_audit.cpp
    integration/simulation/test_level_hierarchy.cpp
    integration/simulation/test_moment_config_validation.cpp
    integration/simulation/test_moment_pressure_outlet.cpp
    integration/simulation/test_moment_sgs_assembly.cpp
    integration/simulation/test_refinement_config.cpp
    integration/simulation/test_regrid_pipeline.cpp
    integration/simulation/test_run_status.cpp
    integration/simulation/test_thermal_convection.cpp
    TEST_FILTER "-MpiAmr.TwoLevelMultiRankMatchesLocalReference:MpiAmr.PartialRefinementMatchesLocalReference:MpiAmr.PartialRefinementMatchesSingleBlock:MpiAmr.InterfaceBufferScalesWithInterfaceArea:MpiRealFour.ThermalConvectionBuoyancyActiveAcrossBlocks:MpiRealFour.ThermalConvectionMomentBuoyancyActiveAcrossBlocks"
)


# MPI 测试：同时包含单进程可跑的 halo/编解码断言与需要 mpiexec 的跨 rank 套件。
opencal_add_test_target(opencal_tests_mpi mpi
    SOURCES
    mpi/test_moment_halo_device.cpp
    mpi/test_moment_halo_device_accessor.cpp
    mpi/test_moment_halo_exchange_lifecycle.cpp
    mpi/test_moment_halo_local.cpp
    mpi/test_moment_halo_plan.cpp
    mpi/test_moment_mpi_real_exchange.cpp
    mpi/test_moment_mpi_symmetry.cpp
    mpi/test_mpi_failure_propagation.cpp
    mpi/test_rank_output_contracts.cpp
    TEST_FILTER "-MpiSymmetry.HaloInitRejectsAsymmetricLayoutOnEveryRank:MpiSymmetry.HaloInitRejectsAsymmetricBoundaryAndTagFailuresOnEveryRank:MpiSymmetry.HaloKeyDigestMismatchFailsOnEveryRank:MpiSymmetry.HaloExchangeInitFailureAgreesAcrossRanks:MpiRealTwo.MomentPeriodicCrossRankAndLocalCopy:MpiRealTwo.PdfD2Q9CrossRank:MpiRealTwo.PdfD3Q19CrossRankAndLocalCopy:MpiRealFour.MomentPeriodicCorners:MpiRealFour.PdfD3Q19PeriodicCorners:MpiFailurePropagation.RankThrowsInStepAbortsJob:MpiRootOutput.*"
)


# GPU 测试仅在 CUDA 构建中存在，CPU 构建不再生成靠运行时 GTEST_SKIP 的占位用例。
opencal_add_test_target(opencal_tests_gpu gpu CUDA_ONLY
    SOURCES
    gpu/test_gpu_fused_aa.cpp
    gpu/test_gpu_halo_exchange.cpp
    gpu/test_gpu_shan_chen.cpp
    gpu/test_moment_gpu_parity.cpp
    TEST_FILTER "-MpiGpuShanChen.TwoRankDropletMatchesCpuReference"
)


# 性能基准只手动运行，不注册到 ctest，也不设通过/失败判据。
if(OPENCAL_ENABLE_CUDA)
    add_executable(opencal_benchmarks EXCLUDE_FROM_ALL
        benchmarks/throughput_baseline.cpp
        benchmarks/fused_aa_benchmark.cpp
    )
    target_include_directories(opencal_benchmarks PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/support)
    target_compile_definitions(opencal_benchmarks PRIVATE OPENCAL_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    target_link_libraries(opencal_benchmarks PRIVATE OpenCAL_Cuda gtest_main yaml-cpp)
endif()

# 真实多进程 MPI 用例：单进程 ctest 下这些用例自身 GTEST_SKIP，只有通过
# mpiexec 启动时才执行跨 rank 对称失败与集合归约断言。
if(OPENCAL_ENABLE_MPI)
    if(NOT MPIEXEC_EXECUTABLE)
        find_program(MPIEXEC_EXECUTABLE NAMES mpiexec mpirun)
    endif()
    if(MPIEXEC_EXECUTABLE)
        function(opencal_add_mpi_launch test_name target ranks filter)
            add_test(
                NAME ${test_name}
                COMMAND ${MPIEXEC_EXECUTABLE} -n ${ranks}
                        $<TARGET_FILE:${target}>
                        --gtest_filter=${filter}
                        --gtest_color=no)
            set_tests_properties(${test_name}
                PROPERTIES TIMEOUT 120 PROCESSORS ${ranks} LABELS mpi)
        endfunction()
        opencal_add_mpi_launch(MpiLaunch.unit_global_reduce opencal_tests_unit 2 "GlobalReduce.*")
        opencal_add_mpi_launch(MpiLaunch.unit_stability opencal_tests_unit 2 "MpiStability.*")
        opencal_add_mpi_launch(MpiLaunch.mpi_symmetry opencal_tests_mpi 2 "MpiSymmetry.*")
        opencal_add_mpi_launch(MpiLaunch.mpi_real_two opencal_tests_mpi 2 "MpiRealTwo.*")
        opencal_add_mpi_launch(MpiLaunch.mpi_real_four opencal_tests_mpi 4 "MpiRealFour.*")
        opencal_add_mpi_launch(MpiLaunch.mpi_root_output opencal_tests_mpi 2 "MpiRootOutput.*")
        opencal_add_mpi_launch(MpiLaunch.simulation_amr opencal_tests_simulation 2 "MpiAmr.*")
        opencal_add_mpi_launch(MpiLaunch.simulation_real_four opencal_tests_simulation 4 "MpiRealFour.*")
        if(TARGET opencal_tests_gpu)
            opencal_add_mpi_launch(MpiLaunch.gpu_shan_chen opencal_tests_gpu 2 "MpiGpuShanChen.*")
        endif()
    endif()
endif()

find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(
        NAME GeometryLayerDependencies
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tools/check_layer_dependencies.py)
    add_test(
        NAME ConfigPathGate
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tools/check_config_paths.py)
    add_test(
        NAME RepresentationBranchGate
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tools/check_representation_branches.py)
    add_test(
        NAME TestQualityGate
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tools/check_test_quality.py)
    if(OPENCAL_ENABLE_MPI AND MPIEXEC_EXECUTABLE)
        add_test(
            NAME CutLinkGeometryParity
            COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_SOURCE_DIR}/tests/verify_cut_link_parity.py
                    $<TARGET_FILE:opencal_examples>
                    ${MPIEXEC_EXECUTABLE})
        set_tests_properties(CutLinkGeometryParity
            PROPERTIES TIMEOUT 300 LABELS mpi)
        add_test(
            NAME MpiFailurePropagation
            COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_SOURCE_DIR}/tests/verify_mpi_failure_propagation.py
                    $<TARGET_FILE:opencal_tests_mpi>
                    ${MPIEXEC_EXECUTABLE})
        set_tests_properties(MpiFailurePropagation
            PROPERTIES TIMEOUT 120 LABELS mpi)
    endif()
else()
    message(STATUS "Python 3 not found; skipping the optional geometry layer dependency gate")
endif()
