add_executable(opencal_tests
    dummy_test.cpp
    test_index_lists.cpp
    test_moment_transform.cpp
    test_block.cpp
    test_storage_precision.cpp
    test_step_schedule.cpp
    test_run_status.cpp
    test_driver_observer_gating.cpp
    test_model_definition.cpp
    test_install_headers.cpp
    test_moment_scheme.cpp
    test_scheme_factory.cpp
    test_channel_registry.cpp
    test_coupling_dag.cpp
    test_material_property.cpp
    test_moment_halo_pack.cpp
    test_moment_io.cpp
    test_moment_boundary_groups.cpp
    test_halo_codec.cpp
    test_gpu_halo_exchange.cpp
    test_gpu_fused_aa.cpp
    test_gpu_shan_chen.cpp
    test_checkpoint_codec.cpp
    test_export_sink.cpp
    test_async_export.cpp
    test_csv_format.cpp
    test_force_snapshot.cpp
    test_output_naming.cpp
    test_observer_sampling.cpp
    test_output_baseline.cpp
    test_observer_audit.cpp
    test_link_patch_consistency.cpp
    test_moment_collision.cpp
    test_core_moment_state.cpp
    test_cut_link_index.cpp
    test_force_accumulator.cpp
    test_moment_kernel.cpp
    test_grid_transfer_operator.cpp
    test_refinement_config.cpp
    test_level_hierarchy.cpp
    test_moment_boundaries.cpp
    test_moment_pressure_outlet.cpp
    test_moment_block_assembly.cpp
    test_domain_geometry.cpp
    test_ibm_fsi.cpp
    test_octree_forest.cpp
    test_regrid_pipeline.cpp
    test_preprocessing_blocks.cpp
    test_mpi_failure_propagation.cpp
    test_cut_link_plan.cpp
    test_domain_scalability.cpp
    test_face_direction.cpp
    test_moment_config_validation.cpp
    test_moment_sgs_assembly.cpp
    test_moment_les.cpp
    test_grid_validation.cpp
    test_moment_gpu_parity.cpp
    test_geometry_builder.cpp
    test_config_schema.cpp
    test_pdf_collision_operator.cpp
    test_pdf_stability.cpp
    test_pdf_single_buffer_pipeline.cpp
    test_state_layer_conformance.cpp
    test_boundary_condition.cpp
    test_boundary_spec.cpp
    test_wall_periodic_neighbour.cpp
    test_initial_conditions.cpp
    test_thermal_convection.cpp
    test_convergence_monitor.cpp
    communication/test_domain_decomposer.cpp
    communication/test_global_reduce.cpp
    communication/test_halo_tag_codec.cpp
    communication/test_block_halo_plan.cpp
    communication/test_halo_message_stats.cpp
    communication/test_moment_mpi_halo.cpp
    dynamics/capability_table_test.cpp
    dynamics/capability_matrix_test.cpp
    dynamics/physics_config_test.cpp
    dynamics/isothermal_physics_config_test.cpp
    dynamics/rules_bgk_test.cpp
    dynamics/rules_central_moment_test.cpp
    dynamics/rules_cumulant_test.cpp
    dynamics/force_rule_test.cpp
    dynamics/force_momentum_test.cpp
    dynamics/trt_viscosity_test.cpp
    dynamics/trt_equivalence_test.cpp
    dynamics/cross_representation_bgk_test.cpp
    dynamics/cross_representation_rules_test.cpp
    dynamics/stage3_acceptance_test.cpp
    dynamics/relaxation_kernel_equivalence_test.cpp
    dynamics/thermal_kernel_test.cpp
)

# 测试翻译单元的大部分编译时间花在重复解析同一批公共头上；预编译项目对外总头、
# 总头未覆盖到的公共几何/动力学头以及 gtest，让每个测试源文件只承担自身测试
# 代码的编译。该目标只含 CXX 源文件，CUDA 构建下的 .cu 不在其中。
# gtest 必须排在最后：assertor.h 也定义了同名的三参数 ASSERT_EQ/ASSERT_NE 等宏，
# 让 gtest 的定义最终生效，测试源文件里的断言才按 gtest 语义展开。
target_precompile_headers(opencal_tests PRIVATE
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

# 这些测试先包含项目头（assertor 定义了同名 ASSERT_* 宏），再 #undef 并重新
# 包含 gtest.h 取得 gtest 版断言；预编译头已包含过 gtest.h，重复包含会因
# 头文件守卫变成空操作，断言宏会丢失，因此这些源文件跳过预编译头。
set_source_files_properties(
    test_domain_geometry.cpp
    test_ibm_fsi.cpp
    test_octree_forest.cpp
    test_regrid_pipeline.cpp
    test_preprocessing_blocks.cpp
    test_cut_link_plan.cpp
    test_domain_scalability.cpp
    test_grid_validation.cpp
    communication/test_domain_decomposer.cpp
    communication/test_halo_tag_codec.cpp
    communication/test_block_halo_plan.cpp
    communication/test_halo_message_stats.cpp
    communication/test_moment_mpi_halo.cpp
    PROPERTIES SKIP_PRECOMPILE_HEADERS ON
)

if(OPENCAL_ENABLE_CUDA)
    target_link_libraries(opencal_tests
        PRIVATE
            OpenCAL_Cuda
            gtest_main
            yaml-cpp
    )
else()
    target_link_libraries(opencal_tests
        PRIVATE
            OpenCAL++
            gtest_main
            yaml-cpp
    )
endif()

# 集成测试需要知道项目根目录以查找 YAML 配置文件
target_compile_definitions(opencal_tests
    PRIVATE
        OPENCAL_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

include(GoogleTest)
# 单个 gtest 用例的上界：异步/组屏障用例里死锁时按失败退出，而不是把 CI 挂死。
gtest_discover_tests(opencal_tests PROPERTIES TIMEOUT 120)

# 真实多进程 MPI 用例：单进程 ctest 下这些用例自身 GTEST_SKIP，只有通过
# mpiexec 启动时才执行跨 rank 对称失败与集合归约断言。超时属性防止某 rank
# 提前退出时其余 rank 卡在集合通信上把 CI 挂死。
if(OPENCAL_ENABLE_MPI)
    if(NOT MPIEXEC_EXECUTABLE)
        find_program(MPIEXEC_EXECUTABLE NAMES mpiexec mpirun)
    endif()
    if(MPIEXEC_EXECUTABLE)
        foreach(mpi_case
                "GlobalReduce.*"
                "MpiSymmetry.*"
                "MpiRealTwo.*"
                "MpiStability.*"
                "MpiAmr.*"
                "MpiGpuShanChen.*")
            string(REPLACE "*" "" mpi_case_name "${mpi_case}")
            string(REPLACE "." "_" mpi_case_name "${mpi_case_name}")
            add_test(
                NAME MpiLaunch.${mpi_case_name}
                COMMAND ${MPIEXEC_EXECUTABLE} -n 2
                        $<TARGET_FILE:opencal_tests>
                        --gtest_filter=${mpi_case}
                        --gtest_color=no)
            set_tests_properties(MpiLaunch.${mpi_case_name}
                PROPERTIES TIMEOUT 120 PROCESSORS 2)
        endforeach()
        add_test(
            NAME MpiLaunch.MpiRealFour
            COMMAND ${MPIEXEC_EXECUTABLE} -n 4
                    $<TARGET_FILE:opencal_tests>
                    --gtest_filter=MpiRealFour.*
                    --gtest_color=no)
        set_tests_properties(MpiLaunch.MpiRealFour
            PROPERTIES TIMEOUT 120 PROCESSORS 4)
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
    if(OPENCAL_ENABLE_MPI AND MPIEXEC_EXECUTABLE)
        add_test(
            NAME CutLinkGeometryParity
            COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_SOURCE_DIR}/tests/verify_cut_link_parity.py
                    $<TARGET_FILE:opencal_examples>
                    ${MPIEXEC_EXECUTABLE})
        set_tests_properties(CutLinkGeometryParity
            PROPERTIES TIMEOUT 300)
        add_test(
            NAME MpiFailurePropagation
            COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_SOURCE_DIR}/tests/verify_mpi_failure_propagation.py
                    $<TARGET_FILE:opencal_tests>
                    ${MPIEXEC_EXECUTABLE})
        set_tests_properties(MpiFailurePropagation
            PROPERTIES TIMEOUT 120)
    endif()
else()
    message(STATUS "Python 3 not found; skipping the optional geometry layer dependency gate")
endif()
