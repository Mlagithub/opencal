add_executable(opencal_tests
    dummy_test.cpp
    test_index_lists.cpp
    test_moment_transform.cpp
    test_block.cpp
    test_storage_precision.cpp
    test_step_schedule.cpp
    test_driver_observer_gating.cpp
    test_model_definition.cpp
    test_moment_scheme.cpp
    test_scheme_factory.cpp
    test_moment_halo_pack.cpp
    test_moment_io.cpp
    test_moment_boundary_groups.cpp
    test_halo_codec.cpp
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
    test_moment_boundaries.cpp
    test_moment_pressure_outlet.cpp
    test_moment_block_assembly.cpp
    test_domain_geometry.cpp
    test_domain_scalability.cpp
    test_face_direction.cpp
    test_moment_config_validation.cpp
    test_moment_sgs_assembly.cpp
    test_moment_les.cpp
    test_grid_validation.cpp
    test_moment_gpu_parity.cpp
    test_geometry_builder.cpp
    test_pdf_collision_operator.cpp
    test_boundary_condition.cpp
    test_wall_periodic_neighbour.cpp
    test_initial_conditions.cpp
    test_convergence_monitor.cpp
    communication/test_domain_decomposer.cpp
    communication/test_global_reduce.cpp
    communication/test_halo_tag_codec.cpp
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

if(OPENCAL_ENABLE_CUDA)
    target_link_libraries(opencal_tests
        PRIVATE
            OpenCAL_Cuda
            gtest_main
    )
else()
    target_link_libraries(opencal_tests
        PRIVATE
            OpenCAL++
            gtest_main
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
                "MpiRealTwo.*")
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
else()
    message(STATUS "Python 3 not found; skipping the optional geometry layer dependency gate")
endif()
