add_executable(opencal_tests
    dummy_test.cpp
    test_indexing.cpp
    test_neighbor_index.cpp
    test_index_lists.cpp
    test_moment_transform.cpp
    test_cavity_2d.cpp
    communication/test_domain_decomposer.cpp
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
gtest_discover_tests(opencal_tests)
