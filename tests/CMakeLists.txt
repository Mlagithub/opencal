add_executable(opencal_tests
    dummy_test.cpp
    test_indexing.cpp
    test_neighbor_index.cpp
    test_index_lists.cpp
    test_moment_transform.cpp
    communication/test_domain_decomposer.cpp
)

target_link_libraries(opencal_tests
    PRIVATE
        OpenCAL++
        gtest_main
)

include(GoogleTest)
gtest_discover_tests(opencal_tests)
