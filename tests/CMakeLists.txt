add_executable(dummy_test 
    dummy_test.cpp
    test_coordinate.cpp
    test_domain.cpp
    test_substate.cpp
    test_neighborhood.cpp
    test_active_cells.cpp
    test_model.cpp
    test_executor.cpp
    test_simulation.cpp
    test_omp_executor.cpp
    test_continuous.cpp
)

target_link_libraries(dummy_test
    PRIVATE
        OpenCAL++
        GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(dummy_test)
