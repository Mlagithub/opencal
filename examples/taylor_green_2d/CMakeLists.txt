add_executable(taylor_green_2d lbm_solver.cpp)
target_link_libraries(taylor_green_2d PRIVATE OpenCAL++)
target_compile_definitions(taylor_green_2d PRIVATE OPENCAL_ENABLE_HOT_ASSERTIONS)
add_custom_command(TARGET taylor_green_2d POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${CMAKE_CURRENT_SOURCE_DIR}/config.yaml"
    "$<TARGET_FILE_DIR:taylor_green_2d>/taylor_green.yaml"
)
