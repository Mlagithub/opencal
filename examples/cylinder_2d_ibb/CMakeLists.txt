add_executable(cylinder_2d_ibb lbm_solver.cpp)
target_link_libraries(cylinder_2d_ibb PRIVATE OpenCAL++)
target_compile_definitions(cylinder_2d_ibb PRIVATE OPENCAL_ENABLE_HOT_ASSERTIONS)
add_custom_command(TARGET cylinder_2d_ibb POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${CMAKE_CURRENT_SOURCE_DIR}/config.yaml"
    "$<TARGET_FILE_DIR:cylinder_2d_ibb>/cylinder_ibb.yaml"
)
