add_executable(cylinder_3d_turb lbm_solver.cpp)
target_link_libraries(cylinder_3d_turb PRIVATE OpenCAL++)
set_target_properties(cylinder_3d_turb PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_custom_command(TARGET cylinder_3d_turb POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${CMAKE_CURRENT_SOURCE_DIR}/config.yaml"
    "$<TARGET_FILE_DIR:cylinder_3d_turb>/cylinder_3d_turb.yaml"
)
