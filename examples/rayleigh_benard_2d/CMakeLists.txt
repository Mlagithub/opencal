add_executable(rayleigh_benard_2d lbm_solver.cpp)
target_link_libraries(rayleigh_benard_2d PRIVATE OpenCAL++)
set_target_properties(rayleigh_benard_2d PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_custom_command(TARGET rayleigh_benard_2d POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${CMAKE_CURRENT_SOURCE_DIR}/config.yaml"
    "$<TARGET_FILE_DIR:rayleigh_benard_2d>/rayleigh_benard_2d.yaml"
)
