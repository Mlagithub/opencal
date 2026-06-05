add_executable(dam_break_2d lbm_solver.cpp)
target_link_libraries(dam_break_2d PRIVATE OpenCAL++)
set_target_properties(dam_break_2d PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_custom_command(TARGET dam_break_2d POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${CMAKE_CURRENT_SOURCE_DIR}/config.yaml"
    "$<TARGET_FILE_DIR:dam_break_2d>/dam_break_2d.yaml"
)
