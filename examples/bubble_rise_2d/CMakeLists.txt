add_executable(bubble_rise_2d lbm_solver.cpp)
target_link_libraries(bubble_rise_2d PRIVATE OpenCAL++)
set_target_properties(bubble_rise_2d PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_custom_command(TARGET bubble_rise_2d POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${CMAKE_CURRENT_SOURCE_DIR}/config.yaml"
    "$<TARGET_FILE_DIR:bubble_rise_2d>/bubble_rise_2d.yaml"
)
