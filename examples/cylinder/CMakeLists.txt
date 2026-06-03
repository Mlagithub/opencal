add_executable(cylinder lbm_solver.cpp)
target_link_libraries(cylinder PRIVATE OpenCAL++)
set_target_properties(cylinder PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_custom_command(TARGET cylinder POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${CMAKE_CURRENT_SOURCE_DIR}/config.yaml"
    "$<TARGET_FILE_DIR:cylinder>/cylinder.yaml"
)
