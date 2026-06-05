add_executable(dam_break_2d main.cpp)

# Link against the main OpenCAL++ library
target_link_libraries(dam_break_2d PRIVATE OpenCAL++)

# Define macro to enable hot path assertions
target_compile_definitions(dam_break_2d PRIVATE OPENCAL_ENABLE_HOT_ASSERTIONS)

# Copy the configuration file to the build directory next to the executable
add_custom_command(TARGET dam_break_2d POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${CMAKE_CURRENT_SOURCE_DIR}/config.yaml"
    "$<TARGET_FILE_DIR:dam_break_2d>/dam_break_2d.yaml"
)
