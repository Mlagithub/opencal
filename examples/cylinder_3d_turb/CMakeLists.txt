add_executable(cylinder_3d_turb main.cpp)

# Link against the main OpenCAL++ library
target_link_libraries(cylinder_3d_turb PRIVATE OpenCAL++)

# Define macro to enable hot path assertions
target_compile_definitions(cylinder_3d_turb PRIVATE OPENCAL_ENABLE_HOT_ASSERTIONS)

# Copy the configuration file to the build directory next to the executable
add_custom_command(TARGET cylinder_3d_turb POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${CMAKE_CURRENT_SOURCE_DIR}/config.yaml"
    "$<TARGET_FILE_DIR:cylinder_3d_turb>/cylinder_3d_turb.yaml"
)
