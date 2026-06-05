add_executable(cylinder_2d_ibb main.cpp)

# Link against the main OpenCAL++ library
target_link_libraries(cylinder_2d_ibb PRIVATE OpenCAL++)

# Define macro to enable hot path assertions
target_compile_definitions(cylinder_2d_ibb PRIVATE OPENCAL_ENABLE_HOT_ASSERTIONS)

# Copy the configuration file to the build directory next to the executable
add_custom_command(TARGET cylinder_2d_ibb POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${CMAKE_CURRENT_SOURCE_DIR}/config.yaml"
    "$<TARGET_FILE_DIR:cylinder_2d_ibb>/cylinder_2d_ibb.yaml"
)
