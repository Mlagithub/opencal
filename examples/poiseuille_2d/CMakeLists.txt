add_executable(poiseuille_2d main.cpp)

# Link against the main OpenCAL++ library
target_link_libraries(poiseuille_2d PRIVATE OpenCAL++)

# Define macro to enable hot path assertions
target_compile_definitions(poiseuille_2d PRIVATE OPENCAL_ENABLE_HOT_ASSERTIONS)

# Copy the configuration file to the build directory next to the executable
add_custom_command(TARGET poiseuille_2d POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${CMAKE_CURRENT_SOURCE_DIR}/config.yaml"
    "$<TARGET_FILE_DIR:poiseuille_2d>/poiseuille_2d.yaml"
)
