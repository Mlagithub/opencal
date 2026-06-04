add_executable(poiseuille_2d lbm_solver.cpp)
target_link_libraries(poiseuille_2d PRIVATE OpenCAL++)
target_compile_definitions(poiseuille_2d PRIVATE OPENCAL_ENABLE_HOT_ASSERTIONS)
add_custom_command(TARGET poiseuille_2d POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "${CMAKE_CURRENT_SOURCE_DIR}/config.yaml"
    "$<TARGET_FILE_DIR:poiseuille_2d>/poiseuille.yaml"
)
