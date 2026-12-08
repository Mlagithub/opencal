add_executable(opencal_examples main.cpp)
if(OPENCAL_ENABLE_CUDA)
    target_link_libraries(opencal_examples PRIVATE OpenCAL_Cuda)
else()
    target_link_libraries(opencal_examples PRIVATE OpenCAL++)
endif()
target_compile_definitions(opencal_examples PRIVATE OPENCAL_ENABLE_HOT_ASSERTIONS)

# main_v3 comparison: reference solver (no OpenCAL dependency) + comparator.
add_executable(cylinder_reference cylinder-reference.cpp)

add_executable(cylinder_compare cylinder-compare.cpp)
if(OPENCAL_ENABLE_CUDA)
    target_link_libraries(cylinder_compare PRIVATE OpenCAL_Cuda)
else()
    target_link_libraries(cylinder_compare PRIVATE OpenCAL++)
endif()
target_compile_definitions(cylinder_compare PRIVATE OPENCAL_ENABLE_HOT_ASSERTIONS)
