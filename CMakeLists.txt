cmake_minimum_required(VERSION 3.14)
project(OpenCAL++ VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(MSVC)
    add_compile_options(/W4 /WX)
else()
    add_compile_options(-Wall -Wextra -Werror -pedantic)
endif()

# Core engine library target
file(GLOB_RECURSE OPENCAL_HEADERS "include/*.hpp")
add_library(OpenCAL++ ${OPENCAL_HEADERS})
set_target_properties(OpenCAL++ PROPERTIES LINKER_LANGUAGE CXX)

target_include_directories(OpenCAL++ PUBLIC 
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# OpenMP Integration
find_package(OpenMP REQUIRED)
if(OpenMP_CXX_FOUND)
    target_link_libraries(OpenCAL++ PUBLIC OpenMP::OpenMP_CXX)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_link_options(OpenCAL++ PUBLIC ${OpenMP_CXX_FLAGS})
    endif()
endif()

# GTest Submodule
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
add_subdirectory(third_party/googletest)

# Enable testing
enable_testing()

# Add test directory
add_subdirectory(tests)

# Add examples
add_subdirectory(examples)

# Tools
add_subdirectory(tools/OpenCAL-Studio)
