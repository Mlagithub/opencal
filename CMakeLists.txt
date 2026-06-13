cmake_minimum_required(VERSION 3.14)
project(OpenCAL++ VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_DEBUG_POSTFIX ".g")

# Force executables to also use DEBUG_POSTFIX since CMAKE_DEBUG_POSTFIX only applies to non-executable targets automatically
function(add_executable target)
    _add_executable(${target} ${ARGN})
    if(TARGET ${target})
        set_property(TARGET ${target} PROPERTY DEBUG_POSTFIX "${CMAKE_DEBUG_POSTFIX}")
    endif()
endfunction()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)

# Configure unified output directories for build artifacts
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# Set default install prefix to 'install' in the build directory
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "${CMAKE_BINARY_DIR}/install" CACHE PATH "Default install prefix" FORCE)
endif()

if(MSVC)
    add_compile_options(/W4 /utf-8 /Zc:preprocessor)
else()
    add_compile_options(-Wall -Wextra -pedantic)
endif()

# Performance monitoring (zero-overhead when OFF)
option(OPENCAL_ENABLE_PERFORMANCE "Enable sweep-level performance monitoring" ON)


# Core engine library target
# Core engine library target
file(GLOB_RECURSE OPENCAL_HEADERS "include/*.hpp")
add_library(OpenCAL++ STATIC
    src/preprocessing/stl_parser.cpp
    src/preprocessing/bvh.cpp
    src/preprocessing/link_detector.cpp
    src/preprocessing/voxelizer.cpp
    src/preprocessing/preprocessing_pipeline.cpp
    src/preprocessing/indicator_factory.cpp
    src/io/exporter.cpp
    src/io/checkpoint.cpp
    src/io/crash_dump.cpp
    src/io/vtk_xml.cpp
    src/io/cli_args.cpp
    src/core/model_registry.cpp
    src/preprocessing/grid_from_zones.cpp
    src/pipeline/scheduler.cpp
    src/pipeline/simulation.cpp
    src/pipeline/interaction_registry.cpp
    src/pipeline/convergence_monitor.cpp
    src/pipeline/statistics_convergence_monitor.cpp
    src/observers/observer_output.cpp
    src/observers/time_averaged_field.cpp
    src/observers/cutting_plane.cpp
    src/observers/kinetic_energy.cpp
    src/observers/enstrophy.cpp
    src/observers/mass_flow_rate.cpp
    src/observers/flow_rate.cpp
    src/observers/point_probe.cpp
    src/observers/line_probe.cpp
    src/observers/strouhal_number.cpp
)
add_custom_target(OpenCAL++_Headers SOURCES ${OPENCAL_HEADERS})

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

# Performance monitoring compile definition
if(OPENCAL_ENABLE_PERFORMANCE)
    target_compile_definitions(OpenCAL++ PUBLIC OPENCAL_ENABLE_PERFORMANCE)
    message(STATUS "Performance monitoring: ENABLED")
endif()

# GTest Submodule
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
add_subdirectory(contrib/googletest)

# Contrib Submodules
add_subdirectory(contrib/paramweave)
add_subdirectory(contrib/assertor)
# logStream is implicitly brought in by assertor to avoid duplicate target exports
target_link_libraries(OpenCAL++ PUBLIC assertor::assertor)

# LBM Parameters Schema Code Generation
set(LBM_SCHEMA_FILE "${CMAKE_CURRENT_SOURCE_DIR}/schema/lbm_parameters.yaml")
set(LBM_CODEGEN_INC_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/include")
set(LBM_CODEGEN_SRC_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/src")

file(MAKE_DIRECTORY "${LBM_CODEGEN_INC_DIR}/OpenCAL/config")
file(MAKE_DIRECTORY "${LBM_CODEGEN_SRC_DIR}")

add_custom_command(
    OUTPUT "${LBM_CODEGEN_INC_DIR}/OpenCAL/config/lbm_keys.hpp" "${LBM_CODEGEN_SRC_DIR}/lbm_template.cpp"
    COMMAND paramweave_template_codegen
        --input "${LBM_SCHEMA_FILE}"
        --out-keys "${LBM_CODEGEN_INC_DIR}/OpenCAL/config/lbm_keys.hpp"
        --out-template-cpp "${LBM_CODEGEN_SRC_DIR}/lbm_template.cpp"
    DEPENDS "${LBM_SCHEMA_FILE}" paramweave_template_codegen
    COMMENT "Generating LBM parameters from schema..."
)

add_library(OpenCAL_LBM_Config STATIC "${LBM_CODEGEN_SRC_DIR}/lbm_template.cpp")
target_include_directories(OpenCAL_LBM_Config PUBLIC 
    $<BUILD_INTERFACE:${LBM_CODEGEN_INC_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(OpenCAL_LBM_Config PUBLIC ParamWeave::paramweave)
target_link_libraries(OpenCAL++ PUBLIC OpenCAL_LBM_Config)

# Enable testing
enable_testing()

# Add test directory
add_subdirectory(tests)

# Add examples
add_subdirectory(examples)

# Tools
add_subdirectory(tools/OpenCAL-Studio)

# --- Installation ---
include(GNUInstallDirs)

install(TARGETS OpenCAL++ OpenCAL_LBM_Config
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY ${LBM_CODEGEN_INC_DIR}/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
