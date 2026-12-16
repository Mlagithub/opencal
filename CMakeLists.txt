cmake_minimum_required(VERSION 3.14)

# CUDA flags must be set BEFORE project() / enable_language(CUDA)
# for compiler ID detection to pick them up.
if(NOT DEFINED CMAKE_CUDA_FLAGS)
    set(CMAKE_CUDA_FLAGS "-allow-unsupported-compiler" CACHE STRING "CUDA compiler flags")
endif()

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
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W4> $<$<COMPILE_LANGUAGE:CXX>:/utf-8> $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>)
else()
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra> $<$<COMPILE_LANGUAGE:CXX>:-pedantic>)
endif()

# MinGW COFF object format has a 2^16 section limit — heavy template code
# (lattice × dynamics × boundary × observer instantiations) can exceed it.
# -Wa,-mbig-obj enables the extended COFF format with 2^31 section capacity.
if(MINGW)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wa,-mbig-obj>)
endif()

# Performance monitoring (zero-overhead when OFF)
option(OPENCAL_ENABLE_PERFORMANCE "Enable sweep-level performance monitoring" ON)

# GPU backend
option(OPENCAL_ENABLE_CUDA "Enable CUDA GPU backend" OFF)
# MPI support (CPU domain decomposition + optional GPU-aware compi)
option(OPENCAL_ENABLE_MPI  "Enable MPI support (CPU domain decomposition)" OFF)
# Hot-path safety guards (stability masks + debug diagnostics)
option(OPENCAL_ENABLE_HOT_SAFETY_GUARDS "Enable hot-path stability guards with debug logging" OFF)
# Compute precision: OFF → core::real_t = double, ON → float
option(OPENCAL_COMPUTE_FLOAT "Use float as core::real_t (compute precision)" OFF)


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
    src/preprocessing/grid_from_zones.cpp
    src/io/exporter.cpp
    src/io/checkpoint.cpp
    src/io/crash_dump.cpp
    src/io/vtk_xml.cpp
    src/io/cli_args.cpp
    src/core/config.cpp
    src/boundaries/register_builtins.cpp
    src/pipeline/compile_case.cpp
    src/pipeline/checkpoint.cpp
    src/pipeline/observation.cpp
    src/pipeline/convergence_builder.cpp
    src/pipeline/driver.cpp
    src/pipeline/simulation.cpp
    src/pipeline/moment/moment_builder.cpp
    src/pipeline/pdf/pdf_builder.cpp
    src/pipeline/initialization.cpp
    src/pipeline/state_factory.cpp
    src/pipeline/scheme_registry.cpp
    src/pipeline/interaction_registry.cpp
    src/pipeline/model_boundary_builder.cpp
    src/scheme/pdf_scheme.cpp
    src/dynamics/channel.cpp
    src/dynamics/multi_distribution/thermal/boussinesq_coupling.cpp
    src/dynamics/multiphase/phase_field/phase_field_coupling.cpp
    src/dynamics/multiphase/phase_field/wetting_boundary.cpp
    src/observers/observer_output.cpp
    src/observers/observer_base.cpp
    src/observers/run_manifest.cpp
    src/observers/field_snapshot_observer.cpp
    src/observers/time_averaged_field.cpp
    src/observers/cutting_plane.cpp
    src/observers/kinetic_energy.cpp
    src/observers/kinetic_energy_spectrum.cpp
    src/observers/pdf_observation_services.cpp
    src/observers/enstrophy.cpp
    src/observers/mass_flow_rate.cpp
    src/observers/flow_rate.cpp
    src/observers/point_probe.cpp
    src/observers/line_probe.cpp
    src/observers/convergence_monitor.cpp
    src/observers/statistics_convergence_monitor.cpp
    src/domain/domain_decomposer.cpp
    src/domain/grid_classifier.cpp
    src/domain/block_forest.cpp
    src/decomposition/greedy_balancer.cpp
    src/decomposition/morton_balancer.cpp
    src/decomposition/metis_balancer.cpp
)

# MPI sources — always compiled (stub implementations when MPI=OFF).
target_sources(OpenCAL++ PRIVATE
    src/communication/halo_topology_builder.cpp
    src/communication/mpi_environment.cpp
    src/communication/mpi_transport.cpp
    src/communication/halo_pack_cpu.cpp
    src/communication/gpu_halo_codec.cpp
    src/communication/mpi_halo_exchange.cpp
    src/communication/global_reduce.cpp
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

# Hot-path safety guards (stability masks + debug diagnostics)
if(OPENCAL_ENABLE_HOT_SAFETY_GUARDS)
    target_compile_definitions(OpenCAL++ PUBLIC OPENCAL_ENABLE_HOT_SAFETY_GUARDS)
    message(STATUS "Hot-path safety guards: ENABLED")
endif()

# Compute precision (core::real_t)
if(OPENCAL_COMPUTE_FLOAT)
    target_compile_definitions(OpenCAL++ PUBLIC OPENCAL_REAL_T_FLOAT)
    message(STATUS "Compute precision: FLOAT")
else()
    message(STATUS "Compute precision: DOUBLE")
endif()

# Wide CPU kernels.  The moment gather batches one AVX2 register of cells
# (4 doubles or 8 floats) per step along x.  OFF keeps the scalar node loop,
# which is also the reference a wide kernel is checked against.
option(OPENCAL_ENABLE_SIMD "Enable AVX2 wide kernels (x86 only)" ON)
if(OPENCAL_ENABLE_SIMD)
    if(MSVC)
        target_compile_options(OpenCAL++ PUBLIC $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(OpenCAL++ PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-mavx2>)
    endif()
    message(STATUS "SIMD wide kernels: ENABLED (AVX2)")
else()
    message(STATUS "SIMD wide kernels: DISABLED (scalar only)")
endif()

# Log level: 0=Trace, 1=Debug, 2=Info (default), 3=Warn, 4=Error, 5=Fatal
set(OPENCAL_LOG_LEVEL "2" CACHE STRING "Minimum log level (0=Trace 1=Debug 2=Info 3=Warn 4=Error 5=Fatal)")
target_compile_definitions(OpenCAL++ PUBLIC OPENCAL_LOG_LEVEL=${OPENCAL_LOG_LEVEL})
message(STATUS "Log level: ${OPENCAL_LOG_LEVEL}")

# GTest Submodule
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
add_subdirectory(contrib/googletest)

# Contrib Submodules
add_subdirectory(contrib/paramweave)
add_subdirectory(contrib/assertor)
# logStream is implicitly brought in by assertor to avoid duplicate target exports
target_link_libraries(OpenCAL++ PUBLIC assertor::assertor)

# ── MPI (via compi) ─────────────────────────────────────────────────────
# All MPI operations go through the compi abstraction layer.
# OpenCAL never includes <mpi.h> directly.
if(OPENCAL_ENABLE_MPI)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/contrib/compi/CMakeLists.txt")
        message(FATAL_ERROR "OPENCAL_ENABLE_MPI=ON but compi submodule not found.\n"
                            "Run: git submodule update --init contrib/compi")
    endif()
    set(COMPI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    add_subdirectory(contrib/compi EXCLUDE_FROM_ALL)
    target_link_libraries(OpenCAL++ PRIVATE compi)
    target_compile_definitions(OpenCAL++ PUBLIC OPENCAL_ENABLE_MPI)
    message(STATUS "MPI support: ENABLED (via compi)")
else()
    message(STATUS "MPI support: DISABLED")
endif()

# CUDA GPU backend
if(OPENCAL_ENABLE_CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_ARCHITECTURES "70;75;80;86;89;90" CACHE STRING "CUDA architectures")
    # Allow constexpr functions to be called from __device__/__global__ code
    string(APPEND CMAKE_CUDA_FLAGS " --expt-relaxed-constexpr")
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    # PDF 与 moment 两条设备路径都在这里编译。每个 .cu 都自带 #ifdef 保护，
    # 因此统一开 CUDA 时一并纳入构建，避免某个文件长期脱离编译而悄悄漂移。
    add_library(OpenCAL_Cuda STATIC
        src/backend/gpu_memory.cu
        src/backend/gpu_collision.cu
        src/backend/gpu_collision_register.cu
        src/backend/gpu_boundary.cu
        src/backend/gpu_boundary_register.cu
        src/backend/gpu_halo.cu
        src/backend/gpu_shan_chen.cu
        src/backend/moment_kernels.cu
    )
    set_target_properties(OpenCAL_Cuda PROPERTIES 
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
    )
    target_include_directories(OpenCAL_Cuda PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(OpenCAL_Cuda PUBLIC
        OpenCAL++
        CUDA::cudart
    )
    target_compile_definitions(OpenCAL_Cuda PRIVATE OPENCAL_ENABLE_CUDA)

    # 宿主侧也要看到这个宏：SimulationAssembly / CompileContext / PdfScheme
    # 的成员在 #ifdef 两边布局不同，只有全工程一致才不会有 ODR 与布局漂移。
    # cudart 的头与库随之进入 OpenCAL++ 的公开依赖，宿主 TU 才能包含
    # cuda_runtime.h 并调用 cudaMalloc / cudaMemcpy 这类 C API。
    target_compile_definitions(OpenCAL++ PUBLIC OPENCAL_ENABLE_CUDA)
    target_link_libraries(OpenCAL++ PUBLIC CUDA::cudart)
    message(STATUS "CUDA backend: ENABLED (architectures: ${CMAKE_CUDA_ARCHITECTURES})")
else()
    # 宿主库不定义 OPENCAL_ENABLE_CUDA：设备代码只存在于 .cu 里，宿主侧通过
    # moment_gpu.hpp 的抽象接口调用，未开 CUDA 时由桩返回 nullptr。
    target_sources(OpenCAL++ PRIVATE src/backend/moment_gpu_stub.cpp)
    message(STATUS "CUDA backend: DISABLED")
endif()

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
# 解决循环依赖：paramweave 依赖 LBM_Config 生成的 parameter_template_items()
target_link_libraries(paramweave INTERFACE OpenCAL_LBM_Config)
target_link_libraries(OpenCAL++ PUBLIC OpenCAL_LBM_Config)

# Enable testing
enable_testing()

# Add test directory
add_subdirectory(tests)

# Add examples
add_subdirectory(examples)

# Tools
# OpenCAL-Studio excluded in this fork (UI target not copied).
# add_subdirectory(tools/OpenCAL-Studio)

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
