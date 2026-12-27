cmake_minimum_required(VERSION 3.14)

# CUDA flags must be set BEFORE project() / enable_language(CUDA)
# for compiler ID detection to pick them up.
#
# nvcc 12.x 的 host 编译器白名单只到 VS 2022（MSVC 19.4x）；用 VS 2026
# （MSVC 14.5x）时，编译器 ID 探测这一步（CMakeCUDACompilerId.cu）就会 #error。
# 这里不能只在变量“未定义”时才写入：VS Code/CMake Tools 与之前失败的配置会在
# cache 里留下空的 CMAKE_CUDA_FLAGS，`NOT DEFINED` 判断会跳过，探测继续失败。
if(CMAKE_CUDA_FLAGS MATCHES "allow-unsupported-compiler")
    # 已经显式配置：只做归一化（见下面的空格说明）
    string(STRIP "${CMAKE_CUDA_FLAGS}" _opencal_cuda_flags)
else()
    # 归一化很重要：CMAKE_CUDA_FLAGS 为空时直接拼接会得到以空格开头的
    # 字符串，CMake 按空格切成列表后首元素为空，探测命令行会多一个空参数。
    string(STRIP "${CMAKE_CUDA_FLAGS} -allow-unsupported-compiler"
           _opencal_cuda_flags)
endif()
set(CMAKE_CUDA_FLAGS "${_opencal_cuda_flags}")
set(CMAKE_CUDA_FLAGS "${_opencal_cuda_flags}"
    CACHE STRING "CUDA compiler flags" FORCE)

project(OpenCAL++ VERSION 1.0.0 LANGUAGES C CXX)

# Ninja 的 deps = msvc 依赖 cl /showIncludes 的固定文本前缀来记录头文件依赖。
# 中文环境下 CMake 3.26 探测到的前缀可能被解码成 "??: ????:  " 之类的丢失形式，
# 与 cl 实际输出对不上：构建仍然成功，但所有目标的依赖数都是 0，修改头文件不会
# 触发任何重编。这里在配置阶段直接拒绝这种前缀，避免静默退化成无依赖构建。
if(MSVC AND CMAKE_GENERATOR MATCHES "Ninja")
    foreach(_opencal_lang IN ITEMS C CXX)
        set(_opencal_show_prefix "${CMAKE_${_opencal_lang}_CL_SHOWINCLUDES_PREFIX}")
        if(NOT _opencal_show_prefix OR _opencal_show_prefix MATCHES "\\?")
            message(FATAL_ERROR
                "CMake 探测到的 ${_opencal_lang} 编译器 /showIncludes 前缀无效："
                "[${_opencal_show_prefix}]。\n"
                "该前缀与编译器实际输出的包含提示不匹配时，Ninja 会把所有目标的"
                "头文件依赖记成 0，增量构建失效。\n"
                "处理：删除 ${CMAKE_BINARY_DIR}/CMakeFiles/<CMake版本> 下的 "
                "CMakeCCompiler.cmake 与 CMakeCXXCompiler.cmake 后重新运行 cmake 配置"
                "（终端执行 chcp 65001 可确保使用 UTF-8 代码页），再确认 "
                "CMakeFiles/rules.ninja 中的 msvc_deps_prefix 与编译器输出一致。")
        endif()
    endforeach()
endif()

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
# CPU sanitizer build (MSVC: AddressSanitizer; GCC/Clang: ASan + UBSan)
option(OPENCAL_ENABLE_SANITIZERS "Enable CPU Address/UndefinedBehavior sanitizers" OFF)
# Optional graph partitioning through an installed METIS library (Apache-2.0).
# Source is not vendored; OFF keeps the deterministic built-in heuristic.
option(OPENCAL_USE_METIS "Link against an installed METIS library for graph partitioning" OFF)
set(OPENCAL_METIS_ROOT "" CACHE PATH "Root directory of an installed METIS library")

if(OPENCAL_ENABLE_SANITIZERS)
    if(OPENCAL_ENABLE_CUDA)
        message(FATAL_ERROR "OPENCAL_ENABLE_SANITIZERS is CPU-only and cannot be combined with OPENCAL_ENABLE_CUDA")
    endif()
    if(MSVC)
        add_compile_options(
            $<$<COMPILE_LANGUAGE:CXX>:/fsanitize=address>
            $<$<COMPILE_LANGUAGE:CXX>:/Zi>
            $<$<COMPILE_LANGUAGE:CXX>:/bigobj>
        )
        add_link_options(/fsanitize=address /DEBUG)
    else()
        add_compile_options(
            $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined>
            $<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>
        )
        add_link_options(-fsanitize=address,undefined)
    endif()
    message(STATUS "Sanitizers: ENABLED (CPU)")
endif()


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
    src/pipeline/config_setup.cpp
    src/boundaries/register_builtins.cpp
    src/pipeline/compile_case.cpp
    src/pipeline/checkpoint.cpp
    src/pipeline/observation.cpp
    src/pipeline/convergence_builder.cpp
    src/pipeline/driver.cpp
    src/pipeline/simulation.cpp
    src/pipeline/moment/moment_block_projector.cpp
    src/pipeline/moment/moment_builder.cpp
    src/pipeline/pdf/pdf_builder.cpp
    src/pipeline/pdf/halo_pack_cpu.cpp
    src/pipeline/pdf/gpu_halo_codec.cpp
    src/pipeline/pdf/mpi_halo_exchange.cpp
    src/pipeline/initialization.cpp
    src/pipeline/state_factory.cpp
    src/pipeline/scheme_registry.cpp
    src/pipeline/interaction_registry.cpp
    src/pipeline/coupling_descriptors.cpp
    src/pipeline/model_boundary_builder.cpp
    src/pipeline/sweep_scheduler.cpp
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
    src/communication/grid_transfer_operator.cpp
    src/communication/halo_topology_builder.cpp
    src/communication/block_halo_plan.cpp
    src/communication/block_halo_engine.cpp
    src/communication/mpi_environment.cpp
    src/communication/mpi_transport.cpp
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

# Optional METIS graph partitioning.  The probe accepts an explicit root or
# standard CMake include/library hints; a missing library fails configuration
# instead of silently falling back, because OPENCAL_USE_METIS=ON is an explicit
# request for the real partitioner.  Source is never downloaded or vendored.
if(OPENCAL_USE_METIS)
    find_path(OPENCAL_METIS_INCLUDE_DIR
        NAMES metis.h
        HINTS "${OPENCAL_METIS_ROOT}" "$ENV{METIS_ROOT}"
        PATH_SUFFIXES include)
    find_library(OPENCAL_METIS_LIBRARY
        NAMES metis
        HINTS "${OPENCAL_METIS_ROOT}" "$ENV{METIS_ROOT}"
        PATH_SUFFIXES lib lib64)
    find_path(OPENCAL_GKLIB_INCLUDE_DIR
        NAMES GKlib.h
        HINTS "${OPENCAL_METIS_ROOT}" "$ENV{METIS_ROOT}" "$ENV{GKLIB_ROOT}"
        PATH_SUFFIXES include)
    find_library(OPENCAL_GKLIB_LIBRARY
        NAMES gklib GKlib
        HINTS "${OPENCAL_METIS_ROOT}" "$ENV{METIS_ROOT}" "$ENV{GKLIB_ROOT}"
        PATH_SUFFIXES lib lib64)
    if(NOT OPENCAL_METIS_INCLUDE_DIR OR NOT OPENCAL_METIS_LIBRARY)
        message(FATAL_ERROR
            "OPENCAL_USE_METIS=ON but METIS was not found.\n"
            "Set OPENCAL_METIS_ROOT (or OPENCAL_METIS_INCLUDE_DIR and "
            "OPENCAL_METIS_LIBRARY) to an installed METIS 5.x build, or "
            "configure with -DOPENCAL_USE_METIS=OFF to use the built-in heuristic.")
    endif()
    if(NOT OPENCAL_GKLIB_LIBRARY OR NOT OPENCAL_GKLIB_INCLUDE_DIR)
        message(FATAL_ERROR
            "OPENCAL_USE_METIS=ON requires GKlib (METIS depends on it).\n"
            "Set OPENCAL_GKLIB_LIBRARY and OPENCAL_GKLIB_INCLUDE_DIR, or point "
            "OPENCAL_METIS_ROOT at an install prefix that contains both METIS and GKlib.")
    endif()
    target_include_directories(OpenCAL++ PRIVATE
        "${OPENCAL_METIS_INCLUDE_DIR}" "${OPENCAL_GKLIB_INCLUDE_DIR}")
    target_link_libraries(OpenCAL++ PRIVATE
        "${OPENCAL_METIS_LIBRARY}" "${OPENCAL_GKLIB_LIBRARY}")
    target_compile_definitions(OpenCAL++ PUBLIC OPENCAL_USE_METIS=1)
    target_compile_definitions(OpenCAL++ PRIVATE IDXTYPEWIDTH=32 REALTYPEWIDTH=32)
    message(STATUS "METIS graph partitioning: ENABLED (${OPENCAL_METIS_LIBRARY}, ${OPENCAL_GKLIB_LIBRARY})")
else()
    message(STATUS "METIS graph partitioning: DISABLED (built-in heuristic fallback)")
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
add_subdirectory(contrib/yaml-cpp)
add_subdirectory(contrib/stlcompat)
add_subdirectory(contrib/logStream)
add_subdirectory(contrib/serializer)
add_subdirectory(contrib/configweave)
add_subdirectory(contrib/paramweave)
add_subdirectory(contrib/assertor)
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
    # nvcc 12.x 的 host 编译器上限是 MSVC 19.44（VS 2022 17.14）。用 VS 2026
    # （19.5x）时：nvcc 先报 host 编译器版本不支持，加上
    # -allow-unsupported-compiler 之后 cudafe++ 会直接以 0xC0000005 崩溃，
    # 现场只剩一句 ACCESS_VIOLATION。这里在 enable_language(CUDA) 之前给出
    # 明确结论，避免把工具链不匹配误判成工程问题。
    if(MSVC AND MSVC_VERSION GREATER_EQUAL 1950)
        # 探测 nvcc：先看 CMake 已选的编译器，再看 CUDA_PATH，最后才搜 PATH。
        # 只依赖 find_program 时，某些环境下（PATH 未包含 CUDA、缓存残留
        # NOTFOUND）会探测不到，守卫被静默跳过。
        set(_opencal_nvcc "")
        if(CMAKE_CUDA_COMPILER)
            set(_opencal_nvcc "${CMAKE_CUDA_COMPILER}")
        elseif(DEFINED ENV{CUDA_PATH})
            set(_opencal_nvcc "$ENV{CUDA_PATH}/bin/nvcc.exe")
        else()
            find_program(_opencal_nvcc NAMES nvcc)
        endif()
        set(_opencal_cuda_major "")
        if(_opencal_nvcc AND EXISTS "${_opencal_nvcc}")
            execute_process(COMMAND "${_opencal_nvcc}" --version
                            OUTPUT_VARIABLE _opencal_nvcc_version
                            ERROR_QUIET)
            string(REGEX MATCH "release ([0-9]+)\\."
                   _opencal_nvcc_match "${_opencal_nvcc_version}")
            if(CMAKE_MATCH_1)
                set(_opencal_cuda_major "${CMAKE_MATCH_1}")
            endif()
        endif()
        if(NOT _opencal_cuda_major)
            message(STATUS
                "未探测到 nvcc 版本（MSVC ${MSVC_VERSION}）；若 CUDA 构建在 "
                "cudafe++ 阶段报 0xC0000005，请按 AGENT.md 改用 VS 2022 "
                "工具集作为 CUDA host 编译器。")
        endif()
        if(_opencal_cuda_major AND _opencal_cuda_major LESS 13)
            message(FATAL_ERROR
                "CUDA ${_opencal_cuda_major}.x 不支持当前 MSVC "
                "${MSVC_VERSION}（VS 2026）：nvcc 的 host 编译器检查会失败，"
                "即使加 -allow-unsupported-compiler，cudafe++ 也会以 "
                "0xC0000005 崩溃。\n"
                "可选方案：\n"
                "  1) 用 VS 2022 工具集（MSVC 19.44）配置 CUDA 构建，并把 "
                "INCLUDE/LIB 指向同一套 14.44 的 STL：\n"
                "     -DCMAKE_C_COMPILER=<VS2022>/VC/Tools/MSVC/14.44.*/bin/"
                "Hostx64/x64/cl.exe\n"
                "     -DCMAKE_CXX_COMPILER=<同上>\n"
                "     -DCMAKE_CUDA_HOST_COMPILER=<同上>\n"
                "     具体环境变量与完整命令见 AGENT.md 的“构建环境”一节。\n"
                "  2) 或改用支持 VS 2026 的 CUDA 13.x。\n"
                "CPU 构建不受影响（OPENCAL_ENABLE_CUDA=OFF）。")
        endif()
    endif()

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

# GPU-aware MPI: let the halo transport pass device pointers straight to MPI
# instead of staging every message through host memory.  The option is not a
# hard dependency and defaults to OFF: a library name or path containing
# cuda/ucx/gdr does not prove that the linked MPI runtime accepts device
# pointers, so enabling it requires an explicit opt-in from the user.
if(NOT DEFINED OPENCAL_GPU_AWARE_MPI)
    set(OPENCAL_GPU_AWARE_MPI OFF CACHE BOOL
        "Enable direct device-buffer halo transfers through GPU-aware MPI")
endif()
if(OPENCAL_GPU_AWARE_MPI)
    if(NOT (OPENCAL_ENABLE_CUDA AND OPENCAL_ENABLE_MPI))
        message(WARNING "OPENCAL_GPU_AWARE_MPI requires OPENCAL_ENABLE_CUDA and "
                        "OPENCAL_ENABLE_MPI; disabling")
        set(OPENCAL_GPU_AWARE_MPI OFF CACHE BOOL
            "Enable direct device-buffer halo transfers through GPU-aware MPI" FORCE)
    else()
        target_compile_definitions(OpenCAL++ PUBLIC OPENCAL_GPU_AWARE_MPI=1)
        message(STATUS "GPU-aware MPI: ENABLED (device-buffer halo transfers)")
    endif()
else()
    if(OPENCAL_ENABLE_CUDA AND OPENCAL_ENABLE_MPI)
        message(STATUS "GPU-aware MPI: DISABLED (default OFF; pass "
                       "-DOPENCAL_GPU_AWARE_MPI=ON only for a CUDA-aware MPI runtime)")
    else()
        message(STATUS "GPU-aware MPI: DISABLED")
    endif()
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

# Geometry micro-benchmarks (manual target, not registered with ctest)
if(NOT OPENCAL_ENABLE_CUDA)
    add_executable(opencal_geometry_bench EXCLUDE_FROM_ALL tools/geometry_bench.cpp)
    target_link_libraries(opencal_geometry_bench PRIVATE OpenCAL++)
endif()

# --- Installation ---
include(GNUInstallDirs)

install(TARGETS OpenCAL++ OpenCAL_LBM_Config
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

include(cmake/opencal_install_headers.cmake)
foreach(_header IN LISTS OPENCAL_INSTALL_HEADERS)
    get_filename_component(_header_dir "${_header}" DIRECTORY)
    string(REGEX REPLACE "^include/" "" _header_rel "${_header_dir}")
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/${_header}"
            DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/${_header_rel}")
endforeach()
install(DIRECTORY ${LBM_CODEGEN_INC_DIR}/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
