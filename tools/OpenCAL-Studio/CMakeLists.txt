cmake_minimum_required(VERSION 3.17)
project(OpenCAL-Studio CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenGL REQUIRED)

# GLFW Submodule
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory(${PROJECT_SOURCE_DIR}/../../third_party/glfw ${CMAKE_CURRENT_BINARY_DIR}/glfw)

# ImGui Submodule
set(imgui_SOURCE_DIR ${PROJECT_SOURCE_DIR}/../../third_party/imgui)



# Add ImGui sources to our target directly
set(IMGUI_SRCS
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_demo.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
)

# Application Source
file(GLOB_RECURSE SRC_FILES "src/*.cpp" "src/*.c")

# Executable Target
add_executable(OpenCAL-Studio ${SRC_FILES} ${IMGUI_SRCS})

# Include directories
target_include_directories(OpenCAL-Studio PRIVATE
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_SOURCE_DIR}/../../include
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
)

target_link_libraries(OpenCAL-Studio PRIVATE
    glfw
    ${OPENGL_LIBRARIES}
)

if(TARGET OpenMP::OpenMP_CXX)
    target_link_libraries(OpenCAL-Studio PRIVATE OpenMP::OpenMP_CXX)
endif()
