cmake_minimum_required(VERSION 3.17)
project(OpenCAL-Studio CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenGL REQUIRED)
find_package(glfw3 CONFIG REQUIRED)

# Fetch ImGui (Docking Branch)
include(FetchContent)
FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG docking
)
FetchContent_MakeAvailable(imgui)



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
