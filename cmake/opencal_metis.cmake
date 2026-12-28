# ============================================================================
#  opencal_metis.cmake — build METIS and GKlib from the contrib submodules
# ============================================================================
#
#  Included by the top-level CMakeLists when OPENCAL_USE_METIS is ON.  Both
#  libraries are compiled from contrib/ so that the widths METIS is built
#  with and the widths the framework compiles against come from one place:
#  IDXTYPEWIDTH and REALTYPEWIDTH are PUBLIC on the metis target and reach
#  every consumer through the link interface.  A mismatch between the two
#  sides is not diagnosable at the call site, so the choice is made once here
#  and checked with a static_assert where metis.h is included.
#
#  The upstream CMakeLists of both submodules are not used: they assume
#  legacy policy settings and a globally installed GKlib, and they would add
#  install rules for the vendored sources.

set(OPENCAL_METIS_IDXTYPEWIDTH "32" CACHE STRING
    "Bit width of METIS idx_t (must match the value the framework compiles with)")
set(OPENCAL_METIS_REALTYPEWIDTH "32" CACHE STRING
    "Bit width of METIS real_t (must match the value the framework compiles with)")
set_property(CACHE OPENCAL_METIS_IDXTYPEWIDTH PROPERTY STRINGS 32 64)
set_property(CACHE OPENCAL_METIS_REALTYPEWIDTH PROPERTY STRINGS 32 64)

set(OPENCAL_METIS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/contrib/metis")
set(OPENCAL_GKLIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/contrib/gklib")
if(NOT EXISTS "${OPENCAL_METIS_DIR}/libmetis/kmetis.c" OR
   NOT EXISTS "${OPENCAL_GKLIB_DIR}/src/memory.c")
    message(FATAL_ERROR
        "OPENCAL_USE_METIS=ON needs the METIS and GKlib submodules.\n"
        "Run: git submodule update --init contrib/gklib contrib/metis")
endif()

file(GLOB OPENCAL_GKLIB_SOURCES CONFIGURE_DEPENDS "${OPENCAL_GKLIB_DIR}/src/*.c")
file(GLOB OPENCAL_METIS_SOURCES CONFIGURE_DEPENDS "${OPENCAL_METIS_DIR}/libmetis/*.c")

# GKlib is C code written for POSIX: on MSVC it needs its bundled regex
# implementation and a keyword for thread-local storage, and the headers
# include <sys/types.h> through the bundled regex header.  The definitions are
# PUBLIC because metis.h's users inside this module (libmetis sources include
# GKlib.h too) must see the same header configuration; they do not reach the
# framework, which only includes metis.h.
add_library(opencal_gklib STATIC ${OPENCAL_GKLIB_SOURCES})
target_include_directories(opencal_gklib PRIVATE "${OPENCAL_GKLIB_DIR}/include")
if(MSVC)
    target_compile_definitions(opencal_gklib PUBLIC
        USE_GKREGEX
        "__thread=__declspec(thread)"
        _CRT_SECURE_NO_WARNINGS)
    target_compile_options(opencal_gklib PRIVATE /w)
else()
    target_compile_definitions(opencal_gklib PUBLIC HAVE_REGEX_H)
    target_compile_options(opencal_gklib PRIVATE -w)
endif()

# The index and real widths are PUBLIC so that every consumer of metis.h sees
# the same layout the library was compiled with.
add_library(opencal_metis STATIC ${OPENCAL_METIS_SOURCES})
target_include_directories(opencal_metis
    PUBLIC "${OPENCAL_METIS_DIR}/include"
    PRIVATE "${OPENCAL_METIS_DIR}/libmetis" "${OPENCAL_GKLIB_DIR}/include")
target_link_libraries(opencal_metis PRIVATE opencal_gklib)
target_compile_definitions(opencal_metis PUBLIC
    IDXTYPEWIDTH=${OPENCAL_METIS_IDXTYPEWIDTH}
    REALTYPEWIDTH=${OPENCAL_METIS_REALTYPEWIDTH})
if(MSVC)
    target_compile_definitions(opencal_metis PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_compile_options(opencal_metis PRIVATE /w)
else()
    target_compile_options(opencal_metis PRIVATE -w)
endif()
