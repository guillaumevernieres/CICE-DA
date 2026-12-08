# ice-model: a CICE-like sea-ice model on the i-JEDI MOM6 geometry.
#
# Icepack column physics (external/icepack, unmodified) is compiled as a library; momentum,
# rheology and transport are this repository's own. The core library (src/core) needs only
# atlas, eckit and Icepack; the i-JEDI adapters (src/ijedi) build against an existing i-JEDI
# build or installation (find_package(ijedi)), which is never modified.

cmake_minimum_required(VERSION 3.23 FATAL_ERROR)
project(icemodel VERSION 0.1.0 LANGUAGES C CXX Fortran)

find_package(ecbuild 3.5 REQUIRED)
include(ecbuild_system NO_POLICY_SCOPE)
ecbuild_declare_project()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ICEMODEL_IJEDI "Build the i-JEDI adapters, the driver and the driver tests" ON)

find_package(OpenMP REQUIRED COMPONENTS C CXX Fortran)
find_package(MPI REQUIRED COMPONENTS C CXX)
find_package(NetCDF REQUIRED COMPONENTS C CXX Fortran)
find_package(eckit 1.24 REQUIRED)
find_package(fckit 0.11 REQUIRED)
find_package(atlas 0.36 REQUIRED)

if(ICEMODEL_IJEDI)
  # i-JEDI's exported targets link these; they must exist before ijedi-targets is read.
  find_package(vader REQUIRED)
  find_package(oops REQUIRED)
  find_package(mist REQUIRED)
  find_package(FMS 2023.04 COMPONENTS R4 R8 REQUIRED)
  find_package(ijedi REQUIRED)
  find_package(ioda REQUIRED)
  find_package(ufo REQUIRED)
  find_package(saber REQUIRED)
  # saber's exported targets link "mgbflib", a static library of saber's build tree that is not
  # exported: point the name at it
  if(NOT TARGET mgbflib)
    find_library(MGBF_LIB mgbflib PATHS ${saber_DIR}/src/saber/mgbf/mgbf_lib NO_DEFAULT_PATH)
    find_library(MGBF_PARENTS_LIB mgbflib_parents PATHS ${saber_DIR}/src/saber/mgbf/mgbf_lib
                 NO_DEFAULT_PATH)
    if(MGBF_LIB)
      add_library(mgbflib STATIC IMPORTED GLOBAL)
      set_target_properties(mgbflib PROPERTIES IMPORTED_LOCATION ${MGBF_LIB})
      if(MGBF_PARENTS_LIB)
        set_target_properties(mgbflib PROPERTIES INTERFACE_LINK_LIBRARIES ${MGBF_PARENTS_LIB})
      endif()
    endif()
  endif()
  # i-JEDI source tree: test grids (test/data/mom6) and the script that generates the test files
  set(IJEDI_SOURCE_DIR "" CACHE PATH "i-JEDI source directory (test data)")
  if(NOT IJEDI_SOURCE_DIR)
    get_target_property(_ijedi_inc ijedi INTERFACE_INCLUDE_DIRECTORIES)
    list(GET _ijedi_inc 0 _ijedi_inc0)
    get_filename_component(IJEDI_SOURCE_DIR "${_ijedi_inc0}/.." ABSOLUTE)
    set(IJEDI_SOURCE_DIR "${IJEDI_SOURCE_DIR}" CACHE PATH "i-JEDI source directory" FORCE)
  endif()
  message(STATUS "i-JEDI source directory: ${IJEDI_SOURCE_DIR}")
endif()

include(cmake/compiler_flags.cmake)

add_subdirectory(external)
add_subdirectory(src)
if(BUILD_TESTING)
  add_subdirectory(test)
endif()

ecbuild_install_project(NAME ${PROJECT_NAME})
ecbuild_print_summary()
