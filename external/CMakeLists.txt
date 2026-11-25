# Icepack column physics, compiled unmodified from the submodule (columnphysics/ only).
set(ICEPACK_DIR ${CMAKE_CURRENT_SOURCE_DIR}/icepack)
if(NOT EXISTS ${ICEPACK_DIR}/columnphysics/icepack_intfc.F90)
  message(FATAL_ERROR "external/icepack is empty: run 'git submodule update --init'")
endif()
file(GLOB ICEPACK_SOURCES ${ICEPACK_DIR}/columnphysics/*.F90)

add_library(icepack STATIC ${ICEPACK_SOURCES})
set_target_properties(icepack PROPERTIES
  Fortran_MODULE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/icepack_mod
  Fortran_PREPROCESS ON
  POSITION_INDEPENDENT_CODE ON)
target_compile_options(icepack PRIVATE ${ICEMODEL_Fortran_FP_FLAGS})
target_include_directories(icepack PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/icepack_mod>)
target_link_libraries(icepack PUBLIC OpenMP::OpenMP_Fortran)
