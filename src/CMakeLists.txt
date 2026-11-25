# Core library: no oops, no i-JEDI (atlas, eckit, Icepack)
add_library(icemodel_core
  core/Calendar.cc
  core/Diagnostics.cc
  core/Dynamics.cc
  core/Forcing.cc
  core/FreeDrift.cc
  core/IceMesh.cc
  core/IceState.cc
  core/IceStepper.cc
  core/IcepackColumns.cc
  core/MEVP.cc
  core/Namelist.cc
  core/StrainRates.cc
  core/Upwind.cc
  core/icepack_bridge.F90)
set_target_properties(icemodel_core PROPERTIES
  Fortran_MODULE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/mod
  Fortran_PREPROCESS ON
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
target_include_directories(icemodel_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/core>)
target_compile_options(icemodel_core PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${ICEMODEL_CXX_FP_FLAGS}>
  $<$<COMPILE_LANGUAGE:Fortran>:${ICEMODEL_Fortran_FP_FLAGS}>)
target_link_libraries(icemodel_core PUBLIC atlas eckit eckit_mpi icepack OpenMP::OpenMP_CXX
                                           OpenMP::OpenMP_Fortran)

if(ICEMODEL_IJEDI)
  # i-JEDI adapters
  add_library(icemodel_ijedi
    ijedi/CiceDynRestart.cc
    ijedi/CiceRestartWriter.cc
    ijedi/ForcingReaderMOM6.cc
    ijedi/IceMeshFromGeometry.cc
    ijedi/IceModel.cc
    ijedi/StateMapper.cc)
  set_target_properties(icemodel_ijedi PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
  target_include_directories(icemodel_ijedi PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/ijedi>)
  target_compile_options(icemodel_ijedi PRIVATE ${ICEMODEL_CXX_FP_FLAGS})
  target_link_libraries(icemodel_ijedi PUBLIC icemodel_core ijedi oops)

  ecbuild_add_executable(TARGET ice_forecast.x
                         SOURCES mains/ice_forecast.cc
                         LIBS icemodel_ijedi)
endif()
