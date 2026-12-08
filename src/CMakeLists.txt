# Core library: no oops, no i-JEDI (atlas, eckit, Icepack)
add_library(icemodel_core
  core/IceStepper.cc
  core/column/IcepackColumns.cc
  core/dynamics/Dynamics.cc
  core/dynamics/FreeDrift.cc
  core/dynamics/MEVP.cc
  core/dynamics/StrainRates.cc
  core/forcing/Forcing.cc
  core/forcing/SubgridForcing.cc
  core/grid/IceMesh.cc
  core/grid/IceSubgrid.cc
  core/grid/NodeRedistribution.cc
  core/state/Diagnostics.cc
  core/state/IceState.cc
  core/state/StateRepair.cc
  core/tangent/ColumnPhysicsTL.cc
  core/tangent/UpwindTL.cc
  core/transport/Mpdata.cc
  core/transport/Upwind.cc
  core/transport/Displacement.cc
  core/util/Calendar.cc
  core/util/Namelist.cc
  core/util/Timers.cc
  core/column/icepack_tl_dual.F90
  core/column/icepack_tl_thermo.F90
  core/column/icepack_tl_itd.F90
  core/column/icepack_tl.F90
  core/column/icepack_bridge.F90)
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
    ijedi/IceLinearModel.cc
    ijedi/IceMeshFromGeometry.cc
    ijedi/IceTlm.cc
    ijedi/IceModel.cc
    ijedi/IoCiceGather.cc
    ijedi/OopsIceModel.cc
    ijedi/SeaIceAreaFraction.cc
    ijedi/StateMapper.cc)
  set_target_properties(icemodel_ijedi PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
  target_include_directories(icemodel_ijedi PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/ijedi>)
  target_compile_options(icemodel_ijedi PRIVATE ${ICEMODEL_CXX_FP_FLAGS})
  target_link_libraries(icemodel_ijedi PUBLIC icemodel_core ijedi oops vader)

  ecbuild_add_executable(TARGET ice_forecast.x
                         SOURCES mains/ice_forecast.cc
                         LIBS icemodel_ijedi)
  ecbuild_add_executable(TARGET ice_tlm_test.x
                         SOURCES mains/ice_tlm_test.cc
                         LIBS icemodel_ijedi)
  # oops applications (4D-Var) with the ice model registered in i-JEDI's factories
  ecbuild_add_executable(TARGET ice_var.x
                         SOURCES mains/ice_var.cc
                         LIBS icemodel_ijedi ufo ioda saber)
  ecbuild_add_executable(TARGET ice_representer.x
                         SOURCES mains/ice_representer.cc
                         LIBS icemodel_ijedi)
endif()
