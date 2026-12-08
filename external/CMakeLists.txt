# Icepack column physics, compiled from the submodule (columnphysics/ only), unmodified but for
# the lines listed below.
set(ICEPACK_DIR ${CMAKE_CURRENT_SOURCE_DIR}/icepack)
if(NOT EXISTS ${ICEPACK_DIR}/columnphysics/icepack_intfc.F90)
  message(FATAL_ERROR "external/icepack is empty: run 'git submodule update --init'")
endif()
file(GLOB ICEPACK_SOURCES ${ICEPACK_DIR}/columnphysics/*.F90)

# Generated copies of four Icepack files, for the column physics TL (src/core/column/icepack_tl*).
# Only the lines below differ; the code is Icepack's (the M1 tests check it bit for bit):
#   icepack_therm_itd.F90      the steps of icepack_step_therm2 public (linear_itd, add_new_ice,
#                              lateral_melt), so that the bridge runs them one by one;
#   icepack_therm_vertical.F90 thermo_vertical public, and a hook (icepack_tl_hooks.F90, null
#                              unless the TL records) called with its inputs before each call;
#   icepack_therm_mushy.F90    the Picard tolerance dTemp_errmax a public variable (same
#                              value);
#   icepack_therm_shared.F90   ferrmax a variable (same value).
# The tolerances are variables so that the unit test can converge the Picard solver tightly
# when it checks the TL against finite differences of thermo_vertical.
function(icepack_expose name)
  set(_in ${ICEPACK_DIR}/columnphysics/${name})
  set(_outf ${CMAKE_CURRENT_BINARY_DIR}/icepack_exposed/${name})
  file(READ ${_in} _src)
  set(_args ${ARGN})
  list(LENGTH _args _n)
  math(EXPR _last "${_n} - 1")
  foreach(_i RANGE 0 ${_last} 2)
    math(EXPR _j "${_i} + 1")
    list(GET _args ${_i} _old)
    list(GET _args ${_j} _new)
    string(REPLACE "${_old}" "${_new}" _out "${_src}")
    if(_out STREQUAL _src)
      message(FATAL_ERROR "${name}: not found: ${_old}")
    endif()
    set(_src "${_out}")
  endforeach()
  file(WRITE ${_outf}.tmp "${_src}")
  file(COPY_FILE ${_outf}.tmp ${_outf} ONLY_IF_DIFFERENT)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_in})
  list(REMOVE_ITEM ICEPACK_SOURCES ${_in})
  list(APPEND ICEPACK_SOURCES ${_outf})
  set(ICEPACK_SOURCES ${ICEPACK_SOURCES} PARENT_SCOPE)
endfunction()

icepack_expose(icepack_therm_itd.F90
  "      public :: icepack_step_therm2\n"
  "      public :: icepack_step_therm2, linear_itd, add_new_ice, lateral_melt\n")
icepack_expose(icepack_therm_vertical.F90
  "      public :: icepack_step_therm1\n"
  "      public :: icepack_step_therm1, thermo_vertical\n"
  "      use icepack_therm_shared, only: ferrmax, l_brine\n"
  "      use icepack_therm_shared, only: ferrmax, l_brine\n      use icepack_tl_hooks, only: icepack_tl_thermo_hook\n"
  "            call thermo_vertical(dt=dt,               aicen=aicen         (n), &\n"
  "            if (associated(icepack_tl_thermo_hook)) call icepack_tl_thermo_hook(n, aicen(n), &\n                 vicen(n), vsnon(n), Tsfc(n), zSin(:,n), zqin(:,n), zqsn(:,n), apond(n), &\n                 hpnd(n), flw, potT, Qa, rhoa, fsnow, fbot, Tbot, sss, sst, lhcoef, shcoef, &\n                 fswsfcn(n), fswintn(n), Sswabsn(:,n), Iswabsn(:,n))\n            call thermo_vertical(dt=dt,               aicen=aicen         (n), &\n")
icepack_expose(icepack_therm_mushy.F90
  "       temperature_changes_salinity, &\n       permeability\n"
  "       temperature_changes_salinity, &\n       permeability, dTemp_errmax\n"
  "  real(kind=dbl_kind), parameter :: &\n       dTemp_errmax = 5.0e-4_dbl_kind"
  "  real(kind=dbl_kind) :: &\n       dTemp_errmax = 5.0e-4_dbl_kind")
icepack_expose(icepack_therm_shared.F90
  "      real (kind=dbl_kind), parameter, public :: &\n         ferrmax = 1.0e-3_dbl_kind"
  "      real (kind=dbl_kind), public :: &\n         ferrmax = 1.0e-3_dbl_kind")
list(APPEND ICEPACK_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/../src/core/column/icepack_tl_hooks.F90)

add_library(icepack STATIC ${ICEPACK_SOURCES})
set_target_properties(icepack PROPERTIES
  Fortran_MODULE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/icepack_mod
  Fortran_PREPROCESS ON
  POSITION_INDEPENDENT_CODE ON)
target_compile_options(icepack PRIVATE ${ICEMODEL_Fortran_FP_FLAGS})
target_include_directories(icepack PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/icepack_mod>)
target_link_libraries(icepack PUBLIC OpenMP::OpenMP_Fortran)
