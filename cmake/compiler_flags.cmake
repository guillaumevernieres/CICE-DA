# Floating point: value-safe optimisation, so that a column gives the same answer whatever the
# OpenMP schedule or the MPI decomposition, and the Icepack columns match the reference driver
# (test/tools/icedrv) built with the same flags.
if(CMAKE_Fortran_COMPILER_ID MATCHES "Intel")
  set(ICEMODEL_Fortran_FP_FLAGS -fp-model=precise -ftz -traceback)
elseif(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
  set(ICEMODEL_Fortran_FP_FLAGS -ffp-contract=off -fno-fast-math -fbacktrace -ffree-line-length-none)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "Intel")
  set(ICEMODEL_CXX_FP_FLAGS -fp-model=precise)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set(ICEMODEL_CXX_FP_FLAGS -ffp-contract=off -fno-fast-math)
endif()
