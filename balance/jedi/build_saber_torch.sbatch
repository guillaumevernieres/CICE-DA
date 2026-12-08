#!/bin/bash
#SBATCH --account=da-cpu
#SBATCH --qos=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=01:00:00
#SBATCH --output=build-saber-torch-%j.log
# Standalone SABER (the i-jedi bundle's develop, which has TorchBalance) with Torch, against the
# ww3/i-jedi build-2.2.0 tree that ice_var.x links. ice_var.x picks the new libsaber.so up through
# LD_LIBRARY_PATH; build-2.2.0 is not modified.
set -e
date
source /scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/ice-model/env/ursa.intel.sh
IJ=/scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/ww3/i-jedi
B=$IJ/build-2.2.0
D=/scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/ice-model/balance/jedi/build-saber-torch
export Torch_ROOT=/scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/pytorch/install-release
CXX=$(grep '^CMAKE_CXX_COMPILER:' $B/CMakeCache.txt | cut -d= -f2)
FC=$(grep '^CMAKE_Fortran_COMPILER:' $B/CMakeCache.txt | cut -d= -f2)
CC=$(grep '^CMAKE_C_COMPILER:' $B/CMakeCache.txt | cut -d= -f2)
rm -rf $D; mkdir -p $D && cd $D
ecbuild -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_C_COMPILER=$CC -DCMAKE_CXX_COMPILER=$CXX -DCMAKE_Fortran_COMPILER=$FC \
  -DTorch_ROOT=${Torch_ROOT} -DVENV_DIR=/scratch3/NCEPDEV/da/Guillaume.Vernieres/venvs/mlvb \
  -DENABLE_TESTS=OFF \
  -DCMAKE_PREFIX_PATH=$B \
  -Djedicmake_DIR=$B/jedicmake -Doops_DIR=$B/oops -Dvader_DIR=$B/vader \
  -DMPIEXEC_EXECUTABLE=srun -DMPIEXEC_NUMPROC_FLAG=-n \
  $IJ/bundle/saber
make -j 48 saber
echo EXIT=$?
date
