#!/bin/bash
# Configure and build the ice model against an existing i-JEDI bundle build.
# Usage: ./build.sh [build_dir]
#   IJEDI_BUILD   i-JEDI bundle build tree (default: the ww3 sandbox build)
#   NJOBS         make parallelism (default 8)
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env/ursa.intel.sh"
IJEDI_BUILD=${IJEDI_BUILD:-/scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/ww3/i-jedi/build-2.2.0}
B=${1:-$HERE/build}
mkdir -p "$B"
cd "$B"
if [ ! -f CMakeCache.txt ]; then
  ecbuild -DCMAKE_BUILD_TYPE=RelWithDebInfo \
          -DCMAKE_C_COMPILER=mpiicx -DCMAKE_CXX_COMPILER=mpiicpx -DCMAKE_Fortran_COMPILER=mpiifx \
          -DCMAKE_PREFIX_PATH="$IJEDI_BUILD" \
          -Dvader_DIR="$IJEDI_BUILD/vader" -Doops_DIR="$IJEDI_BUILD/oops" -Dmist_DIR="$IJEDI_BUILD/mist" \
          -Dijedi_DIR="$IJEDI_BUILD/ijedi" \
          -DBUILD_TESTING=ON "$HERE"
fi
make -j "${NJOBS:-8}"
