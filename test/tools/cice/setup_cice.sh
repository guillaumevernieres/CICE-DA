#!/bin/bash
# Build standalone CICE6 from the UFS CICE source (the CICE of the GFS runs).
#
# Icepack: CICE's own (4954a6f in the GFS source), the one the GFS runs. This repository's pin
# (43ead563) is 25 commits older and cannot be used: this CICE calls Icepack interfaces added
# since (sea-level ponds, tr_pond_sealvl_out). ICEPACK=repo tries the pin anyway.
#
# Usage: setup_cice.sh [build dir]   (default: <repo>/build-cice)
#   UFS_CICE   CICE source (default: gw-ijedi's ufs_model.fd/CICE-interface/CICE)
#
# Result: <build dir>/case/cice (the executable). The grid and the decomposition are namelist
# settings in this CICE version, so the case's gx1 placeholder does not matter: the run's ice_in
# comes from make_cice_ice_in.py.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
B=${1:-$REPO/build-cice}
UFS_CICE=${UFS_CICE:-/scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/gw-ijedi/sorc/ufs_model.fd/CICE-interface/CICE}
source "$REPO/env/ursa.intel.sh"

mkdir -p "$B"
rsync -a --delete --exclude .git "$UFS_CICE/" "$B/src/"
ICEPACK_SRC=$UFS_CICE/icepack
if [ "${ICEPACK:-cice}" = repo ]; then
  ICEPACK_SRC=$REPO/external/icepack
  rsync -a --delete --exclude .git "$ICEPACK_SRC/" "$B/src/icepack/"
fi
{
  echo "CICE    $(git -C "$UFS_CICE" rev-parse HEAD) ($UFS_CICE)"
  echo "Icepack $(git -C "$ICEPACK_SRC" rev-parse HEAD) ($ICEPACK_SRC)"
} > "$B/VERSIONS"

# machine: Ursa with the environment of this repository (spack-stack modules already loaded)
M=$B/src/configuration/scripts/machines
cat > "$M/env.ursaijedi_intel" <<'ENV'
#!/bin/csh -f
# modules come from env/ursa.intel.sh, loaded before cice.build
setenv OMP_STACKSIZE 64M
setenv NETCDF_FORTRAN_ROOT $netcdf_fortran_ROOT
setenv ICE_MACHINE_MACHNAME ursaijedi
setenv ICE_MACHINE_MACHINFO "AMD Genoa 9654"
setenv ICE_MACHINE_ENVNAME intel
setenv ICE_MACHINE_ENVINFO "spack-stack 2.2.0 oneAPI (env/ursa.intel.sh)"
setenv ICE_MACHINE_MAKE gmake
setenv ICE_MACHINE_WKDIR /dev/null
setenv ICE_MACHINE_INPUTDATA /dev/null
setenv ICE_MACHINE_BASELINE /dev/null
setenv ICE_MACHINE_SUBMIT "sbatch"
setenv ICE_MACHINE_TPNODE 96
setenv ICE_MACHINE_ACCT da-cpu
setenv ICE_MACHINE_QUEUE "batch"
setenv ICE_MACHINE_BLDTHRDS 8
setenv ICE_MACHINE_QSTAT "squeue --jobs="
ENV
# Ursa's Macros, without -xHost (the model and its Icepack are built without it)
sed -e 's/ -xHost//g' "$M/Macros.ursa_intel" > "$M/Macros.ursaijedi_intel"

rm -rf "$B/case"
cd "$B/src"
./cice.setup -m ursaijedi -e intel --case "$B/case" -g gx1 -p 48x1
cd "$B/case"
sed -i -e "s|^setenv ICE_RUNDIR .*|setenv ICE_RUNDIR $B/case/run|" cice.settings
./cice.build
ls -l "$B/case/run/cice"
