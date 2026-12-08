#!/bin/bash
# M6: 48-h forecasts with analytic forcing, this model against standalone CICE.
#
# Usage: run_analytic.sh <comroot> <cycle YYYYMMDDHH> <rundir> [hours]
#   Inside a compute allocation (or set JOBID=<allocation> to run with srun --overlap).
#   Needs build/bin/ice_forecast.x and build-cice/case/run/cice (test/tools/cice/setup_cice.sh).
#
# Steps (each skipped when its output exists):
#   1. forcing:  make_analytic_forcing.py (grid from the cycle's + 6 h CICE history)
#   2. runs:     this model (columns, freedrift, mevp) and CICE (thermo, matched, gfs), 48 tasks
#                each, two at a time
#   3. compare:  compare_forecast.py -> <rundir>/compare.json, compare.txt
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
comroot=$1; cycle=$2; rundir=$(mkdir -p "$3" && cd "$3" && pwd); hours=${4:-48}
source "$REPO/env/ursa.intel.sh"
export OMP_NUM_THREADS=1
day=${cycle:0:8}; hh=${cycle:8:2}
cdir=$comroot/gdas.$day/$hh
t0=$(date -u -d "${day} ${hh}:00 3 hours" +%Y%m%d.%H%M%S)
restart=$cdir/model/ice/restart/$t0.cice_model.res.nc
gridfile=$cdir/model/ice/history/gdas.t${hh}z.inst.f006.nc
forcing=$rundir/forcing
launch() { if [ -n "$JOBID" ]; then srun --jobid="$JOBID" --overlap -n 1 -c 1 "$@"; else "$@"; fi; }

# 1. forcing
if [ ! -f "$forcing/analytic_fields.yaml" ]; then
  python3 "$HERE/make_analytic_forcing.py" "$gridfile" "$forcing" \
    --start "$(date -u -d "${day} ${hh}:00 3 hours" +%Y-%m-%dT%H:%M:%SZ)" --hours "$hours"
fi

# 2. runs
model() {
  local cfg=$1 name=analytic_$1
  [ -f "$rundir/$name.done" ] && return
  python3 "$HERE/make_analytic_yaml.py" "$comroot" "$cycle" "$forcing" "$cfg" "$rundir" 8,6 \
    --hours "$hours" > /dev/null
  (cd "$rundir" && launch /usr/bin/time -f "%e s wall" mpiexec -n 48 \
     "$REPO/build/bin/ice_forecast.x" "$rundir/$name.yaml" > "$name.log" 2>&1 \
     && touch "$name.done"; tail -n 1 "$name.log")
}
cice() {
  local v=$1 d=$rundir/cice_$1
  [ -f "$d/done" ] && return
  rm -rf "$d"
  python3 "$HERE/cice/make_cice_ice_in.py" "$cdir/conf/ufs.ice_in" "$restart" "$forcing" "$d" "$v" \
    --hours "$hours" > /dev/null
  (cd "$d" && launch /usr/bin/time -f "%e s wall" mpiexec -n 48 "$REPO/build-cice/case/run/cice" \
     > cice.log 2>&1 && grep -q "CICE COMPLETED SUCCESSFULLY" ice_diag.d && touch done; \
   echo "cice_$v: $(tail -n 1 cice.log)")
}
model columns & cice thermo & wait
model freedrift & cice matched & wait
model mevp & cice gfs & wait

# 3. compare
python3 "$HERE/compare_forecast.py" "$rundir" "$gridfile" "$restart" "$rundir/compare.json" \
  > "$rundir/compare.txt"
echo "run_analytic.sh: done, $rundir/compare.txt"
