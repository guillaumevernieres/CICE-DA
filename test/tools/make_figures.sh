#!/bin/bash
# Figures of the validation (written outside version control, to <rundir>/figures).
# Usage: make_figures.sh <comroot> <rundir> <build_test_dir> [python with matplotlib]
#   The M6 figures are made when <rundir>/analytic/run48/compare.json exists (run_analytic.sh).
set -e
comroot=$1; rundir=$2; testdir=$3
py=${4:-/scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/simple-ice/.venv/bin/python}
here=$(cd "$(dirname "$0")" && pwd)
out=$rundir/figures
mkdir -p "$out"
run() { env -i HOME="$HOME" PATH=/usr/bin:/bin "$py" "$@"; }
for c in 2026042518 2026050318 2026050812 2026051212; do
  run "$here/plot_cycle.py" "$comroot" $c "$rundir" columns,freedrift,mevp "$out/cycle_$c.png"
done
run "$here/plot_velocity.py" "$comroot" 2026050318 "$rundir" mevp "$out/velocity_2026050318.png"
run "$here/plot_summary.py" "$rundir" "$testdir" "$out"
an=$rundir/analytic/run48
if [ -f "$an/compare.json" ]; then
  run "$here/plot_forecast.py" "$an" \
    "$comroot/gdas.20260503/18/model/ice/history/gdas.t18z.inst.f006.nc" "$out"
  ice=$comroot/gdas.20260503/18/model/ice
  run "$here/animate_forecast.py" "$an" "$ice/history/gdas.t18z.inst.f006.nc" \
    "$ice/restart/20260503.210000.cice_model.res.nc" "$out/aice_mevp_vs_cice_gfs.gif"
fi
