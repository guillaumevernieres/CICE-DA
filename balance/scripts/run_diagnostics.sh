#!/bin/bash
#SBATCH --account=da-cpu
#SBATCH --qos=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%j.log
# Export the TorchScript emulators of the balance and run its diagnostics on the 2026-10-21 09Z
# background (rt-spinup.2 / ice-sensitivity), from the run directory given as $1 (default: cwd); $2: optional parameter yaml.
set -euo pipefail
BAL=/scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/ice-model/balance
PY=/scratch3/NCEPDEV/da/Guillaume.Vernieres/venvs/mlvb/bin/python
RUNS=/scratch3/NCEPDEV/da/Guillaume.Vernieres/runs/ice-sensitivity
FIX=/scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/gw-ijedi/fix/mom6/025
OUT=${1:-$PWD}
CFG=${2:-}                       # optional yaml of parameter overrides
EMU=${EMU:-$BAL/emulators}
CARG=${CFG:+--config $CFG}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd "$OUT"
$PY $BAL/scripts/write_ice_balance_ts.py --out $EMU $CARG
$PY $BAL/scripts/balance_diagnostics.py \
  --bkg $RUNS/comroot/gdas.20261021/06/model/ice/restart/20261021.090000.cice_model.res.nc \
  --mom $RUNS/comroot/gdas.20261021/06/model/ocean/restart/20261021.090000.MOM.res.nc \
  --hgrid $FIX/ocean_hgrid.nc --topog $FIX/ocean_topog.nc \
  --stddev $RUNS/var_24h/gradient_all/stddev.nc \
  --increment $RUNS/var_24h/var4d_icepack/increment_0.nc \
  --emulators $EMU $CARG --out "$OUT"
