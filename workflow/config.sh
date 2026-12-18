# Cycled sea-ice DA: experiment settings (sourced by cycle.sbatch and launch.sh).
# Copy this file to make another experiment; pass its path to launch.sh.

# --- experiment ------------------------------------------------------------------------------
EXPNAME=cp07-amsr2-balance
EXPDIR=/scratch3/NCEPDEV/da/Guillaume.Vernieres/runs/ice-cycling/${EXPNAME}
SDATE=2026042206          # first cycle (window centred on it: SDATE-3h .. SDATE+3h)
EDATE=2026042218          # last cycle

# --- source of the first background, forcing, obs, ice_in and MOM restart ----------------------
# A global-workflow COMROOT: gdas.YYYYMMDD/HH/{model/ice/history,model/ice/restart,
# model/ocean/restart,conf,obs}
SRC_COMROOT=/scratch3/NCEPDEV/da/Guillaume.Vernieres/runs/gfs-dev/cp07.torchbalance.0/COMROOT/cp07.torchbalance.0
OBS_TYPES="icec_amsr2_north icec_amsr2_south"   # obs/gdas.tHHz.<type>.nc of each cycle

# --- analysis ------------------------------------------------------------------------------
DA_CONFIG=balance         # balance: B = K Sigma C Sigma^T K^T, 35 ice controls; diffusion: a, v, vs
LENGTH_SCALE=50e3         # diffusion Gaussian sigma (m)
NOUTER=3
NINNER=10
SUBGRID_FRINGE=12
EXTRA_VAR_ARGS=""         # more make_var_case.py options, e.g. "--displacement 30"

# --- model ---------------------------------------------------------------------------------
LAYOUT=16,12              # MOM_input LAYOUT; NTASKS must equal its product
MEVP_ITERATIONS=120

# --- code and environment ------------------------------------------------------------------
HOMEicemodel=/scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/ice-model
BIN=${HOMEicemodel}/build/bin
FIX_MOM6=/scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/gw-ijedi/fix/mom6/025
PYTHON_BALANCE=/scratch3/NCEPDEV/da/Guillaume.Vernieres/venvs/mlvb/bin/python   # with torch
PYTHON_PLOT=${PYTHON_BALANCE}   # with matplotlib and cartopy (post)
SABER_TORCH_LIB=${HOMEicemodel}/balance/jedi/build-saber-torch/lib
TORCH_LIB=/scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/pytorch/install-release/lib

# --- slurm -----------------------------------------------------------------------------------
ACCOUNT=da-cpu
QOS=debug
NODES=4
NTASKS=192
WALLTIME=00:30:00        # calib, var (NODES x NTASKS): the debug queue limit
PREP_WALLTIME=00:15:00   # prep and post: one task
PREP_MEM=32G
