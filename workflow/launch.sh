#!/bin/bash
# Submit one step of one cycle of the cycled sea-ice DA (see cycle.sbatch). Each step is its own
# job, within the debug queue's 30 min, and submits the next step when it succeeds:
#   prep (1 task) -> [calib, first cycle only] -> var -> post (1 task, figures) and the next cycle's prep, to EDATE.
#   usage: launch.sh <config.sh> [cycle YYYYMMDDHH] [step]   (defaults: SDATE, prep)
# To resume after a failure: fix the cause, then launch.sh <config.sh> <cycle> <failed step>.
set -euo pipefail
config=$(readlink -f "${1:?usage: launch.sh <config.sh> [cycle] [step]}")
# shellcheck disable=SC1090
source "${config}"
cycle=${2:-${SDATE}}
step=${3:-prep}
here=$(dirname "$(readlink -f "$0")")
mkdir -p "${EXPDIR}/logs"
if [[ ${step} == prep || ${step} == post ]]; then
  # staging, python and figures: one task
  res=(--nodes=1 --ntasks=1 --cpus-per-task=4 --mem="${PREP_MEM}" --time="${PREP_WALLTIME}")
else
  # the MPI runs: NTASKS = the product of LAYOUT
  res=(--nodes="${NODES}" --ntasks="${NTASKS}" --ntasks-per-node=$((NTASKS / NODES))
       --cpus-per-task=2 --exclusive --mem=0 --time="${WALLTIME}")
fi
# launched from a job (the chain): not its memory request (see cycle.sbatch)
unset SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU
sbatch --parsable --job-name="ice-${step}-${cycle}" --account="${ACCOUNT}" --qos="${QOS}" \
       "${res[@]}" --output="${EXPDIR}/logs/${cycle}.${step}.%j.log" \
       "${here}/cycle.sbatch" "${config}" "${cycle}" "${step}"
