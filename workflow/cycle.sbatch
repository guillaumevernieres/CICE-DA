#!/bin/bash
# One step of one cycle of the cycled sea-ice DA. Submitted by launch.sh (account, qos, the step's
# resources and log file from config.sh):  cycle.sbatch <config.sh> <cycle YYYYMMDDHH> <step>
# Each step fits in the debug queue's 30 min and submits the next one when it succeeds:
#   prep  (one task) stage the background, forcing, obs and model yamls (stage_cycle.py); write
#         the var case (test/tools/make_var_case.py); copy the diffusion calibration of
#         $EXPDIR/static/<DA_CONFIG>, or, if there is none yet, submit calib before var
#   calib ice_var.x errortoolbox: the diffusion calibration, once per DA_CONFIG (it depends only
#         on the grid, the length scale and the variables of the group)
#   var   ice_var.x var: 3D-FGAT over [cycle-3h, cycle+3h], analysis at cycle-3h. Its final
#         evaluation runs the model from the analysis across the window and writes the restart at
#         cycle+3h, fcst/<cycle+3h>.cice_model.res.nc: the next background (no separate forecast);
#         one summary line in $EXPDIR/cycles.txt; then the next cycle's prep and this cycle's
#         post
#   post  (one task) figures in $EXPDIR/figures: analysis and increment maps of the cycle
#         (<cycle>/fields_<hemi>.png, plot_cycle_fields.py) and the innovations of all the cycles
#         so far against the source experiment (plot_innovations.py); off the critical path
set -euo pipefail
# A job submitted from another job inherits its environment: the prep job's SLURM_MEM_PER_NODE
# (PREP_MEM) would cap every srun step of a var job at that much memory per node (srun reads it
# as --mem), and the var tasks are OOM-killed after ~7 min. Steps get all the job's memory.
unset SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU
config=$1
cycle=$2
step=$3
# shellcheck disable=SC1090
source "${config}"
here=${HOMEicemodel}/workflow
tools=${HOMEicemodel}/test/tools

set +u
source "${HOMEicemodel}/env/ursa.intel.sh" >/dev/null 2>&1
set -u
export OMP_NUM_THREADS=2 OMP_STACKSIZE=512M
ulimit -s unlimited
if [[ ${DA_CONFIG} == balance ]]; then
  export LD_LIBRARY_PATH=${SABER_TORCH_LIB}:${TORCH_LIB}:${LD_LIBRARY_PATH}
fi
run() { srun -n "${NTASKS}" -c 2 "$@"; }
stamp() { date -u +%H:%M:%S; }
submit() { echo "$(stamp) submitted $1 $2: job $("${here}/launch.sh" "${config}" "$1" "$2")"; }

cdir=${EXPDIR}/${cycle}
# the restart at the window end, written by the var: the next cycle's background
nextbkg=${cdir}/fcst/$(date -u -d "${cycle:0:8} ${cycle:8:2} +3 hours" +%Y%m%d.%H%M%S).cice_model.res.nc
static=${EXPDIR}/static/${DA_CONFIG}
mkdir -p "${cdir}"
echo "$(stamp) cycle ${cycle}, step ${step} (${DA_CONFIG}) in ${cdir}"
SECONDS=0

case ${step} in
prep)
  bkg=$(python3 "${here}/stage_cycle.py" "${cycle}" "${EXPDIR}" "${SRC_COMROOT}" \
          --sdate "${SDATE}" --obs-types ${OBS_TYPES} --layout "${LAYOUT}" \
          --mevp-iterations "${MEVP_ITERATIONS}" --subgrid-fringe "${SUBGRID_FRINGE}" \
          --fix "${FIX_MOM6}")
  echo "$(stamp) background: ${bkg}"
  obsargs=()
  while read -r o; do obsargs+=(--obs "${o}"); done < "${cdir}/obs.txt"
  mom=$(sed -n 's/^  vertical geometry from: //p' "${cdir}/background.yaml")
  args=(--window PT6H --linear-model identity --ninner "${NINNER}" --nouter "${NOUTER}"
        --subgrid-fringe "${SUBGRID_FRINGE}" --mom-restart "${mom}" --correlation diffusion
        --length-scale "${LENGTH_SCALE}" --output-restart "${nextbkg}" --no-jb-evaluation
        "${obsargs[@]}")
  py=python3
  if [[ ${DA_CONFIG} == balance ]]; then
    args+=(--balance)
    py="env PYTHONPATH= ${PYTHON_BALANCE}"
  fi
  rm -rf "${cdir}/var" "${cdir}/fcst"
  # shellcheck disable=SC2086
  ${py} "${tools}/make_var_case.py" "${cdir}/background.yaml" "${cdir}/var" "${args[@]}" \
    ${EXTRA_VAR_ARGS} > "${cdir}/make_var_case.log"
  echo "$(stamp) var case written (${SECONDS}s)"
  if [[ -f ${static}/diffusion_hz_ice.nc ]]; then
    cp "${static}/diffusion_hz_ice.nc" "${cdir}/var/"
    echo "$(stamp) diffusion calibration from ${static}"
    submit "${cycle}" var
  else
    submit "${cycle}" calib
  fi
  ;;
calib)
  cd "${cdir}/var"
  run "${BIN}/ice_var.x" errortoolbox calib.yaml > calib.log 2>&1
  mkdir -p "${static}"
  cp diffusion_hz_ice.nc "${static}/"
  echo "$(stamp) diffusion calibration done (${SECONDS}s), saved in ${static}"
  submit "${cycle}" var
  ;;
var)
  cd "${cdir}/var"
  run "${BIN}/ice_var.x" var var.yaml > var.log 2>&1
  [[ -f ${nextbkg} ]] || { echo "var wrote no ${nextbkg}" >&2; exit 1; }
  echo "$(stamp) var done (${SECONDS}s), next background ${nextbkg}"
  python3 "${here}/cycle_summary.py" "${cycle}" "${cdir}/var" | tee -a "${EXPDIR}/cycles.txt"
  next=$(date -u -d "${cycle:0:8} ${cycle:8:2} +6 hours" +%Y%m%d%H)
  if [[ ${next} -le ${EDATE} ]]; then
    submit "${next}" prep
  else
    echo "$(stamp) last cycle (EDATE ${EDATE})"
  fi
  submit "${cycle}" post
  ;;
post)
  py="env PYTHONPATH= ${PYTHON_PLOT:-${PYTHON_BALANCE}}"
  ${py} "${here}/plot_cycle_fields.py" "${cdir}"
  ${py} "${here}/plot_innovations.py" "${EXPDIR}" "${SRC_COMROOT}" --bin-hours 2 \
    > "${EXPDIR}/figures/innovations.txt"
  echo "$(stamp) figures done (${SECONDS}s) in ${EXPDIR}/figures"
  ;;
*)
  echo "unknown step ${step} (prep, calib, var, post)" >&2
  exit 2
  ;;
esac
