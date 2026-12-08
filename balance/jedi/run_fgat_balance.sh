#!/bin/bash
#SBATCH --account=da-cpu
#SBATCH --qos=batch
#SBATCH --nodes=4
#SBATCH --ntasks=192
#SBATCH --ntasks-per-node=48
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j.log
# ice_var.x 3D-FGAT with the balance, using the Torch-enabled libsaber.so (build_saber_torch.sbatch)
source /scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/ice-model/env/ursa.intel.sh >/dev/null 2>&1
ST=/scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/ice-model/balance/jedi/build-saber-torch/lib
TORCH=/scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/pytorch/install-release/lib
export LD_LIBRARY_PATH=$ST:$TORCH:$LD_LIBRARY_PATH
export OMP_NUM_THREADS=2
ulimit -s unlimited
export OMP_STACKSIZE=512M
cd ${1:-$SLURM_SUBMIT_DIR}
ldd /scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/ice-model/build/bin/ice_var.x | grep -E "libsaber|libtorch"
SECONDS=0
srun -n 192 -c 2 /scratch3/NCEPDEV/da/Guillaume.Vernieres/sandboxes/ice-model/build/bin/ice_var.x var var.yaml > var.log 2>&1
echo "var exit $? ${SECONDS}s"
