#!/bin/bash
# Array job: cohort-pooled RNN, one (iteration, held-out rat) per task, see
# `python ../fit_rnn_pooled.py --list`. 105 tasks = 5 iterations x 21 rats (8020 intact).
# One task trains on ~300 windows (10 rats x 30) in ~10 min; peak memory ~1.5 GB locally.
# Submit from server/slurm_scripts/:
#   sbatch --array=0-104 job_fit_rnn_pooled.slurm
# then merge the partial tables (with the array job id):
#   sbatch --dependency=afterok:<jobid> --wrap "cd .. && python fit_rnn_pooled.py --merge <jobid>"
#SBATCH --job-name=PRNN
#SBATCH --cpus-per-task=6
#SBATCH --mem=2500M
#SBATCH --time=0-06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-104
#SBATCH --output=/mnt/pve/Homes/bapun/Data/logs/%x_%A_%a.out

basefolder=/mnt/pve/Homes/bapun/Data/
timestamp=$(date +"%Y%m%d_%H%M%S")
logsfolder=${basefolder}/logs
mkdir -p ${logsfolder}

find /mnt/pve/Homes/bapun/Data/logs/ -type f -name "*.out" -mtime +3 -delete
find /mnt/pve/Homes/bapun/Data/logs/ -type f -name "*.err" -mtime +3 -delete

exec > ${logsfolder}/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_${timestamp}.stream.log
exec 2>&1

echo "Job started at: $(date)"
echo "Running on node: $(hostname)"
echo "SLURM Job ID: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

eval "$(/mnt/pve/Homes/conda/miniconda3/bin/conda shell.bash hook)"
conda activate bapun_conda_env

# torch uses the task's CPUs for its intra-op threads; keep BLAS from oversubscribing
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

export PYTHONPATH=/mnt/pve/Homes/bapun/Codes/NeuroPy:/mnt/pve/Homes/bapun/Codes/BanditPy:/mnt/pve/Homes/bapun/Codes/py_adlab_bg:$PYTHONPATH

python ../fit_rnn_pooled.py "$@"

echo "Job finished at: $(date)"
