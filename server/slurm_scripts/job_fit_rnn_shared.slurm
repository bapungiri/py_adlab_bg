#!/bin/bash
# Array job: shared GRU per cohort with a readout per rat, see `python ../fit_rnn_shared.py --list`.
# 69 GRU tasks = 3 iterations x (21 held-out folds + 2 whole-cohort folds), 8020 intact.
# A fold trains ~1.4M trials (~10 s/epoch on 6 CPUs, early stopping); peak memory ~1.4 GB locally
# with one cohort loaded, ~2 GB expected with all 21 rats.
# Submit from server/slurm_scripts/:
#   sbatch --array=0-7 job_fit_rnn_shared.slurm --sweep                # hidden-size sweep (8-48 units) first
#   sbatch --array=0-68 job_fit_rnn_shared.slurm --hidden-size <best>  # GRU folds
#   sbatch --array=0-20 job_fit_rnn_shared.slurm --qlearn              # Qlearn baseline, same folds
#   sbatch --array=21-22 job_fit_rnn_shared.slurm --synthetic          # recovery check (all-rat folds, it 0)
#   sbatch --array=0-20 job_fit_rnn_shared.slurm --qlearn --synthetic  # its Qlearn reference
# then merge each run (with its array job id):
#   sbatch --dependency=afterok:<jobid> --wrap "cd .. && python fit_rnn_shared.py --merge <jobid> [--qlearn] [--synthetic]"
#SBATCH --job-name=SGRU
#SBATCH --cpus-per-task=6
#SBATCH --mem=3000M
#SBATCH --time=0-12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-68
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

python ../fit_rnn_shared.py "$@"

echo "Job finished at: $(date)"
