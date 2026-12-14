#!/bin/bash
# Submit a fit preset as a SLURM array (one session per task) plus a merge job
# that runs only after every task succeeded.
#
# usage: ./submit_fit_array.sh <preset> [cpus_per_task=6] [mem=4G] [max_concurrent]
#   e.g. ./submit_fit_array.sh sticky_p8020_intact
#        ./submit_fit_array.sh sticky_p9505 5 4G 4
#
# Only some animals (e.g. new ones), pooled with the latest saved fit:
#   ONLY="BGF11 BGF13 BGM11" ./submit_fit_array.sh sticky_b1_p9505 6 1500M
# fits just those sessions and merges them with --pool-latest (an animal in both
# keeps the new fit). ONLY names must be in the preset ('python fit_policy_wrapper.py
# --preset <p> --list').
set -e
PRESET="$1"; CPUS="${2:-6}"; MEM="${3:-4G}"; THROTTLE="${4:-}"
[ -n "$PRESET" ] || { echo "usage: $0 <preset> [cpus] [mem] [max_concurrent]"; exit 1; }
cd "$(dirname "$0")"

eval "$(/mnt/pve/Homes/conda/miniconda3/bin/conda shell.bash hook)"
conda activate bapun_conda_env
export PYTHONPATH=/mnt/pve/Homes/bapun/Codes/NeuroPy:/mnt/pve/Homes/bapun/Codes/BanditPy:/mnt/pve/Homes/bapun/Codes/py_adlab_bg:$PYTHONPATH

if [ -n "$ONLY" ]; then
    LIST=$(cd .. && python fit_policy_wrapper.py --preset "$PRESET" --list | grep -E '^[0-9]+ ')
    IDX=()
    for name in $ONLY; do
        i=$(echo "$LIST" | awk -v n="$name" '$2 == n {print $1}')
        [ -n "$i" ] || { echo "$name is not in preset $PRESET"; exit 1; }
        IDX+=("$i")
    done
    RANGE=$(IFS=,; echo "${IDX[*]}")
    N=${#IDX[@]}
    MERGE_ARGS="--pool-latest"
else
    N=$(cd .. && python fit_policy_wrapper.py --preset "$PRESET" --count | tail -1)
    [[ "$N" =~ ^[0-9]+$ ]] && [ "$N" -gt 0 ] || { echo "could not count sessions for $PRESET: $N"; exit 1; }
    RANGE="0-$((N - 1))"
    MERGE_ARGS=""
fi
RANGE="$RANGE${THROTTLE:+%$THROTTLE}"

AID=$(sbatch --parsable --array="$RANGE" --cpus-per-task="$CPUS" --mem="$MEM" \
      --job-name="Fit_${PRESET}" job_fit_policy_array.slurm "$PRESET")
MID=$(sbatch --parsable --dependency=afterok:"$AID" --job-name="Merge_${PRESET}" \
      job_fit_policy_merge.slurm "$PRESET" "$AID" $MERGE_ARGS)
echo "$PRESET: $N sessions -> array job $AID ($RANGE, $CPUS CPUs, $MEM each), merge job $MID ${MERGE_ARGS}"
