#!/bin/bash -l
# D-027. From the repository root, submit with --array=0-14%6.
#SBATCH --job-name=dml_d027
#SBATCH --output=results/logs/d027_%A_%a.log
#SBATCH --error=results/logs/d027_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --qos=high_dept_dms
#SBATCH --account=dept_dms
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100_20g:1
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@1800
#SBATCH --requeue
#SBATCH --open-mode=append

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
plan=dev-communication/d027
id=$SLURM_ARRAY_TASK_ID
[[ $id =~ ^([0-9]|1[0-4])$ ]] || { echo "Expected task 0-14" >&2; exit 2; }
printf -v out 'results/campaign/d027_lenet/task-%02d' "$id"
mkdir -p "$out"

# A stable lock per task, independent of job ID, is inherited by the trainer.
exec 9>>"$out/.writer.lock"
flock -n 9 || { echo "Another job is writing D-027 task $id" >&2; exit 1; }

module load Miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
set +u
conda activate "${DML_CONDA_ENV:-/project/ikoutis/conda_env/dml-torch}"
set -u
source slurm/requeue_lib.sh
test -d data/cifar-100-python || { echo "Stage CIFAR-100 on the login node first." >&2; exit 1; }

revision=$(git rev-parse HEAD)
printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -Is)" "$revision" \
    "$SLURM_ARRAY_JOB_ID" "$id" "$SLURM_JOB_ID" "${SLURM_RESTART_COUNT:-0}" | tee -a "$out/attempts.tsv"
echo "D-027 task $id. Verifying an existing result or training from this task's own state."
run_with_requeue python "$plan/report.py" train "$id"
python "$plan/report.py" check "$id"
echo "D-027 task $id verified at $(date -Is)"
