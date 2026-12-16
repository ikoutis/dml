#!/bin/bash -l
# D-026. One A100 20 GB MIG slice per cohort, as in R8.
# Submit the nine tasks from the repository root. See README.md.
#SBATCH --job-name=dml_d026
#SBATCH --output=results/logs/d026_%A_%a.log
#SBATCH --error=results/logs/d026_%A_%a.err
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
plan=dev-communication/d026
out=results/campaign/d026_equal_weights
id=${SLURM_ARRAY_TASK_ID:?submit with --array}
[[ $id =~ ^[0-8]$ ]] || exit 2
row=$(awk -F, -v id="$id" 'NR>1 && $1!="" && $1==id {print; n++} END {if(n!=1) exit 1}' "$plan/runs.csv")
IFS=, read -r task policy seed redraw metrics archived <<< "$row"
[[ $task == "$id" ]] || exit 2
if (( id < 3 )); then
    [[ $policy == reassigned && $redraw == 1 && $seed == "$((id+1))" ]] || exit 2
else
    [[ $policy == fixed && $redraw == 0 && $seed == "$((id-2))" ]] || exit 2
fi
[[ -s $archived ]] || { echo "Missing reference $archived" >&2; exit 1; }
[[ $metrics == "$out/"*_d026_metrics.csv ]] || exit 2

module load Miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
set +u
conda activate "${DML_CONDA_ENV:-/project/ikoutis/conda_env/dml-torch}"
set -u
source slurm/requeue_lib.sh
test -d data/cifar-100-python || { echo "Stage CIFAR-100 on the login node first." >&2; exit 1; }
mkdir -p "$out"
exec 9>"results/logs/d026_lock_$id.log"
flock -n 9 || { echo "Task $id already has a writer." >&2; exit 1; }
echo "D-026 $row | job=$SLURM_JOB_ID | $(git rev-parse HEAD) | $(date -Is)"
if [[ -s $metrics ]] && (( $(wc -l < "$metrics") >= 201 )); then
    echo "Checking existing output. Training skipped."
    python "$plan/report.py" check "$id"
    exit 0
fi
python - <<'PY'
import sys, torch, torchvision, numpy
if not torch.cuda.is_available():
    sys.exit("CUDA unavailable. Refusing CPU fallback.")
print(sys.version, torch.__version__, torchvision.__version__, numpy.__version__,
      torch.version.cuda, torch.cuda.get_device_name(0),
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.2f} GiB visible")
PY
run_with_requeue python -m src.run_experiment \
    --dataset cifar100 --data_dir data --split_seed 0 --n_valid 5000 \
    --cohort resnet32:12 --arm matched --match_weight random --k_matchings 2 \
    --peel_weighting uniform --rematch_every_epochs "$redraw" --labeled_slots 0,1,2 \
    --graph complete --recency_lambda 0 \
    --update_order simultaneous --target peers --comm_accounting p2p --grad_probe_every 0 \
    --epochs 200 --batch_size 64 --eval_batch_size 500 --num_workers 4 \
    --lr 0.1 --momentum 0.9 --weight_decay 0.0005 --nesterov true \
    --lr_step 60 --lr_gamma 0.1 --kd_T 1 --kd_scale 1 --label_noise_rate 0 \
    --seed "$seed" --device cuda --output_dir "$out" --run_tag d026 \
    --checkpoint_every 2 --resume --verbose
python "$plan/report.py" check "$id"
echo "D-026 task $id complete | $(date -Is)"
