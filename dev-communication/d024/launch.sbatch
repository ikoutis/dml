#!/bin/bash -l
# D-024. One A100 20 GB MIG slice per cohort, as in R8.
# Submit the two arrays from the repository root. See README.md.
#SBATCH --job-name=dml_d024
#SBATCH --output=results/logs/d024_%A_%a.log
#SBATCH --error=results/logs/d024_%A_%a.err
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
plan=dev-communication/d024
out=results/campaign/d024_update_order
id=${SLURM_ARRAY_TASK_ID:?submit with --array}
[[ $id =~ ^[0-9]+$ ]] && (( id <= 74 )) || exit 2
row=$(awk -F, -v id="$id" 'NR>1 && $1!="" && $1==id {print; n++} END {if(n!=1) exit 1}' "$plan/runs.csv")
IFS=, read -r task K d seed arm order tag hours metrics <<< "$row"
[[ $tag == d024 && $metrics == "$out/"*_d024_metrics.csv ]] || exit 2
case "$arm" in
    dml)   args=(--arm dml --target peers) ;;
    rand1) args=(--arm matched --match_weight random --k_matchings 1
                 --rematch_every_epochs 1 --graph complete) ;;
    *) exit 2 ;;
esac

module load Miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
set +u
conda activate "${DML_CONDA_ENV:-/project/ikoutis/conda_env/dml-torch}"
set -u
source slurm/requeue_lib.sh
test -d data/cifar-100-python || { echo "Stage CIFAR-100 on the login node first." >&2; exit 1; }
mkdir -p "$out"
exec 9>"results/logs/d024_lock_$id.log"
flock -n 9 || { echo "Task $id already has a writer." >&2; exit 1; }
echo "D-024 $row | job=$SLURM_JOB_ID | $(git rev-parse HEAD) | $(date -Is)"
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
    --cohort "resnet32:$K" "${args[@]}" --update_order "$order" \
    --epochs 200 --batch_size 64 --eval_batch_size 500 --num_workers 4 \
    --lr 0.1 --momentum 0.9 --weight_decay 0.0005 --nesterov true \
    --lr_step 60 --lr_gamma 0.1 --kd_T 1 --kd_scale 1 --label_noise_rate 0 \
    --seed "$seed" --device cuda --output_dir "$out" --run_tag d024 \
    --checkpoint_every 2 --resume --verbose
python "$plan/report.py" check "$id"
echo "D-024 task $id complete | $(date -Is)"
