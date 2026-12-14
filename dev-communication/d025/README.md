# D-025 · One uniformly sampled teacher as the cohort grows

For Azadeh · TMLR Figure 2(B) · [Communication log](../log.md)

Please run **ten new jobs** on Wulver. This experiment has its own array and output directory. It can run independently of [D-024](../d024/README.md). Leave that schedule comparison unchanged.

## What we want to learn

With two learners, each learner has just one possible teacher. With twelve learners, the [R5 runs](../../results/suite/r5_uniform_sampling/) already measure the accuracy of drawing one teacher uniformly at every update. We need the same measurement at four and eight learners to see how the gap to full-peer DML changes with cohort size.

A fresh draw gives an unbiased estimate of the full-peer gradient for the current predictions. This leaves open how closely the two training procedures agree in final accuracy. The existing disagreement-based matches select teachers using their predictions. D-024's random pairs stay together for an epoch. Both change the sampling rule.

## Ten new runs

| Array IDs | Learners | Seeds | Teachers per learner at each update | Archived full-peer comparison |
|---|---:|---|---|---|
| 0–4 | 4 | 1–5 | 1 of 3 | [M3](../../results/suite/m3_cohort_scaling/) · `d001` |
| 5–9 | 8 | 1–5 | 1 of 7 | [M1](../../results/suite/m1_headline/) · `d001` |

The [manifest](runs.csv) pairs each new job with the full-peer run at the same cohort size and seed. Reuse those ten files. No additional training is needed at two or twelve learners.

**Teacher choice.** Follow the degree-one, per-update arm of [R5](../../slurm/r5_uniform_sampling.sbatch). Each learner independently draws one teacher uniformly from the other learners before every minibatch update. Multiple learners can choose the same teacher. All predictions come from the start of the update. The [launcher](launch.sbatch) uses `--arm sampled --resample step --k_matchings 1 --update_order simultaneous`, producing `unif1-step`. It disables R5's optional gradient measurements. The `match_weight` field in the CSV is unused for this arm.

**Training.** Use ResNet-32 and clean CIFAR-100 with split seed 0, 45,000 training images, 5,000 validation images and 10,000 test images. All learners see the same augmented minibatch and its labels. Train for 200 epochs with batch size 64, cross-entropy and the teacher KL loss at unit weight and temperature 1. Use Nesterov SGD with momentum 0.9 and weight decay 0.0005. Start at learning rate 0.1 and multiply it by 0.1 after epochs 60, 120 and 180. Keep the same checkout and environment for all ten runs.

## Check the archive and submit

Run from the repository root on `master` containing D-025. Record the revision and check for any changes to the [trainer](https://github.com/ikoutis/dml/blob/db9802128e55f613704c2918d479d89081a25983/src/mutual_trainer.py) since this request.

```bash
git rev-parse HEAD
module load Miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
export DML_CONDA_ENV="${DML_CONDA_ENV:-/project/ikoutis/conda_env/dml-torch}"
conda activate "$DML_CONDA_ENV"
mkdir -p results/logs results/campaign/d025_uniform_cohorts
python dev-communication/d025/report.py archive
```

Expect five validated full-peer runs at each size, with mean final accuracies of **71.7190% at K = 4** and **72.0400% at K = 8**. Resolve any discrepancy before submitting. If CIFAR-100 is missing, run `python tools/stage_data.py cifar100` on the login node.

```bash
sbatch --array=0-9%6 dev-communication/d025/launch.sbatch
```

Each task trains one cohort on a single 20 GB A100 MIG slice using the [R8 resource settings](../../slurm/r8_fixed_random_graph.sbatch). The launcher requests six CPUs, 32 GB of host RAM and 24 hours on the `gpu` partition. The six-task cap applies only to this array. Lower it to fit the slices available alongside any active D-024 jobs.

**Time estimate.** For planning, use the [D-024 estimate](../d024/runs.csv) of 4.96 slice-hours for a synchronous eight-learner job with one teacher. Scaling by learner count gives 2.48 hours for four learners, or 37.2 slice-hours for all ten jobs. Allow about **45 slice-hours** with a 20% margin. Drawing teachers every update may change the runtime. Please record the actual allocation time including retries.

## Check the runs and report back

Logs go to `results/logs/d025_<array>_<task>.log` and `.err`. Metrics and checkpoints carry the tag `d025` under `results/campaign/d025_uniform_cohorts/`. The launcher checkpoints every two epochs, uses the [requeue helper](../../slurm/requeue_lib.sh) and checks each completed CSV. For an interrupted task, check that no writer is active and the saved files are intact before resubmitting just that ID, for example `sbatch --array=3 dev-communication/d025/launch.sbatch` for task 3. Preserve inconsistent files separately before restarting the same seed.

Once all ten tasks finish, run the [analysis](report.py) from the repository root.

```bash
python dev-communication/d025/report.py final
```

The script checks all 200 epochs and uses the last row (epoch index 199). Each run contributes one observation, the mean test accuracy across learners (`100 × avg_test_acc`). Within each cohort size, `paired.csv` gives **full-peer minus one-teacher accuracy** in percentage points for each seed. Positive values favor full-peer DML. `summary.csv` reports the two means and sample standard deviations, plus the mean paired gap and its two-sided 95% Student t interval across five seeds (four degrees of freedom). Both files go in the D-025 output directory.

Please reply at the top of [the log](../log.md) citing [D-025]. Give both accuracies and the gap with its interval at each size. Link the results commit with the ten metrics files and both analysis CSVs. Include the code revision, environment, MIG profile, job IDs, actual slice-hours and any retries or deviations. Keep checkpoints local.
