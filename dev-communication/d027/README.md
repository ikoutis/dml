# D-027 · LeNet reruns for Appendix F.3

For Azadeh · [Communication log](../log.md) · [15 runs](runs.csv) · [Launcher](launch.sbatch) · [Validation](report.py) · [Analysis](outcomes.py)

Please rerun **15 of the original 45 LeNet cohorts** on Wulver. Each affected D-013 file has two final records for the same seed. In three full-peer files they disagree about whether all twelve learners finish at chance. We cannot identify a unique outcome from the row order. The affected runs were selected solely by the presence of duplicate epochs.

Use the new result for each of these 15 cells regardless of its accuracy. Retain the other 30 D-013 runs. Leave all original CSVs and checkpoints intact. The ring run used in the timing example is among the 30 retained runs.

## Which runs

| D-027 task IDs | D-013 task IDs | Teacher assignment | Seeds |
|---|---|---|---|
| 0–4 | 40–44 | All eleven peers | 1–5 |
| 5 | 21 | Prism | 2 |
| 6–9 | 31–34 | Six fixed pairs | 2–5 |
| 10–14 | 35–39 | Three disjoint cliques of four | 1–5 |

The [manifest](runs.csv) gives both filenames for each cell. The task numbers are local to D-027. The five longer full-peer jobs come first.

Each task repeats the [original training protocol](../../slurm/m7l_lenet.sbatch) with twelve LeNet-5 learners without BatchNorm. Use the original CIFAR-100 labels, split seed 0, 45,000 training images, 5,000 validation images and 10,000 test images. Train for 200 epochs with simultaneous updates, minibatches of 64, unit temperature and equal teacher weights. Nesterov SGD starts at 0.1 with momentum 0.9 and weight decay 0.0005. The learning rate drops by a factor of ten after epochs 60, 120 and 180. Keep the same revision and software environment throughout the array.

## Check the archive and submit

Run the following from the DML repository root on `master` containing D-027, or apply the D-027 files to [the trainer revision used for these checks](https://github.com/ikoutis/dml/commit/fb2b108953bc17ef824cfd1a0f92c909fba35dc4). The archive check reads the original CSVs without modifying them.

```bash
git rev-parse HEAD
module load Miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
export DML_CONDA_ENV="${DML_CONDA_ENV:-/project/ikoutis/conda_env/dml-torch}"
conda activate "$DML_CONDA_ENV"
mkdir -p results/logs
python dev-communication/d027/report.py archive
python dev-communication/d027/report.py plan
```

The check should find **30 intact files and 15 with repeated epochs**. The plan prints all 15 commands without starting them. If the archive differs, please send the failing filename before proceeding. Stage CIFAR-100 with `python tools/stage_data.py cifar100` on the login node if needed.

Submit this array once. Only use the D-027 launcher, which holds a separate writer lock for each task.

```bash
sbatch --array=0-14%6 dev-communication/d027/launch.sbatch
```

Each task requests one 20 GB A100 MIG slice and six CPU cores, as in D-026. The original runs used 10 GB slices. Multiplying the median epoch time of each affected log by 200 and summing gives about 24 slice-hours. Allow **about 29 slice-hours** with a 20% margin, or roughly 5–6 hours with six available slices, excluding queue time. Actual times may differ on the new profile.

## Checkpointing and recovery

Each task writes only to its own directory under `results/campaign/d027_lenet/`, using tag `d027`. Logs are in `results/logs/d027_<array>_<task>.log` and `.err`. Each `attempts.tsv` records the start time, revision, array ID, task ID, job ID and restart count. The launcher checks CUDA availability, checkpoints every ten epochs, and uses the [requeue helper](../../slurm/requeue_lib.sh). It validates and skips a completed run on resubmission.

If a task stops, confirm that the prior job has exited before resubmitting only that ID, for example `sbatch --array=5 dev-communication/d027/launch.sbatch`. A partial run can resume from its own checkpoint. If the validator reports repeated epochs, inconsistent files or a missing checkpoint, preserve the task directory for diagnosis. Please do not combine attempts or edit rows by hand.

A cohort that finishes at chance is a valid outcome. Keep runs with nonfinite training loss when all required accuracy measurements are present. Do not rerun a completed task on the basis of accuracy or loss.

## Validate and report

```bash
# Example for the prism task
python dev-communication/d027/report.py check 5
# Once all 15 have finished
python dev-communication/d027/report.py final
```

Each replacement must have exactly one record for each epoch 0–199 in order. The final check combines the 15 replacements with the 30 retained files. It recomputes Figure F.1 and Table F.3 from one endpoint per method and seed. It does not require the counts to match the earlier draft.

- `summary.csv` gives the number of whole-cohort collapses out of five, the number of runs with survivors, and the accuracy difference from independent training for each of the nine methods.
- `learners.csv` gives all 540 learner endpoints, their source files and failure indicators, including a separate indicator for nonfinite final training loss. A learner fails at exactly 1% final test accuracy. All twelve must fail for a cohort to collapse. The first epoch of persistent chance accuracy on a collapsed ring is one-based.
- Survivor accuracy is averaged within each run and then across runs with survivors. Every contributing run receives equal weight. A missing estimate stays blank if all five cohorts collapse.

Please commit the 15 new metrics CSVs, the attempt records and both summaries. Keep the checkpoints and locks local. From the repository root, the intended result files can be staged with

```bash
git add results/campaign/d027_lenet/task-*/{*_d027_metrics.csv,attempts.tsv} \
        results/campaign/d027_lenet/{summary,learners}.csv
git diff --cached --stat
```

Please reply at the top of [the log](../log.md) citing D-027. Include the results commit, overall collapse count, counts by method and full-peer survivor difference from independent training. Note the training revision, job IDs, MIG profile, package versions, slice-hours, retries and any deviations.
