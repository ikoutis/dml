# D-026 · Equal teacher weights under restricted label access

For Azadeh · TMLR Section 5.1, Figures 4 and 5 · [Communication log](../log.md)

The full experiment uses **one nine-task array** on Wulver. Please submit the tasks confirmed by email and keep [D-024](../d024/README.md) running as scheduled.

## Why repeat these runs?

With three of twelve learners receiving labels, does changing the two teachers each epoch help the other nine when each teacher receives half the weight? The [ring](../../slurm/r7_partial_supervision.sbatch) already uses equal weights. In the previous random runs the edge scores determined both the matchings and the relative weights of the two KL terms. We expect the broad pattern to persist, but the size of the effect is open.

Repeat the same graph draws with **`--peel_weighting uniform`**. Keep `--arm matched --match_weight random --graph complete --k_matchings 2`. Each learner now gives each of its two teachers weight 0.5 throughout the epoch. This preserves the reciprocal pairs and changes only how their predictions enter the loss. The matching files still record random edge scores. Those scores select edges and need not equal 0.5.

## Which runs?

| Array IDs | Policy | Seeds | `--rematch_every_epochs` | Matching records to reproduce |
|---|---|---|---|---|
| 0–2 | Reassign at the start of each epoch | 1–3 | 1 | [D-022](../../slurm/r7_partial_supervision.sbatch) |
| 3–8 | Draw once and keep fixed | 1–6 | 0 | [D-023](../../slurm/r8_fixed_random_graph.sbatch) |

The [manifest](runs.csv) lists the exact metrics paths. Seeds 1–3 pair the two policies on the same starting graph. Seeds 4–6 contribute only to the fixed-graph distance analysis. Reuse the three ring and three full-peer runs in the [R7 archive](../../results/suite/r7_partial_supervision/). The old random runs supply the matching records only. Keep all archived files intact.

**Training.** Use twelve ResNet-32s, synchronous updates, CIFAR-100 with the original labels, split seed 0 and the standard 45,000/5,000/10,000 train/validation/test split. All twelve see the same augmented minibatch. Only slots 0, 1 and 2 use label cross-entropy. All twelve use the peer loss at unit temperature and unit total weight. Train for 200 epochs, batch size 64, Nesterov SGD with momentum 0.9 and weight decay 0.0005. Divide the initial learning rate of 0.1 by ten after epochs 60, 120 and 180. Keep the same checkout and software environment for all nine tasks.

## Check and submit

Run from the root of the DML checkout on `master` containing D-026. The [launcher](launch.sbatch) uses the R8 and D-025 settings for a single 20 GB A100 MIG slice per task. Record the revision. The instructions were checked against [this version of the trainer](https://github.com/ikoutis/dml/blob/a5aef1e0eb7980eff0ca5a5bf67a38046cd6b7b9/src/mutual_trainer.py).

```bash
git rev-parse HEAD
module load Miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
export DML_CONDA_ENV="${DML_CONDA_ENV:-/project/ikoutis/conda_env/dml-torch}"
conda activate "$DML_CONDA_ENV"
mkdir -p results/logs results/campaign/d026_equal_weights
python dev-communication/d026/report.py archive
```

Expect mean test accuracy among the nine unlabeled learners of **59.14% on the ring and 67.54% with all peers**. Resolve any failed check before submitting. If the data are missing, run `python tools/stage_data.py cifar100` on the login node.

```bash
sbatch --array=0-8%6 dev-communication/d026/launch.sbatch
```

The cap of six applies to this array alone. Lower it to accommodate other work, including D-024. At roughly 7.5 hours per task, allow **68 MIG slice-hours** or about **81 with a 20% margin**. Six available slices would take two waves, about 15 hours plus queue time.

Each task writes to `results/campaign/d026_equal_weights/` with tag `d026`. Check `results/logs/d026_<array>_<task>.log` and `.err`. The launcher checks for CUDA, checkpoints every two epochs, uses the [requeue helper](../../slurm/requeue_lib.sh) and validates the completed run. After an interruption, confirm the original task has stopped, then resubmit only the affected ID, for example `sbatch --array=4 dev-communication/d026/launch.sbatch`. Keep a copy of any inconsistent outputs for diagnosis.

## Check and return the results

```bash
python dev-communication/d026/report.py final
```

Use the [D-026 analysis](report.py). It checks the run configuration, recorded matchings and final accuracies. To recheck a single task, use `python dev-communication/d026/report.py check 4` with its array ID. Report discrepancies in the selected edges before interpreting any comparison.

The primary comparison is **reassigned minus ring** in final mean test accuracy across the nine unlabeled learners. Compute one difference in percentage points per paired seed and a two-sided 95% Student t interval across three seeds. Report the full-peer gap and the labeled and ensemble results separately. Show fixed versus reassigned results for each paired seed, including learners with no path to a label. For distance analysis, retain unreachable learners as a separate group.

Please commit the nine metrics and nine matching CSVs plus `paired.csv`, `summary.csv` and `learners.csv`. Keep checkpoints local. Reply at the top of [the log](../log.md) citing [D-026] with the results commit, main paired estimate and interval, code revision, environment, job IDs, MIG profile, actual slice-hours, retries and any deviations.
