# D-024 · Does the advantage of synchronous updates persist with more learners?

**For Azadeh · 13 December 2026 · Planned R4 follow-up for TMLR Section 3**

Please run **75 new 200-epoch training jobs** and reuse **35 archived runs**. Each job trains a whole ResNet-32 cohort on one 20 GB A100 MIG slice. The [manifest](runs.csv) specifies every input and output. The [launcher](launch.sbatch) selects only the new jobs. The [analysis](report.py) checks the archive before launch and computes the paired comparisons after training.

## What we want to learn

In a sequential sweep, each learner refreshes its prediction after it updates. Later learners can use that prediction on the same minibatch. If fresher predictions help, the sweep could improve accuracy. Our first five seeds gave the following results. Positive differences favor **synchronous** updates.

| Learners | Teachers per learner | Sequential accuracy | Synchronous accuracy | Difference in percentage points, paired 95% CI |
|---:|---|---:|---:|---:|
| 2 | Sole peer | 70.96% | 70.95% | −0.01 [−0.63, +0.61] |
| 8 | All 7 | 71.57% | 72.04% | +0.47 [+0.18, +0.77] |
| 8 | One rotating peer | 71.35% | 71.44% | +0.10 [−0.25, +0.44] |

**Primary comparison.** With 12 learners, each learning from all 11 peers, estimate the change in final mean accuracy when we replace the sequential sweep with synchronous updates. Use all ten planned pairs. The working prediction is a positive difference, and the interval is two-sided.

**Replication and precision.** Repeat both eight-learner comparisons on five fresh seeds. Add ten pairs at two learners, where the original interval was widest. If the observed standard deviations hold, the approximate 95% half-widths fall from 0.30 to 0.17 points for eight learners with all peers, from 0.35 to 0.20 with one rotating peer, and from 0.62 to 0.28 for two learners. These are planning estimates. We have no paired variance estimate yet at 12.

**Does teacher selection matter?** At eight learners, the schedule effect was 0.3785 points larger with all peers than with one rotating peer. The paired 95% interval was [−0.0173, +0.7743]. Estimate that difference directly at both eight and twelve learners. Pairing each learner with one peer also changes which predictions it sees over time, so this comparison alone cannot isolate teacher count as the cause.

## Which jobs to run

A seed identifies one cohort initialization and minibatch order within a given cohort size. Each pair compares the two schedules at the same seed. Use that seed across both teacher choices as well.

| K | Teacher choice | Reuse synchronous | Reuse sequential | New synchronous | New sequential | New jobs | Est. MIG slice-hours |
|---:|---|---|---|---|---|---:|---:|
| 12 | All 11 | 1–5 | — | 6–10 | 1–10 | 15 | 226.1 |
| 8 | All 7 | 1–5 | 1–5 | 6–10 | 6–10 | 10 | 63.6 |
| 8 | One rotating | 1–5 | 1–5 | 6–10 | 6–10 | 10 | 57.6 |
| 12 | One rotating | — | — | 1–10 | 1–10 | 20 | 172.8 |
| 2 | Sole peer | 1–5 | 1–5 | 6–15 | 6–15 | 20 | 30.1 |
| | **Total** | **20** | **15** | **35** | **40** | **75** | **550.2** |

The entries in the four schedule columns are **seed ranges**. At two learners the sole peer is always the same. There is no separate rotating condition. The complete design has 55 pairs. Keep these seed counts fixed regardless of interim accuracy. If resources run out, report the missing task IDs and resume those IDs when possible.

**Archive selection.** Blank task IDs in the manifest mean reuse. For synchronous runs, use [R1](../../results/suite/r1_pairs/) at two learners and [M1](../../results/suite/m1_headline/) at eight. Their sequential counterparts are in [R4](../../results/suite/r4_update_order/). All carry `d001`. Use the five [M7](../../results/suite/m7_topology/) `d011` synchronous full-peer runs at twelve learners. M3 repeats those seed numbers and contributes no additional pairs. The brief R5b probes and runs with independent per-minibatch draws do not implement this protocol. Preserve all archived files.

### MIG time budget

Plan for **about 550 MIG slice-hours** across the 75 new jobs. Allow **660 slice-hours** for variation, checkpointing and retries. One slice-hour means one 20 GB A100 slice occupied for one hour. With four initial tasks followed by up to six tasks at a time, expect roughly **4¼ days** if slices are continuously available. Queueing and the pause to check the first four jobs add to elapsed time.

The [six R8 runs](../../results/suite/r7_partial_supervision/) tagged `d023` averaged 7.44 hours (7.21–7.76) over 200 epochs, using the sum of `epoch_seconds`. For comparison, the five [M7 fixed-pair runs](../../results/suite/m7_topology/) labeled `topo-clusters2` averaged 6.03 hours. Both trained 12 ResNet-32 learners. R8 gave two fixed teachers per learner and labels to three learners. M7 gave one fixed teacher and labels to all twelve. The timing ratio therefore reflects differences in both hardware and training.

For planning, we multiplied the [original per-job estimates](https://github.com/ikoutis/dml/blob/ef9bea961309eb84f65439787d3a821bc8b95e1d/dev-communication/d024/runs.csv) by 7.4444 / 6.0295 ≈ 1.235. The largest uncertainty is the sequential sweep with all 11 peers. Use the first four jobs below to replace the twelve-learner estimates with D-024 timings.

## What stays fixed

Use the trainer on `master` as reviewed at [7ac10ee](https://github.com/ikoutis/dml/tree/7ac10ee6b049b5149fb4a3575428b8861c3cb164). Keep the same checkout and environment for the entire batch. The [R4 launcher](../../slurm/r4_update_order.sbatch) documents the earlier protocol. It writes to the old directory, so use the D-024 launcher below.

- **Data.** Clean CIFAR-100, split seed 0, 45,000 training images, 5,000 validation images and 10,000 test images. Every learner receives the labels and the same augmented minibatch. Keep the [standard crop, horizontal flip and normalization](../../src/data.py).
- **Optimization.** ResNet-32 throughout, batch size 64, evaluation batch size 500, four data workers, 200 epochs. Use Nesterov SGD with momentum 0.9, weight decay 0.0005 and initial learning rate 0.1. Multiply the learning rate by 0.1 after 60, 120 and 180 epochs. Every minibatch uses cross-entropy plus the mean peer KL loss with unit weight and temperature 1.
- **Teacher choice.** For all peers use `--arm dml --target peers`. For one rotating peer use `--arm matched --match_weight random --k_matchings 1 --rematch_every_epochs 1 --graph complete`. Draw one random perfect matching at the start of each epoch and keep it throughout that epoch. Each pair teaches in both directions. The `sampled` arm draws independently and would change the experiment.
- **Schedule.** Use `--update_order simultaneous` for synchronous updates and `--update_order sequential` for the sweep. Keep the [trainer](../../src/mutual_trainer.py) unchanged. Both schedules start from predictions on the current batch. Synchronous updates keep the detached predictions fixed. The sweep refreshes each learner's detached prediction immediately after its step, in slot order. Its extra forward pass also updates BatchNorm running statistics. The comparison measures both schedules as implemented. It cannot attribute the difference solely to prediction freshness.

## How to run on Wulver

Run all commands from the **repository root** on a checkout of `master` containing D-024. Record the commit. Check for any trainer changes since the reviewed version before submitting. The launcher uses the [R8 resource settings](../../slurm/r8_fixed_random_graph.sbatch) on the `gpu` partition. Each task requests `--gres=gpu:a100_20g:1`, six CPUs, 32 GB of host RAM and a 24-hour time limit on account `dept_dms` with QoS `high_dept_dms`. Keep the same slice type for both schedules. The launcher writes the CUDA device name and visible memory to the job log.

### 1. Check the archive and stage the data on the login node

```bash
git rev-parse HEAD
git diff 7ac10ee6b049b5149fb4a3575428b8861c3cb164 -- src slurm/requeue_lib.sh
module load Miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
export DML_CONDA_ENV="${DML_CONDA_ENV:-/project/ikoutis/conda_env/dml-torch}"
conda activate "$DML_CONDA_ENV"
mkdir -p results/logs results/campaign/d024_update_order
python dev-communication/d024/report.py archive
python tools/stage_data.py cifar100
```

Expect 35 validated runs and four estimates matching the three rows and the eight-learner interaction above. Resolve any mismatch before launching. The [manifest](runs.csv) assigns array IDs as follows.

| Task IDs | K | Teacher choice | Schedule | Seeds |
|---|---:|---|---|---|
| 0–4 | 12 | All 11 | Sequential | 1–5 |
| 5–9 / 10–14 | 8 | All 7 | Synchronous / sequential | 6–10 |
| 15–19 / 20–24 | 8 | One rotating | Synchronous / sequential | 6–10 |
| 25–29 / 30–34 | 12 | All 11 | Synchronous / sequential | 6–10 |
| 35–44 / 45–54 | 12 | One rotating | Synchronous / sequential | 1–10 |
| 55–64 / 65–74 | 2 | Sole peer | Synchronous / sequential | 6–15 |

### 2. Validate the largest cohort before submitting the rest

Start with seed 6 at twelve learners under both schedules and both teacher choices. These four 200-epoch runs count toward the 75. Task 30 runs the sequential sweep with all 11 peers. Check that it fits on a single 20 GB slice. Record the array ID returned by `sbatch`.

```bash
sbatch --array=25,30,40,50%4 dev-communication/d024/launch.sbatch
```

Once all four finish, check the device and memory in their logs and run the command below. It verifies epochs 0–199, the training settings and the same reciprocal pairs in each epoch across schedules. It also prints the four observed training times and updates the budget for all 35 twelve-learner jobs. The two- and eight-learner estimates stay fixed.

```bash
python dev-communication/d024/report.py check 25 30 40 50
```

If a job runs out of memory, preserve the logs and report its task ID before proceeding. Keep batch size 64 and the full cohort intact. After a successful check, release the other 71 tasks regardless of the observed accuracies.

```bash
sbatch --array=0-24,26-29,31-39,41-49,51-74%6 dev-communication/d024/launch.sbatch
```

The `%6` cap lets up to six tasks run concurrently on six MIG slices. Lower it if fewer slices are available. Keep task numbers unchanged. Every new run uses `--run_tag d024` under `results/campaign/d024_update_order/`. Logs are `results/logs/d024_<array>_<task>.log` and `.err`. The launcher checks CUDA availability and uses [the existing requeue helper](../../slurm/requeue_lib.sh) with checkpointing every two epochs and `--resume`.

### 3. Recover failed tasks and verify completion

Check `squeue` before resubmitting. For each array, set `ARRAY_ID` to its job number and record the accounting output.

```bash
sacct -X -D -j "$ARRAY_ID" --format=JobID%26,State,Elapsed,ElapsedRaw,AllocTRES%80,ExitCode
```

Sum `ElapsedRaw` across the allocated task attempts, including retries, and divide by 3,600 to get actual MIG slice-hours. Count each allocation once and exclude job steps. Replace `ID` below with the failed task number. Use one writer per task. For an interrupted run with the same configuration and an intact CSV prefix, resubmit just its ID with `sbatch --array=ID dev-communication/d024/launch.sbatch`. A run interrupted before its first checkpoint starts again at epoch 0. A final checkpoint cannot reconstruct missing earlier rows. If files disagree, preserve the affected run's files in a separate directory and restart that exact task cleanly. Record all retries, hardware changes and deviations. Keep checkpoints local.

## Analysis and reply

After the arrays finish, run the final analysis from the repository root.

```bash
python dev-communication/d024/report.py final
```

The script requires all 110 metrics files and checks the matching histories. It reports failing IDs if validation fails. A successful run writes `paired.csv` and `summary.csv` to `results/campaign/d024_update_order/`. The old [R4 analysis](../../analysis/r4_update_order.py) uses the opposite sign and selects only the original three comparisons.

1. For each run use `100 × avg_test_acc` at epoch 199, the mean final test accuracy across learners. Each seed supplies one observation. Exclude best-checkpoint and ensemble accuracy from this analysis.
2. Within each seed and teacher choice compute **Δ = synchronous − sequential** in percentage points. At eight and twelve learners also compute **I = Δ<sub>all peers</sub> − Δ<sub>one rotating peer</sub>** using the four runs with the same seed. A positive I means the synchronous advantage is larger with all peers.
3. Report the mean, sample standard deviation, signs and two-sided 95% paired Student interval across seeds for each contrast. The half-width is `t(0.975, n−1) × SD / sqrt(n)`. Use the interval for I to assess the difference between teacher choices. Overlap with zero leaves direction unresolved. Equivalence would require a prespecified tolerance.
4. Show the full sample, seeds 1–5 and seeds 6 onward separately. At twelve learners, the full-peer pairs for 1–5 combine archived synchronous and new sequential runs. The 6–10 comparison trains both sides together. At eight learners, 6–10 provide an independent replication of the pattern that motivated this experiment. At two learners the new pairs are 6–15. Treat secondary intervals as descriptive, without multiple-comparison adjustment.

**Please reply at the top of [the log](../log.md) citing [D-024].** Link the result commit or branch containing the new metrics, rotating matches and two analysis CSVs. Include the code revision, environment, MIG profile, job IDs, actual slice-hours including retries and any missing or repeated tasks. Lead with the twelve-learner result. Say whether the fresh eight-learner seeds reproduce the original pattern, how precise the two-learner estimate is, and whether the difference between teacher choices is resolved at either size. Report the outcome even if it goes against the prediction. Single-slice training times document compute cost only. Distributed speedup would require a separate measurement.

## Status

**14 December 2026.** Wulver checkout at `fc2633b`, no changes to `src` since `7ac10ee`. CIFAR-100 staged.

- **Pilot submitted:** job `1780022`, tasks 25, 30, 40, 50 (seed 6, twelve learners), QoS `high_dept_dms`, one `a100_20g` slice each.
- **Pending (`Priority`):** all 16 `a100_20g` slices are held by another user's jobs. Slurm estimates a start on 15 December at 19:04.
- **Archive check:** `report.py archive` fails on the cluster's Python 3.11, because argparse rejects an empty `ids` list when `choices` is set. The same check on this commit elsewhere validated 35 runs and reproduced the four estimates. Fixed in `report.py` by validating task IDs manually. `check` with task IDs was unaffected.
- **Next:** run `report.py check 25 30 40 50` after the pilot, then release the remaining 71 tasks.
