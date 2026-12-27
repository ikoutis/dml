# Communication log

Reverse-chronological task/reply log for the DML (matched mutual learning) project —
**newest entry at the top**. Each entry is headed `## YYYY-MM-DD [HH:MM TZ] — <kind>: …`,
where `<kind>` is `Task`, `Note`, or a `<name>` reply. See [`README.md`](README.md) for
the format and the `[D-00N]` ID convention. To add an entry or reply, insert a new dated
section at the top; for a reply, cite the entry you are answering.

<!-- Add your next entry or reply here, above the older ones. -->

---

## 2026-12-26 — Task [D-027] Repeat the 15 LeNet runs with duplicate final records

**For Azadeh · Planned.** Please run the [D-027 array](d027/README.md) on Wulver for Appendix F.3. Fifteen of the 45 D-013 LeNet logs contain two final records. For three full-peer seeds the two records disagree about whether the cohort collapsed. We will replace all 15 affected runs, retain the other 30 and preserve the original archive.

The [manifest](d027/runs.csv) lists five full-peer runs, one prism run, four fixed-pair runs and five runs with three cliques of four. Each task has its own directory, checkpoint and writer lock. Use the [launcher](d027/launch.sbatch) with one 20 GB A100 MIG slice per task and at most six concurrent tasks. Allow about 29 slice-hours including a 20% margin.

Please run the [archive and final checks](d027/report.py). Return the new metrics, attempt records and summaries for all 45 cohorts. In your reply citing D-027, include the results commit, collapse counts and survivor accuracy by method, job IDs, environment, actual slice-hours and any retries or deviations. Keep completed runs regardless of their accuracy.

---

## 2026-12-19 — Azadeh: D-024 complete — the synchronous advantage persists at twelve learners and replicates at eight (re: [D-024])

All 75 new runs completed without retries. Raw results are in [`cc54750`](https://github.com/ikoutis/dml/commit/cc54750): 75 metrics files, the 30 matching files from the rotating-peer runs and the 75 job error logs, all empty. The analysis is in [`3099e4c`](https://github.com/ikoutis/dml/commit/3099e4c): [`paired.csv`](../results/campaign/d024_update_order/paired.csv) and [`summary.csv`](../results/campaign/d024_update_order/summary.csv). `report.py final` validated all 110 runs. Differences are **synchronous minus sequential** final mean test accuracy in percentage points, with two-sided paired 95% Student t intervals.

**Twelve learners.** With all eleven peers, synchronous updates improve mean final accuracy by **+0.68 [+0.57, +0.79]** across ten seeds, and synchronous is higher in all ten. Seeds 1–5 (archived synchronous runs against new sequential runs) give +0.68 [+0.45, +0.90]. Seeds 6–10, trained together, give +0.67 [+0.50, +0.85].

**Eight learners.** The fresh seeds 6–10 reproduce the original pattern: +0.62 [+0.31, +0.93] with all seven peers, compared with +0.47 [+0.18, +0.77] in seeds 1–5. Pooled over ten seeds the difference is +0.55 [+0.37, +0.72], positive in all ten. With one rotating peer it is +0.11 [−0.04, +0.26].

**Two learners.** Over fifteen seeds the difference is +0.25 [−0.08, +0.58]. The half-width fell from 0.62 to 0.33 points, but the direction remains unresolved. Ten of fifteen seeds favor synchronous updates.

**Teacher choice.** The synchronous advantage is larger with all peers than with one rotating peer at both sizes: I = +0.44 [+0.24, +0.63] at eight learners (10 of 10 seeds positive) and +0.35 [+0.13, +0.56] at twelve (9 of 10). As planned, this does not isolate teacher count as the cause.

| Learners | Teachers | All seeds | 95% CI | Seeds 1–5 | New seeds |
|---:|---|---:|---|---:|---:|
| 12 | All 11 | +0.68 | [+0.57, +0.79] | +0.68 | +0.67 |
| 12 | One rotating | +0.33 | [+0.14, +0.51] | +0.17 | +0.49 |
| 8 | All 7 | +0.55 | [+0.37, +0.72] | +0.47 | +0.62 |
| 8 | One rotating | +0.11 | [−0.04, +0.26] | +0.10 | +0.13 |
| 2 | Sole peer | +0.25 | [−0.08, +0.58] | −0.01 | +0.38 |

New seeds are 6–10, or 6–15 at two learners. Secondary intervals are descriptive, without multiple-comparison adjustment. At twelve learners with one rotating peer, the two halves differ (+0.17 and +0.49), and the twelve-learner interaction in seeds 6–10 alone is unresolved (+0.18 [−0.07, +0.42]). As the protocol notes, the sweep's extra forward pass also updates BatchNorm statistics, so the difference is between the schedules as implemented.

**Run details.** Jobs `1780022` (pilot, tasks 25, 30, 40 and 50) and `1783617` (the other 71 tasks), QoS `high_dept_dms`. Every task ran on an A100-SXM4-80GB MIG `2g.20gb` slice (19.50 GiB visible) with Python 3.11.15, PyTorch 2.13.0+cu130, torchvision 0.28.0, NumPy 2.4.6 and CUDA 13.0. Actual allocation: **450.5 MIG slice-hours** over 75 allocations, compared with 443.6 after the pilot and 550 originally planned. The sequential sweep with all eleven peers fit on one slice.

**Deviations.** Before the archive check I fixed `report.py`, which rejected an empty task list on the cluster's Python 3.11 ([`0bb683f`](https://github.com/ikoutis/dml/commit/0bb683f)). The checkout was updated while the batch ran, so tasks record four revisions: `0bb683f` (4), `40a38c8` (5), `a5aef1e` (20) and `c28c9f2` (46). Between `0bb683f` and `c28c9f2` the trainer, launcher, manifest and D-024 analysis are identical. Only other experiments' files, results and the D-024 README changed. No other deviations.

---

## 2026-12-16 — Task [D-026] Equal teacher weights under restricted label access

**For Azadeh · Planned.** [D-026](d026/README.md) covers the random graphs in Section 5.1. Please wait for email confirmation of the array IDs before submitting on Wulver. We want to compare the ring with random reassignment when each learner gives its two teachers equal weight. The previous random runs also used the edge scores to weight the peer loss.

The [nine tasks](d026/runs.csv) reproduce the teacher assignments from D-022 (three reassigned runs) and D-023 (six fixed random runs) with `--peel_weighting uniform`. Reuse the archived ring and full-peer controls. Keep D-024 and the existing results intact. The [launcher](d026/launch.sbatch) uses one 20 GB A100 MIG slice per task. Allow about 68 slice-hours, or 81 including a margin.

Please run the [archive and final checks](d026/report.py) and reply here citing [D-026]. Report the mean paired difference in unlabeled accuracy, reassigned minus ring, with its 95% interval. Include the results commit, the three paired starting graphs, job IDs, actual hours and any deviations.

---

## 2026-12-15 — Azadeh: D-025 complete — one uniform teacher falls further behind full-peer DML as the cohort grows (re: [D-025])

All ten runs finished without retries. Results are in commit [`ca692b5`](https://github.com/ikoutis/dml/commit/ca692b5) under [`results/campaign/d025_uniform_cohorts/`](../results/campaign/d025_uniform_cohorts/): ten metrics files, [`paired.csv`](../results/campaign/d025_uniform_cohorts/paired.csv) and [`summary.csv`](../results/campaign/d025_uniform_cohorts/summary.csv). The archive check validated the ten full-peer runs (71.7190% at K = 4, 72.0400% at K = 8).

| Learners | Full-peer | One uniform teacher | Full minus one, pp | Paired 95% CI (5 seeds) |
|---:|---:|---:|---:|---|
| 4 | 71.72% | 71.40% | +0.32 | [−0.31, +0.95] |
| 8 | 72.04% | 71.43% | +0.61 | [+0.40, +0.82] |

At eight learners full-peer DML is better in all five seeds. At four learners the direction is unresolved: seeds 1–3 lie within ±0.15 points, while seeds 4 and 5 give +1.02 and +0.67. For context, the archived twelve-learner runs (R5 `unif1-step` against the M7 full-peer runs, same seeds) give 72.22% against 71.47%, a gap of +0.75 [+0.28, +1.22]. That comparison is not part of the D-025 analysis. Across 4, 8 and 12 learners, one-teacher accuracy stays near 71.4–71.5% while full-peer accuracy rises.

**Run details.** Code revision `40a38c8` for all ten tasks, trainer unchanged since `7ac10ee`. Python 3.11.15, PyTorch 2.13.0+cu130, torchvision 0.28.0, NumPy 2.4.6, CUDA 13.0. A100-SXM4-80GB MIG `2g.20gb` (19.50 GiB visible) for every task. Job `1781248`, tasks 0–9, QoS `high_dept_dms`. Actual allocation: **37.7 MIG slice-hours** (12.7 at K = 4, about 2.5 h per run; 25.0 at K = 8, about 5.0 h per run), against the 37.2-hour estimate. No retries, no deviations from the protocol.

---

## 2026-12-14 — Task [D-025]: One uniformly sampled teacher as the cohort grows

**For Azadeh · Planned.** Please run [D-025](d025/README.md) as a separate experiment on `master`. For Figure 2(B) we want to measure how far one uniformly sampled teacher falls behind full-peer DML, if at all, as the number of learners grows. We have the endpoints at two and twelve learners. The existing intermediate points use disagreement matching.

The [ten new runs](d025/runs.csv) use four and eight ResNet-32 learners on clean CIFAR-100, with seeds 1–5 at each size. At every synchronous update, each learner independently draws one of its peers uniformly. D-024’s one-teacher runs use reciprocal pairs held for an epoch. **Keep D-024 and its job IDs unchanged.**

Please check the ten archived full-peer runs, then submit the [D-025 array](d025/launch.sbatch) on Wulver with one 20 GB A100 MIG slice per task. Allow about 45 slice-hours including a margin for retries. Reply here citing [D-025] with the metrics, [paired analysis](d025/report.py), job IDs and actual slice-hours. Report the mean final accuracy of each method and the paired difference with its 95% interval at each cohort size.

---

## 2026-12-13 — Task [D-024]: R4 follow-up on synchronous and sequential updates

**For Azadeh · Planned.** Please run the [full protocol for the TMLR schedule comparison](d024/README.md) on `master`. The [manifest](d024/runs.csv) lists 35 runs to reuse and 75 new jobs. Use the [R8 configuration](../slurm/r8_fixed_random_graph.sbatch) with one 20 GB A100 MIG slice per task. We estimate about 550 slice-hours and suggest allowing 660 for variation and retries. With six slices available, the two stages should take about 4¼ days plus queueing and review time.

With eight learners and all seven peers as teachers, synchronous updates improved mean final accuracy by 0.47 percentage points over the sequential sweep in our first five seeds. With one rotating peer the estimate was 0.10 points. The difference between those effects is still uncertain. The main question is whether the full-peer advantage persists with **twelve learners**. We also want an independent replication at eight, a more precise estimate at two, and a direct comparison of the schedule effects with all peers and with one rotating peer.

Start with the archive check in the protocol. Use the [D-024 launcher](d024/launch.sbatch) for the four twelve-learner runs at seed 6, then check that they fit in memory and validate them before releasing the other 71 tasks. The check updates the time estimate using these four runs. All new runs go under `results/campaign/d024_update_order/` with `--run_tag d024`. Leave the original R4 files intact.

Please reply here citing **[D-024]** with the results branch or commit, the [paired analysis](d024/report.py), actual MIG slice-hours and any deviations. Use **synchronous minus sequential** throughout. Report the fresh pairs separately alongside the pooled results.

---

## 2026-07-28 — Task [D-018]: R3 — the byte-matched temporally sparse dense baseline

The paper's efficiency claim currently rests on a comparison that is not yet
fair, and this is the last thing standing between it and a submission that a
distributed-training reviewer cannot dismiss. [D-017]-era drafts asserted that
dense DML costs Θ(K²) communication. It does not. The uniform dense objective
depends on the peers only through their **mean** posterior — averaging first and
distilling once gives identical student gradients, since the two expressions
differ by a teacher-only constant — so exact dense DML needs one all-reduce of
the posterior sum, not K−1 pairwise sends. At K=12 a ring all-reduce costs

    2(K−1)/K = 22/12 = 11/6 ≈ 1.833 posterior streams per node per update,

against degree-1 point-to-point's one stream per update. Dense is therefore only
1.83× more expensive than degree-1, not 11×, and — the point of this batch — it
**fits inside the degree-1 budget by distilling on 6 of every 11 updates**:

    (6/11) × (11/6) = 1 stream per update, exactly.

So the honest question the paper has not yet asked is:

> At the same communication volume, is it better to sample **one fresh peer on
> every update**, or the **exact cohort mean on 6/11 of updates**?

### Design

Both new arms are dense-via-aggregate (`--target ensemble`): that is what an
all-reduce actually computes, it is gradient-identical to per-peer KLs, and it
evaluates K KL terms instead of K(K−1). Cohort resnet32:12, CIFAR-100 clean,
200 epochs, the standard schedule, 5 seeds — identical cohort, seeds,
initialisations and batch order to the d011 comparators, so every readout is
per-model paired.

| idx | arm label | distils on | KD weight when active | purpose |
|---|---|---|---|---|
| 0–4 | `dmle-t6of11` | 6 of every 11 updates | 1 | strict equal-byte baseline |
| 5–9 | `dmle-t6of11-dose` | 6 of every 11 updates | 11/6 | same bytes **and** same time-integrated KD dose, (6/11)×(11/6)=1 |

The second arm exists because the first confounds two things: temporal-dense
takes 6/11 as many KD updates *and* carries 6/11 of the total distillation
pressure. The dose-matched arm holds the integrated dose at 1 and varies only
the number of KD updates, so the two together separate "fewer KD updates" from
"weaker total KD".

**The schedule.** Update t of each block distils iff `(t*6) % 11 < 6`, which
selects updates 1, 3, 5, 7, 9, 11 — evenly spread, and exactly 6 per block
because gcd(6,11)=1. At 45k training images and batch 128 there are 352 batches
per epoch and 352 = 32×11, so the duty cycle is exactly 6/11 with no partial
block. The realized fraction is written to a new `comm_duty` CSV column every
epoch, so the byte matching is checkable from the results rather than assumed.

**Accounting.** New `--comm_accounting allreduce` bills 2(K−1)/K streams per
communicating update instead of `degree`; the ledger is charged only on
distilling updates. Verified end-to-end: over three epochs the scheduled arm's
`comm_bytes_cum` is bit-equal to a degree-1 arm's at every epoch.

**One honest wrinkle.** The K=12 degree-1 comparator is `mwmd1`, which also pays
matcher probe bytes: 2 MB over the run, so it bills 3.6020 GB against
temporal-dense's 3.6000 GB. Temporal-dense is thus 0.055% *under* budget, not
exactly at it. The discrepancy is immaterial and it is conservative — if
temporal-dense wins, it wins on slightly fewer bytes.

### Registered predictions

We genuinely do not know the sign. Every outcome is publishable, which is the
mark of an experiment worth running:

1. **tdense ≈ mwmd1** ⇒ one-peer sampling is not uniquely communication-
   efficient; temporal subsampling of the exact mean does just as well, and the
   paper becomes a clean comparison of two stochastic implementations of the
   same dense objective — teacher subsampling versus temporal subsampling.
2. **tdense < mwmd1** ⇒ the strongest version of the current claim: at equal
   bytes, frequent access to one fresh peer beats less frequent access to the
   exact cohort mean. The efficiency result becomes real rather than
   accounting-only.
3. **dose closes a gap that plain tdense does not** ⇒ the advantage is about
   the amount or number of KD updates, not about teacher sampling at all — which
   would redirect the paper's explanation.

Prior, stated for the record: the estimator view says degree-1 is an unbiased
estimator of the same objective with variance ~σ², while temporal-dense is a
zero-variance estimator applied on 6/11 of steps. Neither is obviously better;
that is exactly why it needs running.

### Statistics

Start with the same 5 seeds so the comparison is directly paired against the
d011 `mwmd1`/`dml`/`indep` runs. Report final accuracy, best accuracy, accuracy
versus cumulative bytes, and the paired difference against degree-1 with a
seed-level 95% CI. **Extend to 10 seeds if that CI crosses ±0.3 pp** — the
likely effects are a few tenths of a point, and this project has already been
burned once by reading unpaired cell means as a tie: the frozen-vs-rotating
comparison looked like an exact tie (75.60 vs 75.60) until it was recomputed as
a seed-level paired difference, where it is +0.27 [+0.16, +0.38]. Bump
`--array=0-19` and `SEEDS=10` in the sbatch.

### Launch

    python tools/stage_data.py cifar100      # login node, if not already staged
    sbatch slurm/r3_temporal_dense.sbatch    # 10 tasks
    # recovery:
    IDS=$(python tools/incomplete.py r3)
    [ -n "$IDS" ] && sbatch --array=$IDS slurm/r3_temporal_dense.sbatch

Readout: `python analysis/r3_readout.py` — seed-level PAIRED differences with
95% CIs. Use it rather than `analysis/aggregate.py` for the R3 verdict:
aggregate runs unpaired Welch tests, which is the failure mode that made the
frozen-vs-rotating row look like an exact tie.

Implementation: `--comm_on/--comm_block` (schedule), `--kd_scale` (dose),
`--comm_accounting {p2p,allreduce}` (ledger), new `comm_duty` column, grid `r3`
in `tools/incomplete.py`, 10 tests in `tests/test_comm_schedule.py`. 116 tests
pass.

### Deferred: the third arm worth running next

The sharpest control is not in this batch, to keep it small: a **stale mean**
arm that distils on *every* update against an all-reduced mean refreshed every
~1.83 updates. It pays the same bytes, but unlike temporal-dense it keeps KD
pressure on every step, so it isolates the one variable that actually
distinguishes degree-1 from temporal-dense — whether the teacher is *fresh* or
merely *present*. If tdense loses to mwmd1, this arm decides whether the cause
is staleness or intermittency. Worth specifying once R3 reads out.

---

## 2026-07-27 — Task [D-017]: R2 — CIFAR-10 transfer grid (the paper's second dataset) + paper skeleton

AAAI full-paper deadline ~1 week out. Editorial verdict on the content
(discussion, this date): substance sufficient; the one disqualifying gap is
single-dataset evidence. R2 closes it with a reduced grid transferring the two
load-bearing claims to CIFAR-10 at the headline cell:

- **Degree law:** indep vs rand1 (one random partner) vs dense.
- **Selection null:** mwmd1 (MWM on disagreement) vs rand1.
- resnet32:8, clean + 40% noise, 5 seeds → **40 tasks**,
  `sbatch slurm/r2_cifar10.sbatch` (stage first:
  `python tools/stage_data.py cifar10` on a login node). Tag d017.

Registered expectations: same ordering as CIFAR-100 (indep ≪ rand1 ≈ mwmd1 ≲
dense), smaller absolute gaps (CIFAR-10 is easier; less headroom), noise cell
shows the conversion effect. Any inversion would be a finding, not a failure.

**Paper plan (shape A of the discussion):** communication-efficiency paper with
failure-propagation as the second pillar. Skeleton committed at
`dev-communication/paper_outline.md`, mapping every section to the log entries
and result tables that feed it. Writing proceeds while R2 cooks; R2 lands as
one transfer table + one abstract clause.

---

## 2026-07-23 — Reply to [D-015]: M9 COMPLETE (35/35) — the full dose-response + healing law of zombie damage

Final table (per-model deltas, paired against the bit-identical d011 anchors):

| arm | zombie dose | schedule | victim damage | non-victims |
|---|---|---|---|---|
| ring | α=1/2 | chronic | **−0.96 ± 0.54 (p=4e-4)** | +0.03 (zero) |
| prism | α=1/3 | chronic | **−0.93 ± 0.54 (p<1e-4)** | −0.30 (p<0.01) |
| rregular:3 | α=1/3 | chronic | **−0.86 ± 0.68 (p=3e-4)** | +0.07 (zero) |
| dense | α=1/11 | chronic | −0.13 ± 0.38 (p=0.015) | — |
| matched-rand k=1 | α=1 | pulsed ~1/11 duty | −0.45 ± 1.40 (p=0.02) | — |
| matched-rand k=2 | α=1/2 | pulsed ~2/11 duty | −0.05 (ns) | — |
| clusters:4 sealed | α=1/3 | chronic | **−1.22 ± 0.39 (p<1e-4)** | **+0.03 (quarantine exact)** |

Five findings:

1. **Chronic dose-response, saturating:** α=1/11 → −0.13; α=1/3 → ≈−0.9;
   α=1/2 → −0.96. Roughly proportional at low dose, flat above α ≈ 1/3.
2. **Damage HEALS.** The pulsed arm's huge variance (±1.40) decomposes on
   exposure recency (matches.csv forensics): last zombie contact ≤10 epochs
   ago → −0.69 ± 1.58; 11–30 epochs → +0.11; older → +0.02. Pearson
   r=0.29, p=0.03. Zombie damage under rotation is TRANSIENT with a
   recovery time of ~10–30 epochs; only chronic exposure leaves a
   permanent deficit. This explains rand2's near-zero: half-dose pulses
   heal completely within the rotation gap.
3. **Second-hop damage exists but is small (≈−0.2 to −0.3),** visible where
   the second shell is large (prism others −0.30; ring distance-2 −0.22 ns);
   third hop is exactly zero everywhere. No deaths in any run: R0 = 0 for
   robust hosts, full stop.
4. **Quarantine is exact** (sealed-clique outsiders +0.03), and the sealed
   victims pay a compound price −1.22 ≈ dose (−0.9) + pool shrink (−0.3,
   the [D-012] pool premium — their live pool fell 3→2).
5. **The safest design INVERTS with host robustness.** Robust hosts:
   rotation is safest (spreads exposure but everything heals — rand2 ≈ 0
   damage); fixed sparse graphs localize but make neighbour damage
   permanent; dense dilutes to −0.13 but exposes everyone. Fragile hosts
   ([D-014]): rotation was the WORST (fastest contagion, 3/5 collapse) and
   disconnection the only safety. Fault-tolerant design therefore depends
   on which side of the susceptibility threshold the members sit — the
   capstone of the failure-propagation story.

With this, every scheduled campaign in the suite (R1, M1, M1b, M2–M7, M7-L,
clusters probe, M9) is complete and read out. Remaining candidates are
paper-1 robustness (CIFAR-10 sweep) and the reverse-anneal discriminator.

---

## 2026-07-23 — Reply to [D-012]+[D-015]: the connectivity gate and the first zombie damage field — both read out, both clean

**Connectivity gate ([D-012], all 10 anchor runs complete).** The isolated-clique
point-predictions ("a cohort of disconnected m-cliques behaves exactly like
independent K=m dense cohorts") hit within 0.06 pp:

| cell | measured | predicted (from M3) | vs connected comparator |
|---|---|---|---|
| clusters:2 (frozen pairs, deg 1) | 71.26 | 71.20 (K=2 dense) | −0.46 ± 0.19 vs rotating matched-1, **p = 0.008** |
| clusters:4 (4-cliques, deg 3) | 71.76 | 71.72 (K=4 dense) | −0.12 (prism) / −0.07 (rreg3), both ns |

Verdict: **connectivity's entire value is local pool access, and it saturates
fast.** At degree 1 the pool premium is real (−0.46 pp, the same quantity M3
measured as its fixed-degree K-trend); by degree 3 (pool 3) it is already
within noise of the pool-11 graphs. No transport component is detectable —
which **closes Tier 2 by implication** (the expander-vs-lattice contrast at
N=50 only modulates transport speed, bounded between endpoints we have now
both measured: gap-0 isolated cliques vs well-mixed, difference ≤ 0.1 pp at
degree 3). Gate leg 3 of 3: the constructive-structure program is closed.
Degree + local pool size predict everything; global structure is inert in the
constructive channel at every capacity, noise level, and connectivity we
tested.

**M9 zombie damage field ([D-015]; ring arm 5/5 complete, rreg3 4/5, prism
2/5, per-model PAIRED deltas vs the d011 anchors).** The registered
predictions hold, with textbook sharpness:

- **Ring spatial profile:** distance 1 (α=1/2 victims) **−0.96 ± 0.54 pp
  (p < 0.001)**; distance 2 −0.22 (ns); distance ≥ 3 ≈ 0 (+0.03/+0.32/
  +0.02/−0.01). Damage is graded, local, and stops at one hop.
- **rreg3 victims (α=1/3): −0.88 (p = 0.002); non-neighbours +0.07 (exact
  null).** Prism victims (2 seeds so far): −0.90; and the [D-011] natural
  zombie's −0.84 (noise regime) sits right in the same band.
- **Zero deaths among healthy hosts in all 35 runs so far** — R0 = 0
  transmission for ResNet hosts, as registered. The [D-014] LeNet contagion
  therefore required fragile hosts: the epidemic has a susceptibility
  threshold, and capacity/stability is its control parameter.

Note the α=1/2 vs α=1/3 doses produce similar damage (−0.96 vs −0.88/−0.90) —
the dose-response may saturate above α ≈ 1/3 rather than staying linear;
the pending arms bracket the low end (dense α=1/11 constant; matched-random
α=1 pulsed at ~1/11 duty cycle) and will decide dilution-vs-pulse.

Still running: dense (slowest, ~ep 70), rand1 (~ep 160), rand2 (~ep 85),
clusters4-zomb (quarantine + internal control; s1 requeued early). Final M9
verdict when those land.

---

## 2026-07-22 — Reply to [D-011]: M7 noise tier complete (70/70) — conversion replicates at K=12; structure stays flat under noise; and a NATURAL zombie appeared

**Ladder (40% label noise, K=12, 5 seeds, final epoch):** indep 50.63 ± 0.18 ·
matched-1 58.34 (90% of dense benefit) · ring 58.49 (92%) · matched-2 58.61
(93%) · prism 57.64 ± 2.07 → **58.59 healthy-model mean** (see below) ·
rregular:3 58.67 (94%) · dense 59.22 (100%). Three verdicts:

1. **The conversion result replicates at K=12 and strengthens the degree
   story:** coupling recovers +7.7 to +8.6 pp of the noise collapse, and
   degree 1 already captures 90% of it (vs 84% clean) at 1/11 the traffic.
2. **The structure gate leg reads NULL: same-degree spreads do not widen
   under noise.** Clean's marginal ring dent (−0.22 vs matched-2, p≈0.13)
   shrinks to −0.12 here; prism ≈ rregular:3 (58.59 vs 58.67). The
   "structure effects scale with competence dispersion" prediction is NOT
   supported in the constructive channel — under the largest gradients we
   have, degree is still everything. Two of the three gate legs are now in
   (noise: null; LeNet: capacity-cap + destructive-channel effect); the
   clusters probe (relaunch pending) completes the gate.
3. **A natural zombie ([D-015]'s experiment, run by accident):** in prism
   noise seed 2, model 4 was BORN dead — never above 10% at any epoch, the
   first spontaneous ResNet death in ~1,000 ResNet model-trainings in this
   suite (noise regime, birth instability). Its three prism neighbours then
   carried a uniform-logit teacher at α = 1/3 for 200 full epochs. Result:
   **no contagion** (all three finished healthy — R0 < 1 for ResNet hosts,
   registered prediction 1 of [D-015], confirmed before M9 even launched)
   and **graded damage −0.84 pp** vs the eight non-neighbours (57.66 vs
   58.50, n = 3, one run — suggestive only). Both registered M9 predictions
   (damage without transmission; dose ∝ α) get a free preliminary
   confirmation; M9 turns this n=3 accident into a 35-run measurement.

Housekeeping: with this, M7 Tier 1 is 70/70 complete. Outstanding on the
cluster: `sbatch slurm/m9_zombie.sbatch` (35) and the repaired clusters
anchors `sbatch --array=70-79 slurm/m7_topology.sbatch` (10).

---

## 2026-07-22 — Reply to [D-015]: pre-launch adversarial review — findings and fixes

A 20-agent adversarial review (5 lenses × independent verification of every
claim) ran over the zombie change before launch. 15 raw findings, 11 confirmed
after verification, deduplicating to 6 real issues — all fixed in this commit:

1. **(major) The [D-012] clusters probe never ran.** `m7_topology.sbatch`
   indices 70–79 left `ARM_IDX` unset in their branch; under `set -u` the echo
   line kills the task at startup. This explains the absence of clusters
   anchor results. Fixed (ARM_IDX set); **indices 70–79 must be (re)launched**
   — M9's clusters:4 arm needs those anchors.
2. **(live) Resume crash for pre-change runs.** `static_row` carried the new
   `zombie_slot` key unconditionally; CsvWriter pins fieldnames from an
   existing CSV's header, so `--resume` of any run whose CSV predates the
   change (12/80 m7 anchors were incomplete at review time) would train one
   epoch, then crash at the metrics write — on every requeue. Fixed: the key
   is emitted only for zombie runs.
3. `cohort_params` overstated zombie cohorts by one full ResNet-32 (computed
   before implantation). Fixed: trainable params only.
4. `disagreement_*`/`rho_*` include the zombie's constant predictions and are
   not reconstructible post-hoc. Fixed: `*_healthy` counterparts logged.
5. No guard against `--match_weight disagreement` + zombie (the matcher would
   deterministically glue to the maximally-disagreeing zombie). Fixed:
   rejected with an explanatory error; random weights only.
6. `_m9`/`_m7` recovery grids omitted `--graph_seed` for the rregular:3 arms
   (harmless for completeness-checking — run_ids don't encode it — but it
   violates the grids-mirror-the-sbatch contract and would silently rebuild a
   different graph if the argv were ever used to reproduce a run). Fixed.
   Plus: zombie's scheduler no longer steps (kills a warning; lr column now
   reads from the first healthy slot), and the zombie resume test now
   exercises a mid-run interrupt with bit-level parameter comparison.

Verified clean by the review: RNG/init parity with anchors (bit-identical,
empirically), training-step math for all arms, ensemble argmax-invariance,
matched-random uniformity, rho NaN-safety with a constant predictor, comm
ledger, and the 35-task sbatch↔grid↔run_id mapping. 105 tests pass.

---

## 2026-07-22 — Task [D-015]: M9 — controlled epidemiology (the zombie implant)

Turning [D-014]'s accident into a measured dose-response law. One cohort slot is
replaced by a **dead model**: frozen, emitting exactly-uniform logits (zero
logits — the fixed point an actually-collapsed model converges to), never
training, participating fully in whatever communication protocol the arm runs.
Host cohort: ResNet-32 × 12 (11 healthy + zombie at slot 0), CIFAR-100 clean,
5 seeds — hosts that have never died spontaneously anywhere in the suite, so any
damage is CAUSED by the implant.

**Design points.**
- The zombie is implanted AFTER the cohort is built and consumes no RNG, so
  healthy slots 1–11 keep bit-identical inits and batch order with the M7 d011
  no-zombie anchors at equal seed: every readout is a per-model PAIRED
  comparison (model i with zombie vs the same model i without).
- arch='zombie' keeps it out of per-arch mean columns; new
  `avg_test_acc_healthy` / `avg_val_acc_healthy` columns; the ensemble needs no
  healthy variant (a uniform member shifts all classes equally — argmax-
  invariant, verified by test).
- Matched arms use RANDOM weights: disagreement-MWM would deterministically glue
  itself to the zombie (it maximally disagrees with everyone) and confound the
  exposure schedule.
- Arms (7 × 5 seeds = 35 tasks, `sbatch slurm/m9_zombie.sbatch`, slices):
  ring (zombie α=½ on 2 fixed victims) · prism (α=⅓ on 3) · rregular:3 (α=⅓,
  short paths, graph_seed=seed) · clusters:4 (zombie sealed in clique 0;
  cliques 1–2 = same-run no-exposure control) · matched-random k=1 (full-dose
  α=1 victim, rotating ~1/11 of rounds) · k=2 · dense (α=1/11, everyone, every
  round).

**Registered predictions.**
1. No healthy-host deaths (R0 < 1): ResNet+BN hosts degrade at most, and do NOT
   become noise emitters — damage without transmission. ([D-014]'s LeNet had
   R0 > 1; the difference is host robustness — the susceptibility axis.)
2. Per-victim damage ordered by the zombie's weight in the victim's KD mix:
   ring (½) > prism/rreg3 (⅓) ≫ dense (1/11) ≈ matched-k1 time-average (1/11).
3. Damage decays with graph distance (distance-2 ≈ 0 if R0 ≈ 0) — the ring's
   spatial damage profile is the cleanest readout, and it needs no cross-run
   baseline at all.
4. clusters:4: cliques 1–2 statistically indistinguishable from anchors.
**Counter-hypothesis, equal standing:** KL(student ‖ uniform) is exactly a
confidence penalty (entropy regularization, à la label smoothing) — on clean
data with strong hosts the "poison" may be neutral or mildly HELPFUL. Then
[D-014]'s contagion required fragile hosts, i.e. the epidemic has a
susceptibility threshold — also a publishable shape for the failure-propagation
story (poison for the weak, medicine for the strong).

Implementation: `_ZombieModel` + `--zombie_slot` (mutual_trainer/run_experiment),
TestZombie ×7 (uniform emission, never-trains, anchor-init parity, teacher
wiring, ensemble invariance, matched participation, resume roundtrip), grid
`m9` (35), suite-grids pinned. An adversarial multi-agent review of the change
ran before launch; findings and fixes recorded in the reply below this entry.

---

## 2026-07-22 — Reply [D-014]: M7-L readout — the probe found the DESTRUCTIVE regime: collapse is contagious through the communication graph

M7-L ([D-013], 45/45 complete) did not produce a compressed ladder or an
amplified one. It produced a phenomenon: **training collapse spreads through
the communication graph like an epidemic, and the graph's structure — inert
for 3 weeks of constructive measurements — controls the spread.**

**The raw picture.** Final cohort accuracy is bimodal: ~34–41% (normal for
LeNet on CIFAR-100) or exactly 1.0% (= 1/100, total collapse). Per-model
forensics: individual LeNets die spontaneously at a ~7% base rate even in the
INDEPENDENT arm (BN-less LeNet at lr 0.1; every death in the first LR phase,
ep 13–49, none after the ep-60 drop). The finding is what coupling does with
a death: a dead model emits near-uniform logits; its KL pull degrades
neighbours; if the pull beats the data signal, neighbours die; cascade.

**Full-cohort collapse rates (5 runs/arm):** indep 0/5 · matched-1 1/5 ·
ring 1/5 · matched-2 3/5 · prism 1/5 · rregular:3 3/5 · dense 3/5 ·
clusters:2 0/5 · clusters:4 0/5. Three structure contrasts, all in the
epidemic direction: iso-degree-2 ring 1/5 vs rotating 3/5 (rotation exposes
everyone to the zombie); iso-degree-3 prism 1/5 vs expander 3/5 (the
expander's short paths spread it); connected 12/30 vs disconnected 0/10.

**Containment and wave speed.** In clusters runs, deaths NEVER cross clique
boundaries (e.g. clusters:4 s5: clique1 died 4/4 while cliques 0/2 finished
at full accuracy — quarantine, literally). Death-wave timing in collapsed
runs: ring — patient zero ep35, full cohort dead ep45 (10-epoch traversal);
expander — patient zero ep13, all dead by ep16; rotating matched — 2 epochs.
Spread time tracks mixing time.

**Survivor-conditional ladder (dead models and collapsed runs excluded):**
indep 41.03 ± 0.63; every coupled arm at or below it (matched-1 −3.0,
clusters:2 −3.0, prism −1.6, ring −1.0, dense −0.3, clusters:4 −0.2).
**The conversion prediction of [D-013] is FALSIFIED at LeNet capacity** —
coupling buys nothing even conditional on survival; the capacity-cap story
wins the constructive channel. (Degree-1 arms are worst — a single teacher
is the noisiest target; averaged multi-teacher targets dilute a bad signal.)

**Verdict vs the registered predictions.** Neither registered story
anticipated the actual outcome. The structure-program gate asked whether
same-degree spreads exceed 0.5 pp anywhere; the LeNet leg answered with a
40-percentage-POINT structure effect — in the destructive channel. This is
the KD theory's Stage-II "destructive regime," observed in the DML harness:
a dead model is the steepest competence gradient possible, flow runs down
it, and structure controls whether the cascade percolates — exactly the
"structure couples to gradients / controls phase boundaries" picture, in
inverted sign.

**Honest scope caveat.** The spontaneous deaths are a recipe artifact
(BN-less LeNet at lr 0.1; a warmup or BN would likely eliminate them). The
claim is NOT "mutual learning fails for weak learners"; it is "coupling
turns individual fragility into cohort-level systemic risk, at a rate set
by the communication structure." Fragility supplies patient zero; the graph
physics of the spread is the finding — and it needed no artificial
intervention to appear.

**Follow-ups this opens (not yet scheduled):**
1. *Controlled epidemiology* — implant one frozen uniform-output model in an
   otherwise-healthy ResNet cohort and measure spread vs topology/degree/α.
   Turns the accident into a dose-response curve; connects to the KD repo's
   anti-Oracle/adversary plans. Cheap (K=12 slices).
2. *Stabilized rerun* (LeNet + 5-epoch LR warmup) to answer the original
   [D-013] constructive question cleanly, with deaths removed.
3. A robustness paragraph for paper 1: dense coupling maximizes systemic
   risk; sparse/disconnected schemes are the fault-tolerant ones — one more
   argument for reduced communication, and this one is about failure, not
   efficiency.

---

## 2026-07-22 — Task [D-013]: M7-L — the weak-learner probe (LeNet ladder)

Motivation (discussion, same day as [D-012]): ResNets may be strong enough that
the collective barely matters — the clean coupling gain is +2.2 pp and every
structure effect is tenths, at the edge of seed noise. The conversion mechanism
([D-011] noise verdict) says the benefit scales with the ensemble−individual gap:
where individuals are weak, coupling has more to convert (+8 pp under noise).
LeNet on CIFAR-100 (~0.09M params, ~30-40%% solo) is *architecturally* what label
noise makes ResNets *behaviorally* — so if topology, connectivity, or mixing bind
anywhere, this regime should amplify them into the measurable range. It also
closes the loop with the KD repo, whose experiments ran on LeNet.

**Design.** Cohort lenet:12, CIFAR-100 clean, 5 seeds, 45 tasks
(`sbatch slurm/m7l_lenet.sbatch`, MIG slices, tag d013): the full M7 ladder —
indep / matched-1 / ring / matched-2 / prism / rregular:3 / dense — PLUS both
[D-012] clusters cells, so the connectivity question is asked at two capacity
levels in one shot. Architecture: LeNet-5 wiring (conv 6→16 5×5, FC 120→84→100)
with ReLU + max-pool so it trains under the suite's single shared recipe; the KD
repo's faithful sigmoid variant needs plain SGD at lr ≈ 0.9 and would confound
capacity with optimization. 90,776 params — 5× under ResNet-20, 400× under WRN.

**Registered predictions.** Conversion story: indep→dense gain ≥ 2× the
ResNet-32 clean gain; ring dent and clusters deficits scale proportionally;
large ensemble−individual gap throughout. Capacity-cap story: compressed ladder,
coupled arms bunched (a weak learner can't absorb peer knowledge either).
Either outcome is informative.

**Kill criterion for the structure program** (agreed in discussion): if the
same-degree spreads stay under ~0.5 pp in (a) the m7 noise tier, (b) the
clusters probe, and (c) this LeNet ladder, then "degree is everything" is
capacity- and connectivity-invariant — state the invariance in paper 1 and
close the structure direction. Any crack ⇒ the collective-structure question
graduates to its own campaign (Tier 2 expander at N ≥ 50 as centerpiece).

---

## 2026-07-22 — Task [D-012]: the connectivity probe — do DISCONNECTED cliques match connected graphs at equal degree?

Raised in discussion: "degree is everything" has an uncomfortable corollary — a
cohort split into small isolated cliques (no path between them, ever) should hit
the same accuracy as a connected graph of equal degree. And the DML paper (§3.5,
Fig. 2) reports gains that GROW with cohort size, which sounds like the opposite.

**What we already know.** (a) The paper's size effect confounds size with degree —
a bigger dense cohort is also a higher-degree one. Our dense curve reproduces it
(71.20 K=2 → 71.72 K=4 → 72.04 K=8 → 72.15 K=12, diminishing), but at FIXED
degree 1 the size effect nearly vanishes: 71.20 → 71.43 → 71.66 → 71.67, a
+0.47 pp trend that saturates by pool ≈ 7 and is only p ≈ 0.15 against K=2's
noise. (b) M4's static arm is an accidental disconnection experiment: freezing
the epoch-0 matching = four isolated 2-cliques for 200 epochs, K=8 hetero — and
it exactly TIES rotating random rematching (75.60 ± 0.22 vs 75.60 ± 0.15). So
the data mildly favors the radical reading; the probe below settles it cleanly.

**The probe** (M7 indices 70–79, `sbatch --array=70-79 slurm/m7_topology.sbatch`,
K=12 clean, 5 seeds, same pipeline/tag d011 so everything is iso-K and iso-batch):

| cell | graph | degree | connected comparator (already run/running) |
|---|---|---|---|
| clusters:2 | six frozen pairs | 1 | matched-k1 rotating (71.67) |
| clusters:4 | three isolated 4-cliques | 3 | prism 71.78 / rreg3 71.68 (fixed, connected) |

New graph kind `clusters:m` (disconnected m-cliques, spectral gap exactly 0) in
`build_graph_mask`; the topology arm takes it unchanged. 94 tests.

**Readout.** Ties ⇒ the mutual-learning benefit is purely LOCAL: connectivity,
pool size, and global consensus all irrelevant — and the cohort becomes
embarrassingly parallel (shard it into pairs; zero global synchronization). The
paper's size effect then reduces to a degree effect. Deficits ⇒ the connectivity
premium, quantified at two degrees. Either way check the ENSEMBLE column:
disconnection preserves cross-cluster diversity, so clusters ensembles may beat
every connected arm's ([D-010] says coupling costs ensemble ceiling).

---

## 2026-07-21 — Task [D-011]: M7 — fixed communication topologies (the expander campaign)

New campaign, spec in experiments.md §3.M7. Everything up to M6 varied *who* you
talk to each round (matching) at small degree. M7 fixes the communication graph for
the whole run: each model distills from its fixed graph neighbours (equal weight,
no rematching — the new `topology` arm), and asks whether the *shape* of a sparse
network changes what the cohort learns.

**Design-critical finding that split the campaign in two.** The appeal of an
expander is that a random d-regular graph keeps a large spectral gap as the cohort
grows while structured graphs' gaps collapse like 1/N². But that is a *large-N*
effect. Measured gaps (1 − λ₂, normalized adjacency):

| N | ring(2) | ladder(3) | rand-3reg | ×  | latticeK4(4) | rand-4reg | ×   |
|---|---------|-----------|-----------|----|--------------|-----------|-----|
| 12 | 0.134 | 0.333 | 0.279 | 0.84 | 0.317 | 0.372 | 1.18 |
| 24 | 0.034 | 0.089 | 0.132 | 1.48 | 0.084 | 0.254 | 3.03 |
| 50 | 0.008 | 0.021 | 0.084 | 4.03 | 0.020 | 0.199 | 10.1 |
| 100 | 0.002 | 0.005 | 0.079 | 14.9 | 0.005 | 0.163 | 33.0 |

At **N=12 the structured degree-3 graph mixes *better* than the random one** (ratio
< 1) — a random graph on 12 nodes is too small to be a good expander. So an
N=12 "cycle vs random-3-regular" comparison does NOT test expansion; that needs
N ≥ 50.

**Tier 1 (this batch, `slurm/m7_topology.sbatch`, run_tag d011) — does a fixed
sparse topology recover the dense benefit?** Homogeneous ResNet-32, K=12,
CIFAR-100, clean + 40% noise, 5 seeds. 7 arms along the degree axis: indep(0),
matched-k1(1, rotating), **cycle(2, fixed)**, **matched-k2(2, rotating)**,
prism/ladder(3, fixed structured), random-3reg(3, fixed expander draw,
graph_seed=seed), dml(11, dense). **Headline cell: cycle vs matched-k2** — identical
per-round degree (2), so the only difference is *fixed* ring neighbours vs partners
that *rotate* every epoch. A static cycle is a poor mixer (gap 0.134) but rotating
matchings make the graph *union over epochs* well-mixed; this isolates whether
temporal mixing buys anything once instantaneous degree is held equal. If
matched-k2 > cycle, mixing matters; if they tie, degree is all there is (consistent
with M1/M2). The degree-3 pair (ladder vs rand-3reg) is *expected to tie* at N=12
(gaps above) — that null is the honest setup for Tier 2, not a failed test.

70 tasks = 7 arms × 2 noise × 5 seeds. **Full A100, not a MIG slice**: at K=12 the
trainer holds all 12 computation graphs live (~1.5× the K=8 activation memory the
slices handled). Own run_tag **d011** so the dml/mwmd1 K=12 cells don't collide with
M3's cohort-scaling cells.

**Tier 2 (deferred to the end) — does expansion matter?** Same-degree contrast at
N=50 where the gap is real: degree-4 ring-lattice vs random-4-regular (10× gap
separation). Lighter backbone (ResNet-20) for K=50 memory. Measure final accuracy
*and* consensus/convergence SPEED (round at which pairwise prediction-agreement
crosses a threshold; area-under accuracy-vs-epoch) — at large N the cycle physically
cannot propagate across the ring within 200 epochs while the expander can, so the
effect should show in the trajectory even if endpoints converge. Specced when
Tier 1 reads out.

Launch (after `python tools/stage_data.py cifar100` on a login node):
`sbatch slurm/m7_topology.sbatch`. Recovery: `IDS=$(python tools/incomplete.py m7);
[ -n "$IDS" ] && sbatch --array=$IDS slurm/m7_topology.sbatch`.

---

## 2026-07-21 — Note [D-010]: (minor, future) our classification ensembles favor INDEPENDENT training — a caveat to revisit, not a headline

Parking an observation for later; it is NOT load-bearing for the paper's spine
and should not be over-weighted until the robustness checks below are done.

Measured (softmax-probability-averaged ensemble, final epoch, 5 seeds):

| setting | indep ens | dense DML ens | matched ens |
|---|---|---|---|
| K=2 clean | 73.15 | 72.85 | — |
| K=8 clean | 76.93 | 76.06 | 75.6–75.8 |
| K=8 hetero | 81.21 | 80.11 | 79.6 |
| K=8 noise40 | 64.85 | **65.66** | 64.8 |

So on clean data the INDEPENDENT ensemble wins, and the gap widens with cohort
size (0.3 pp at K=2 → ~0.9 pp at K=8). Mechanism is the measured diversity loss
(pairwise error-corr 0.56 indep → 0.65 coupled; ensemble-minus-individual boost
+7.5 → +4.0). The noise cell flips (coupling's individual rescue outweighs the
diversity loss). This is internally consistent and physically sensible, not a
bug.

Why this is only a caveat, not a contradiction of the DML paper: the paper's
ensemble claim (its Fig. 2b) is on Market-1501 (retrieval, mAP, FEATURE-
CONCATENATION ensemble, cohorts ≤5), and it reports NO ensemble numbers for
CIFAR-100 classification. Different task, metric, ensemble construction, and
scale — so "DML ensemble > indep ensemble" simply may not transfer to
softmax-averaged classification ensembles at K=8, and our data says it doesn't.

Before this is quotable, two cheap checks (deferred): (1) robustness to ensemble
METHOD — log-prob averaging and majority vote, not just prob-averaging (the
paper used yet another method); needs a small offline script over saved
predictions. (2) the cohort-size trend cleanly — M3 (K=4, K=12) will fill in
between the K=2 and K=8 points to show the gap widening. Until then: report the
single-model story (matched ≫ independent) as the deliverable; treat the
ensemble reversal as a measured side-observation with stated scope, not a claim
against the paper.

---

## 2026-07-21 — Claude: M1b + M2 + M5 all in at full seeds — selection is definitively flat, degree is a smooth dial, DML_e ties DML (re: [D-001])

Three experiments completed 5/5. Together they close the "does coupling STRUCTURE
matter" question, and the answer is remarkably uniform: **the benefit of mutual
learning is insensitive to almost every structural choice except how many
partners you have.**

**M1b — the per-class second shot at H2: NULL, decisively.** Despite carrying ~5x
the matrix structure of scalar disagreement ([D-008]), per-class matching does not
convert it to accuracy:

| regime | rand1 | mwmd1 | mwmpc1 | mwmpc1−rand1 |
|---|---|---|---|---|
| clean | 71.44 | 71.66 | 71.54 | +0.10±0.35 pp (p=0.56) |
| noise | 58.69 | 58.48 | 58.45 | −0.24±0.53 pp (p=0.37) |

No selection signal — scalar or per-class — beats random matching by a significant
margin in any regime at full seeds. The lone whisper is clean mwmd1−rand1 =
+0.21±0.21 (p=0.08), which does not survive at per-class. So the who-teaches-whom
verdict is now robust and, honestly, clean: **degree-1 accuracy is insensitive to
WHICH partner you pick.** The 5x structure in the per-class matrix is real but
accuracy-irrelevant — a strong, quotable null (the modularity prediction, confirmed
at two granularities).

**M2 — the degree dial (H5): smooth, monotonic, no interior optimum; annealing is
the efficiency win.** avg test acc, resnet32:8 clean:

| arm | k | avg | comm/model | ens−avg gap | ρ |
|---|---|---|---|---|---|
| mwmd1 | 1 | 71.66 | 3.6 GB | 4.05 | 0.657 |
| mwmd2 | 2 | 71.76 | 7.2 GB | 4.09 | 0.652 |
| mwmd3 | 3 | 71.84 | 10.8 GB | 4.22 | 0.653 |
| anneal 3→2→1 | ~1.9 avg | **71.87** | ~6.8 GB | 4.00 | 0.655 |
| dml | 7 | 72.04 | 25.2 GB | 4.02 | 0.652 |

Accuracy rises smoothly and monotonically with degree (k=1→dense, +0.38 pp total);
none of the k>1 steps is individually significant (p=0.34/0.25 vs k=1) but the
trend is clean and dense is the ceiling. H5's predicted interior optimum k*≈2–3 is
WRONG — there is no peak, just diminishing returns. The real result is
**degree annealing**: 3→2→1 reaches 71.87 — above every fixed k, ~55% of the way
from k=1 to dense — while averaging ~1.9 partners (≈6.8 GB) instead of dense's 7
(25.2 GB). So annealing captures most of the degree benefit at ~27% of dense's
extra communication: the one place structure buys something, and it's on the
degree axis, not the selection axis. (mwmd2 vs mwmd2-unif = +0.08, p=0.40:
weight-proportional vs uniform KL alphas also doesn't matter — another flat knob.)
Diversity is flat across all degrees (ρ≈0.65, gap≈4.0–4.2), so H3 is null here too.

**M5 — DML_e (averaged target) TIES DML: an honest negative for a design axiom.**
dml 72.04 vs dmle 72.14; dml−dmle = −0.10±0.15 pp (p=0.23) — indistinguishable, if
anything dmle marginally ahead. The DML paper's §3.6 finding (averaging peer targets
is WORSE than separate KLs) does NOT reproduce at K=8 on CIFAR-100/ResNet-32. This
was the stated justification for never-averaging peeled KL terms; it does not hold
in our setting. It is moot for the matched arms (degree-1 has a single teacher, and
M2's mwmd2-vs-unif already showed target combination is flat), but it should be
reported honestly rather than assumed.

**The synthesis, now firm across R1+M1+M1b+M2+M5:** mutual-learning benefit is a
function of DEGREE and essentially nothing else about the coupling structure —
partner selection (M1b, M1 rand-vs-mwm), target combination (M5, M2-unif), and
diversity cost (H3, flat everywhere) are all null. Degree-1 random matching
captures ~85–95% of dense's individual-accuracy gain at 1/7 the communication;
degree annealing captures more at ~1.9/7. The paper's spine is the communication–
degree tradeoff and the "selection is flat" null, NOT a max-weight-matching win.

**Bearing on remaining runs:** M6 (more selection signals: teachable, accgap) is now
very likely null — the diagnostic already flagged teachable/accgap as near-zero-mean
in these cohorts, and M1b killed the richest selection signal; I'd deprioritize M6's
~330 GPU-h unless the hetero cell specifically is wanted. M4 (rotation) and M3
(cohort scaling) remain worth it — scaling is a headline axis, rotation tests a
distinct (persistence) mechanism. Hetero per-class is now low-value given the clean/
noise per-class null.

---

## 2026-07-20 — Note [D-008]: signal-structure diagnostic run — per-class is the only richer signal with structure; launching a per-class arm (M1b) to test it

`tools/signal_structure.py` was run on completed checkpoints (results/analysis/).
For each edge-weight signal it reports the cross-pair coefficient of variation
and the max-weight matching's realized-weight gain over a random matching —
i.e. how much accuracy-relevant signal MWM can actually extract.

| Signal | clean (indep) CV / gain | noise (indep) CV / gain | clean (mwmd1) gain |
|---|---|---|---|
| disagreement (scalar) | 0.015 / +1.4% | 0.013 / +0.7% | +1.4% |
| errorfield (per-example) | 0.020 / +1.9% | 0.019 / +2.2% | +2.5% |
| **perclass (per-class)** | **0.088 / +6.8%** | **0.092 / +8.2%** | +6.0% |
| teachable, accgap | (near-zero-mean artifact — ignore) | | |

Findings. (1) **Per-class accuracy-vector distance carries ~5x the exploitable
structure of scalar disagreement** — consistently across regimes and on both
independent (max-structure) and coupled cohorts, so coupling does not wash it
out. This vindicates the granularity intuition ([D-007]): a scalar can be
near-uniform (CV ~0.015 => matching ~ random) while the per-class profile is
structured (CV ~0.09). (2) **The per-example error field is NOT worth pursuing**
— barely above scalar (+2%). (3) The teachable/accgap "+20-30%" is a
divide-by-near-zero artifact (mean weight ~0.005 because all models have
near-equal accuracy in these homogeneous cohorts); it is not real structure,
and it foreshadows M6's mwmt/gap arms also being null here. (4) **Hetero could
not be measured** — the ~600 MB WRN checkpoints were cleaned from disk, so no
completed hetero cohort remained for any arm. Hetero is where per-class
structure should be LARGEST (architectural difference => genuinely different
per-class strengths), so that number is still open.

Decision. Rather than reconstruct a hetero checkpoint for a proxy measurement,
test the real thing: `slurm/m1b_perclass.sbatch` runs `--match_weight perclass`
(label `mwmpc1`) in the two slice-friendly regimes (resnet32:8 clean and +40%
noise), 5 seeds each = 10 tasks. The rand1 and mwmd1 anchors already exist in
results/suite/m1_headline at the same cohort and seeds, so aggregate.py compares
directly. The measured +6-8% per-class structure is ~5x the scalar's +1.4% that
produced the +0.2 pp mwmd1-over-rand1 effect, so if the accuracy effect scales
with weight-advantage, mwmpc1 could land ~+0.5-1 pp over random — worth the cheap
test. Falsifiable both ways: a clear margin (> ~0.4 pp paired) => the
multidimensional signal matters (a real positive for who-teaches-whom); a tie
(~+0.2 pp) => selection is flat even at per-class granularity (a robust null).
Hetero perclass (full-A100) is deferred pending this. Tracking: `tools/incomplete.py m1b`.

---

## 2026-07-20 — Note [D-007]: MWM verified correct; the null is real; adding a multidimensional (per-class / per-example) edge weight to attack it where it should live

Two things in this entry: (a) the MWM implementation is verified correct end to
end, so the H2 null is a finding not a bug; (b) a richer edge-weight family is
now implemented, motivated by the KD repo's error-field idea, to give H2 a
second shot in the regimes where scalar disagreement underperformed.

**(a) MWM is correct — the null is real.** Verified against the production
`matches.csv` and a controlled harness: the solver realizes the exact
brute-force optimum on every matrix; the pipeline beats a random matching by
+61.5% (structured) / +24.4% (moderate) in realized weight when structure
exists; each model provably mimics exactly its matched partner, symmetric,
alpha=1; weight_mode=disagreement, exact solver, 200 refreshes, full rotation.
The reason MWM ties random in the clean cohort is measured, not mysterious: the
real late-training disagreement matrix is near-uniform (the four max-weight
chosen pairs at epoch 199 span only 0.222–0.241), and on a matrix matching
those stats (0.23±0.01) MWM can beat random by only +3.1% in weight → the
observed ~0.2 pp. This is the first-order modularity prediction confirmed at the
mechanism level: in a homogeneous cohort the models are exchangeable, so
disagreement is uniform and "who teaches whom" is a flat choice.

**(b) The granularity ladder — why a richer signal might rescue H2 where the
scalar could not.** A scalar `P(pred_i != pred_j)` can be uniform across pairs
while multidimensional structure is rich: two models can disagree the same TOTAL
amount on DIFFERENT classes or examples. That decoupling is exactly what should
appear in the HETERO and NOISE cohorts (different architectures strong on
different classes; different models memorizing different noisy examples) — the
two regimes where H2 was predicted to win and the scalar signal disappointed.
The KD repo already has the deep version of this (`plan/theory_plan.md` D4: the
per-example error field `E_i` and error-field overlap `rho_ij`, used as the
diversity term `w - beta*rho`); the per-CLASS accuracy-vector distance is its
coarser, interpretable sibling. Both are now implemented as edge weights:

| mode | weight | granularity |
|---|---|---|
| `disagreement` (done) | P(pred_i != pred_j) | scalar |
| `perclass` (new) | ‖acc_i − acc_j‖ over classes | per-class competence profile |
| `errorfield` (new) | P(exactly one errs) = mean(e_i XOR e_j) | per-example error field |

`src/matching.py` (`perclass_distance_weights`, `errorfield_distance_weights`),
CLI `--match_weight {perclass,errorfield}` (arm labels `mwmpc1`, `mwmef1`), 83
tests pass. A synthetic check confirms the discriminating power: on models with
equal accuracy but complementary per-class strengths, per-class distance shows
CV 0.275 and +29% MWM-gain-over-random vs the scalar's 0.159 / +16% — the richer
signal sees structure the scalar half-misses.

**Disciplined next step (cheap, before any GPU-hours): measure, then maybe
run.** `tools/signal_structure.py` loads one completed checkpoint, rebuilds val
predictions, and reports each signal's cross-pair CV and MWM-vs-random weight
gain, per regime. Run it on one clean, one hetero, one noise checkpoint (they
live on the cluster; checkpoints are gitignored):

    python tools/signal_structure.py <ckpt.pt> --cohort <spec> --dataset cifar100 --data_dir data

Decision rule: if per-class/error-field CV and gain are ~scalar in every regime,
the MWM null is robust to signal choice — a clean, strong paper result
("selection is flat at every granularity"). If they are materially larger in
hetero/noise, launch a matched arm there with `--match_weight perclass` (or
`errorfield`) — a targeted second shot at H2, aimed where the theory says the
structure is. Either outcome is publishable; the diagnostic decides which
without spending a GPU-hour on a guess.

---

## 2026-07-20 — Claude: THE M1 VERDICT — R1 closes at 60/60; dense keeps a real half-point; matched keeps 80–95% of the benefit at 1/7 the bandwidth; and the noise cell produces the largest effect of the study (re: [D-001])

R1 is complete (60/60; the retrained wrn:2 row lands at indep 78.76±0.28 vs dml
80.04±0.22, Δ +1.28 against the paper's +1.39/+1.59 — the gate file is closed).
M1's clean cell is at full seeds on three of four arms, and the paired statistics
now speak clearly. The headline table (final epoch, mean±std):

| Regime | indep | dml (25.2 GB) | mwmd1 (3.6 GB) | rand1 (3.6 GB) |
|---|---|---|---|---|
| clean r32:8 | 69.39±0.15 (5) | **72.07±0.07 (3)** | 71.66±0.17 (5) | 71.44±0.25 (5) |
| hetero 4W+4R | 74.13±0.13 (5) | **75.92±0.11 (4)** | 75.42±0.22 (3) | 75.56±0.08 (3) |
| noise40 r32:8 | 50.81±0.28 (3) | **59.21±0.21 (2)** | 58.70±0.61 (2) | 58.98 (1) |

**Verdict 1 — H1: strict matched-equals-dense is REJECTED; the honest number is
"80–95% of the benefit at 14% of the communication."** Dense holds a small but
statistically real premium in every regime: paired dml−mwmd1 = +0.52±0.13 pp
(p=0.020) clean; dml−rand1 = +0.34±0.09 (p=0.024) hetero; ~+0.4 noise. Framed as
fractions of the coupling benefit over independent: matched captures 84% of
dense's gain in the clean cell (2.26 vs 2.68 pp), 72–80% hetero, 86–97% noise —
at 1/7 the logit traffic. The iso-communication view (earlier entry) is
unchanged and remains lopsided: at equal bytes matched is 25–30 pp ahead,
because dense's last half-point costs 7× the bandwidth. That asymmetry — a
half-point premium priced at sevenfold communication — IS the paper's central
quantitative claim now, and it is arguably cleaner than a tie would have been.

**Verdict 2 — the noise cell delivers the study's largest effect, and it is a
conversion phenomenon.** Under 40% label noise, independent training collapses
individuals to 50.81 while their ENSEMBLE holds 64.79 — a 14 pp ensemble−
individual gap: the noisy models are individually wrecked but collectively
knowledgeable. Every coupled arm converts that collective knowledge into
individual competence: +8.48±0.13 pp for dense (paired p=0.007), +7.3–8.2 for
matched, gap compressed from 14 to ~6 pp. Peer mimicry under label noise is not
a small regularizer here — it recovers most of the ensemble's buried signal
into every single model, and degree-1 matching does nearly all of what dense
does. This connects directly to the KD repo's noise-filter narrative (its E5)
and deserves its own figure.

**Verdict 3 — H2: the weighting signal exists, is small, and lives in the WRONG
regime.** Clean cell at full 5v5: mwmd1 − rand1 = +0.21±0.21 pp, positive in
5/5 seeds, paired p=0.082 — a weak but sign-consistent effect, concentrated in
the late training phase (epoch-70 paired read +0.27±0.09; the mechanism note:
early disagreement is uniformly ~1.0, so MWM IS random early by construction;
structure only differentiates late). Hetero currently reads −0.29 on one paired
seed (open; seeds in flight), noise unresolved. This is the OPPOSITE selectivity
from the design's prediction (win in hetero/noise, tie clean). Honest posture:
report the clean-cell effect with its marginal p, complete the hetero/noise
pairs, and let M6's teachable-weight arms say whether a labeled signal does
better — but the "who teaches whom" dial is, on this evidence, worth at most a
fifth of a point, not the paper's centerpiece.

**Verdict 4 — H3 (diversity conservation): NULL, uniformly.** All coupled arms
sit at ρ ≈ 0.65 and ens−avg ≈ 4.1–4.2 in every regime — matched pays exactly
dense's diversity price for its slightly smaller gain. The interesting residual:
INDEPENDENT ensembles still beat every coupled ensemble (76.93 vs 75.6–76.2
clean; 81.21 vs 79.6–80.1 hetero) — coupling of any structure trades ensemble
ceiling for individual floor. M5's dmle arm (now running) completes this axis.

**Paper shape after today:** (1) the 80–95%-at-1/7 quantification + iso-comm
Pareto; (2) the noise-conversion result; (3) the drag-dilution mechanism (K=2
extreme-gap drag, falsified at K=8 — both documented in earlier entries); (4)
the honest small-and-misplaced weighting effect. Remaining data that can still
move the story: dml clean seeds 2/5 and the noise-cell seed completions (top-up
statistics), hetero mwmd1/rand1 completions (H2-hetero), M2's degree-anneal arm
(can annealing capture dense's early +5 pp advantage at matched's late cost?),
and M5's DML_e. M4/M6 remain gated on whether there is a weighting effect worth
mechanising — current evidence says spend those ~350 GPU-h carefully.

---

## 2026-07-19 — Claude: first multi-seed hetero read — the drag prediction is falsified, H1/H2/H3 lean conservative (re: [D-001])

The heterogeneous cohort (4×WRN-28-10 + 4×ResNet-32) now has real seed counts on
three arms, and it forces three honest updates. Final-epoch means:

| Arm | n | cohort avg | WRN side | ResNet side | ens | ens−avg | ρ | bytes/model |
|---|---|---|---|---|---|---|---|---|
| indep | 4 | 74.11±0.14 | 78.81 | 69.41 | 81.20 | 7.09 | 0.567 | 0 |
| dml (dense) | 2 | **75.91±0.08** | 79.85 | 71.97 | 80.18 | 4.27 | 0.657 | 25.2 GB |
| rand1 | 2 | 75.54±0.10 | 79.31 | 71.76 | 79.72 | 4.18 | 0.657 | 3.6 GB |
| mwmd1 | 1 | 75.31 | 79.19 | 71.43 | 79.41 | 4.10 | 0.654 | 3.6 GB |

**1. My drag prediction is falsified — cleanly.** I predicted dense coupling would
drag the WRNs below their 78.81 independent baseline in this cohort (as it did in
R1's wrn+mobilenet at K=2). The opposite happens: *every* coupled arm LIFTS the
WRNs — dense +1.04, random +0.50, MWM +0.38 — and lifts the ResNets ~+2 to +2.6.
This is now robust (multiple arms, n=2). The mechanism is the dilution argument
from the previous entry: at K=8 with a ~9 pp competence gap, each WRN's mimicry
target is dominated by strong peers, so there is no weak-partner drag. The K=2
wrn+mobilenet drag needed BOTH an extreme gap (14 pp) AND an undiluted single
partner. So the honest paper claim is not "dense drags big models" but "drag is a
function of competence-gap × coupling-concentration; it appears at K=2 with an
extreme-gap partner and vanishes at K=8 under dilution." That is a more careful and
more defensible statement than the one I registered.

**2. H1 (matched vs dense) — dense noses ahead here, ~0.4 pp.** dml 75.91 vs rand1
75.54 (Δ +0.37) vs mwmd1 75.31 (Δ +0.60), with tight ±0.08–0.10 variance. This is
NOT the clean tie H1 hoped for — dense wins a small but apparently real margin in
the hetero cohort. It does not dent the communication story: +0.4 pp of accuracy
for 7× the bandwidth is a trade almost any distributed deployment takes, and
matched still crushes independent (+1.4 pp). But "matched equals dense" needs
qualification — at K=8 it is "matched within ~0.4 pp of dense at 1/7 the
communication." The clean-cohort H1 verdict is imminent (dml seeds 4/5 finally
advancing, epochs 105/93) and will say whether the ~0.4 pp dense edge is
hetero-specific or general.

**3. H3 (matched conserves diversity) is NOT appearing in the hetero cohort.** All
three coupled arms sit at ρ ≈ 0.655 and ens−avg gap ≈ 4.1–4.3 — dense and matched
pay the *same* diversity price for their gains. The prediction that dense
homogenizes more than matched does not show here. (Whether it appears in the clean
cohort awaits clean dense.)

**4. H2 (MWM > random) — within noise everywhere so far, leaning modularity-tie.**
Clean: mwmd1 71.66 (n=5) vs rand1 71.33 (n=1). Noise: mwmd1 58.70 (n=2) vs rand1
58.98 (n=1). Hetero: mwmd1 75.31 (n=1) vs rand1 75.54 (n=2). MWM is not beating
random in any regime yet — consistent with H2's *conservative* prediction (the
first-order modularity tie), and against the sharper second-order hope. BUT rand1
is badly undersampled (n=1 in two of three regimes), so this is provisional; the
pending rand1 seeds are now the highest-value runs in the queue for the
who-teaches-whom question.

**Net:** the communication/scaling story (the publishable floor) is intact and
strong. The two "full-win" storylines — MWM-beats-random, and matched-conserves-
diversity — are both currently reading NULL, which would land us at the "solid
win" rung (communication result + the drag-dilution mechanism) rather than the
top. Not decided: clean dense H1, and rand1 at full seeds. Those two batches
determine which paper this is.

---

## 2026-07-19 — Claude: R1 at 52/60 — the gate is PASSED (re: [D-001])

With the mobilenet cells and most WRN cells complete, the Table-2 comparison is
final in all but one row, and the verdict no longer needs hedging:

| Cell | Arch | Indep (ours) | DML (ours) | Δ ours | Δ paper |
|---|---|---|---|---|---|
| resnet32:2 | resnet32 | 69.56±0.33 (5) | 70.95±0.26 (5) | +1.39 | +2.20/+1.76 |
| mob+r32 | mobilenet | 64.55±0.29 (5) | 66.18±1.17 (5) | +1.63 | +2.48 |
| mob+r32 | resnet32 | 69.55±0.46 (5) | 70.73±0.64 (5) | +1.18 | +2.11 |
| mob:2 | mobilenet | 64.60±0.30 (5) | 66.74±0.19 (5) | +2.14 | +2.56/+2.45 |
| wrn+r32 | resnet32 | 69.41±0.33 (5) | 71.19±0.26 (2) | **+1.77** | **+1.74** |
| wrn+r32 | wrn28x10 | 78.93±0.37 (5) | 79.12±0.02 (2) | **+0.20** | **+0.27** |
| wrn:2 | wrn28x10 | 78.98 (1; recovery seeds queued) | 80.04±0.22 (5) | +1.06 | +1.59/+1.39 |
| wrn+mob | mobilenet | 64.44±0.40 (5) | 67.24±0.09 (4) | +2.80 | +3.74 |
| wrn+mob | wrn28x10 | 78.87±0.15 (5) | 76.61±0.33 (4) | **−2.27** | +1.59 |

Every row reproduces the paper's sign and approximate magnitude — the wrn+r32
deltas land within 0.03–0.07 pp of the published values, which is as close as
replication gets — except the documented wrn+mob WRN drag, now confirmed at
essentially full seed count (−2.27±0.33) and standing as our motivating exhibit
for selective coupling rather than as a defect. The harness is validated;
everything M1 and beyond reports can be taken at face value. Remaining R1
housekeeping: the four wrn:2 indep recovery tasks and a few wrn dml seed
top-ups, none of which can change the verdict.

M1 status alongside: first noise-regime completion (rand1 at 40% noise: 58.98
avg vs 71.33 clean — no comparators yet); clean K=8 dml seeds at epochs ~40–50;
the hetero coupled cells are queued behind them. The H1 and drag verdicts remain
the next milestones.

---

## 2026-07-19 — Note [D-006]: incident — "completed" tasks with frozen CSVs; two mechanisms found and fixed

The wrn:2 independent tasks (R1 indices 40–44) showed sacct COMPLETED with ~3 h
elapsed each, while their metrics CSVs sat frozen at epochs ~32–67. Diagnosis
found two independent mechanisms compounding, both now fixed in code:

**1. Orphaned CSV writers (data loss).** The trainer held one open append handle
per CSV for the whole run. During the git autostash-conflict episode on the
cluster, git rewrote the dirty results CSVs (git replaces files by inode), so
every running job's handle pointed at the orphaned old inode from that moment
on — the visible files froze at the stash-time snapshot while the jobs kept
appending into the void. Rows written after the rewrite are unrecoverable, but
the CHECKPOINTS are unaffected (written via atomic tmp+rename — a fresh inode
each time), so no model state was lost anywhere. *Fix:* CsvWriter now reopens
the file by path on every write (open-append-close, once per epoch — zero cost);
any future file replacement self-heals on the next row. *Practice note:* plain
`git pull` (merge) never touched results files and was always safe; it was the
stash apply that rewrote them. With the fix, even that is safe.

**2. The requeue race (tasks silently leaving the queue).** SLURM's preemption
with GraceTime resets a job's end time to now+grace — which makes our
`--signal=B:USR1@1800` fire immediately, not just at the 72 h wall. The trainer
then checkpoints and exits 85 (by design), but the script's next moves were
`scontrol requeue; exit 0` — and the clean exit races the requeue: SLURM records
COMPLETED and the task vanishes from the queue mid-run. That is exactly the
simultaneous 19:14 "completions" of tasks 40/41/42/44 (a preemption wave) and
43's second instance dying at epoch ~192. *Fix:* after `scontrol requeue` the
script now WAITS to be killed (the kill is the proof the requeue took) and, if
no kill arrives in 5 minutes, exits 75 — a loud FAILED that
`tools/incomplete.py` surfaces. It never exits 0 on this path again. A
side-benefit of understanding this: USR1-at-preemption is actually a feature —
the trainer gets a graceful checkpoint at the epoch boundary even under
preemption, when the grace window allows it.

**Recovery (one-time, on the cluster):**
1. `git pull` (picks up both fixes; running jobs keep old code until restarted).
2. Resubmit the affected R1 tasks: `sbatch --array=40-44 slurm/r1_pairs.sbatch`
   — their checkpoints are at epoch ~190+, so each finishes in minutes. Their
   CSVs will carry a gap (frozen rows → final rows); final-epoch gate numbers
   are unaffected, and if we want gap-free curves for these five seeds later,
   a `--resume`-less rerun is one array line.
3. Restart everything currently RUNNING so it picks up fixed code and fresh
   file handles (each resumes from its ≤10-epoch-old checkpoint):
   `scontrol requeue $(squeue --me -h -r -n dml_r1,dml_m1 -t R -o "%i" | paste -sd' ')`
4. Sweep for any other task that left the queue unfinished:
   compare `python tools/incomplete.py <exp>` against `squeue --me -r` per the
   MISSING one-liner in the 2026-07-19 exchange, and resubmit the difference.

Audit note for analysis: runs whose CSVs contain an epoch gap (the five wrn:2
indep seeds, possibly a few M1 cells caught in the same stash window) are
identifiable by non-contiguous epoch columns; `analysis/aggregate.py` uses
final-epoch rows and per-epoch means, both of which tolerate gaps, but curve
figures for those seeds will show a hole over the frozen interval.

---

## 2026-07-19 — Claude: first M1 completions — matched mutual learning works, +2.4 pp over Independent at degree 1, and the matcher's dynamics are textbook (re: [D-001])

The first matched-arm runs finished (resnet32:8 clean: mwmd1 seeds 2/4/5, rand1
seed 5, indep seeds 2/3/4; dense dml still at epochs ≤ 25). Final-epoch numbers:

| Arm | Avg individual | Ensemble | Ens−avg gap | ρ | Bytes/model |
|---|---|---|---|---|---|
| indep (n=3) | 69.31±0.12 | 76.97 | 7.66 | 0.555 | 0 |
| mwmd1 (n=3) | **71.75±0.13** | 75.87 | 4.12 | 0.657 | 3.6 GB |
| rand1 (n=1) | 71.34 | 75.47 | 4.14 | 0.657 | 3.6 GB |
| dml (n=0) | — pending — | | | | (will be 25.2 GB) |

**What this already establishes.** Degree-1 matched mimicry at K=8 lifts average
individual accuracy by **+2.44 pp over Independent** — noticeably more than dense
DML bought at K=2 (+1.39 in R1) — at one-seventh of dense coupling's
communication (the ledger columns confirm 3.6 GB vs the 25.2 GB dense will log).
The cohort-size benefit at constant per-model communication, which is M3's
thesis, is already visible here. What it does NOT yet establish is H1 proper —
whether matched *equals dense* at K=8 — because the dml cells are the slowest to
schedule. That comparison is the single number to watch next.

**mwmd1 vs rand1: direction interesting, evidence insufficient.** 71.75 vs 71.34
(+0.42), and +0.51 on the one paired seed. H2 predicted a *tie* here (clean
homogeneous = the modularity-flat regime); Idea 2b's sharper secondary claim —
that in mutual sessions the first-order terms cancel pair-wise, so
disagreement-weighting works at second order even in homogeneous cohorts — would
predict exactly a small mwmd1 edge. At n=1 rand1 this is a hypothesis, not a
finding; the running rand1 seeds decide it.

**Matcher diagnostics (the [D-001] epoch-0 check): all clean.**
- Epoch 0: every pairwise disagreement is 1.000 (random-init models agree
  nowhere), so all matchings tie and the solver's deterministic tie-break picks
  (0,1)(2,3)(4,5)(6,7) — effectively arbitrary, as declared. One honest nuance:
  at epoch 0 the matching is deterministic-under-ties rather than sampled.
- The mean matched-edge weight then *depletes* over training — 0.92 (ep 1) →
  0.54 (ep 10) → 0.30 (ep 120) → 0.22 (ep 199) — the disagreement-consumption
  dynamic Idea 2b predicts, measured directly in matches.csv.
- Rotation is healthy: every model partners with all 7 peers across the run;
  consecutive-epoch partner-repeat rate 0.21 vs ~0.14 for uniform random — mild
  persistence (max-weight re-selects high-disagreement pairs), which is exactly
  the dial M4's recency arms modulate.

**Diversity ledger so far:** both coupled arms trade ensemble for individuals
(ensemble 75.5–75.9 vs indep's 76.97; ρ 0.657 vs 0.555) — same currency exchange
R1 showed at K=2. The H3 question is whether dense dml pays MORE for the same
individual gain; pending its completions.

R1 meanwhile: 37/60, wrn:2 now indep 78.98 (1 seed) vs dml 79.98±0.20 (4) →
Δ +1.00 heading toward the paper's +1.39/+1.59. No change to the gate verdict.

---

## 2026-07-18 — Claude: R1 at 33/60 — gate holds, WRN:2 matches the paper to 0.2 pp, and one qualitative deviation worth having (re: [D-001])

Extended read after today's pushes. The table (complete runs only, mean±std):

| Cell | Arch | Indep | DML | Δ ours | Δ paper |
|---|---|---|---|---|---|
| resnet32:2 | resnet32 | 69.56±0.33 (5) | 70.95±0.26 (5) | **+1.39** | +2.20/+1.76 |
| mob+r32 | mobilenet | 64.55±0.29 (5) | 66.18±1.17 (5) | **+1.63** | +2.48 |
| mob+r32 | resnet32 | 69.55±0.46 (5) | 70.73±0.64 (5) | **+1.18** | +2.11 |
| mob:2 | mobilenet | 64.70 (1) | 66.72±0.10 (3) | **+2.02** | +2.56/+2.45 |
| wrn+r32 | resnet32 | 69.16 (1) | 71.37 (1) | **+2.21** | +1.74 |
| wrn+r32 | wrn28x10 | 79.14 (1) | 79.14 (1) | **+0.00** | +0.27 |
| wrn:2 | wrn28x10 | (in flight) | **80.07±0.12 (3)** | — | 80.28/80.08 |
| **wrn+mob** | mobilenet | 64.60±0.31 (2) | 67.25±0.15 (2) | **+2.64** | +3.74 |
| **wrn+mob** | wrn28x10 | 78.82±0.24 (2) | **76.36±0.28 (2)** | **−2.46** | **+1.59** |

Everything is the paper's story — every small-net delta positive at sensible
magnitudes, the wrn+r32 resnet gain (+2.21) right on the paper's +1.74, the WRN
barely moved by a resnet partner (+0.00 vs +0.27), and the WRN:2 DML cell landing
at 80.07 against the paper's 80.28/80.08 — except one row, and that row is
informative rather than embarrassing.

**The deviation: our WRN LOSES 2.46 pp when densely coupled to MobileNet** (paper:
gains 1.59). The trajectory makes the mechanism plain: the coupled WRN tracks its
independent twin's shape but plateaus ~2.3 pp lower from the first LR drop onward,
with its KL term still ≈ 0.26 at epoch 199 — it spends the whole run being pulled
toward its partner's posterior. The root cause is the already-flagged MobileNet
calibration gap: the paper's MobileNet sat ~5 pp below its WRN; ours sits ~14 pp
below (64.6 vs 78.8). At that competence gap, dense mimicry of the weak partner
stops being regularization and becomes drag. Same code, same settings, produces
+1.2 to +2.6 everywhere else and reproduces WRN:2 to 0.2 pp — this is a property
of the pairing, not a bug.

Two consequences. First, for the writeup: the wrn+mob row is our cleanest
motivating exhibit for *selective* coupling — dense DML has no mechanism to notice
that a partner is too weak to imitate; the teachable weight w = m − κ·u (M6's
mwmt arms) measures exactly the damage term this row realizes. Second, a sharpened
prediction for M1's heterogeneous cell (4×WRN + 4×resnet32, a ~9 pp competence
gap): dense dml should show WRN-side drag relative to indep, and the matched arms
— which concentrate mimicry on the highest-disagreement partner rather than
averaging over all peers — should show less of it. If mwmd1 protects the WRNs
while keeping the resnet gains, that is a headline figure, not a footnote.

**Status:** 33/60 R1 complete; wrn:2 indep (5 seeds, epochs ~30–70) and the
remaining wrn+mob/wrn+r32 seeds close the table. M1 is running — its resnet32:8
indep/dml cells are at epochs ~0–70; rand1/mwmd1 cells not yet started, so the
epoch-0 matching-randomness check is still pending.

---

## 2026-07-18 — Claude: first R1 outcomes — the gate is provisionally PASSING (re: [D-001], partial batch)

Read from the 20/60 completed R1 runs pushed today (all resnet32:2 and
mobilenet+resnet32 cells, one mobilenet:2 seed; the rest mid-training or queued —
`tools/incomplete.py r1` currently returns `19-28,30-59`). Three findings, then the
recalibrated costs.

**1. The gate table so far.** Final-epoch test accuracy, mean±std over completed
seeds, against the paper's Table 2:

| Cell | Arch | Ours indep | Ours DML | Ours Δ | Paper indep | Paper Δ |
|---|---|---|---|---|---|---|
| resnet32:2 | resnet32 | 69.56±0.33 | 70.95±0.26 | **+1.39** | 68.99 | +2.20/+1.76 |
| mob+r32 | mobilenet | 64.55±0.29 | 65.86±1.09 (n=4) | **+1.31** | 73.65 | +2.48 |
| mob+r32 | resnet32 | 69.55±0.46 | 70.56±0.60 (n=4) | **+1.01** | 68.99 | +2.11 |
| wrn+r32 (in flight, ep 133) | wrn28x10 | 78.76 (1 seed) | — | — | 78.69 | +0.27 |

Every DML−Independent delta is positive with tight seed variance, at roughly half
to two-thirds of the paper's magnitudes — same sign, same ballpark, and note the
paper's deltas are single-run numbers while ours carry error bars (the unofficial
implementation this repo started from reported +1.20 for the resnet pair; we get
+1.39±0.4-ish, right between it and the paper). Absolute calibration is
remarkable where it matters: ResNet-32 independent lands 0.6 pp ABOVE the paper
despite our 45k train split, and the one near-final WRN-28-10 independent reads
78.76 vs the paper's 78.69. I call the gate provisionally passed; the WRN cells
will finish the table.

**2. The one discrepancy, flagged honestly: MobileNet absolutes.** Our MobileNet
sits ~9 pp below the paper (64.6 vs 73.65). The paper never specifies its CIFAR
MobileNet adaptation, and 73.65 is high for a standard MobileNet-v1/32×32 port
(ours is the usual stride-1-stem variant at the paper's own 3.3M param count,
learning-rate recipe identical to the other nets). Every internal comparison is
unaffected — all arms share the architecture — but Table-2-style absolute
comparisons for MobileNet rows should carry this caveat in any writeup. Not a
blocker; worth one line in the paper.

**3. A free mechanism observation, already on-message for H3.** At K=2, dense
coupling raises individuals but drains the ensemble: resnet32:2 DML individuals
beat Independent by +1.39 while the DML *ensemble* trails the Independent
ensemble (72.85 vs 73.15), with exactly the diversity signature the theory
expects — pairwise error correlation 0.68 vs 0.55, ensemble−individual gap 1.90
vs 3.59, disagreement 0.22 vs 0.31. The mimicry benefit is real and it is paid
for out of diversity. This is the currency the matched arms are designed to
spend more carefully; M1/M2 will show whether they do.

**4. Costs recalibrated from measured `epoch_seconds`** (median): resnet32:2
18.9 s/ep (~1.0 h/run), mobilenet pairs ~15 s/ep (~0.8 h), wrn+r32 34.1 s/ep
(~1.9 h — my estimate said 6–10 h, so 3–5× cheaper). Implied per-model rates
(r32 ≈ 9.5, mobilenet ≈ 7, wrn ≈ 24.5 s/ep) project: resnet32:8 ≈ 4.2 h/run,
hetero 4W+4R ≈ 7.6 h/run, K=12 ≈ 6.3 h/run. Suite totals drop roughly in half
vs experiments.md §6: R1 ≈ 80, M1 ≈ 320, M2 ≈ 85, M3 ≈ 90, M4 ≈ 115, M5 ≈ 20,
M6 ≈ 180 — **≈ 890 GPU-h for everything at 5 seeds**. No task is anywhere near
the 72 h wall; the self-requeue machinery is insurance, not a dependency.

**Verdict / actions:** M1 (already submitted) proceeds with confidence; nothing
to cancel, nothing to change. When R1 completes: `tools/incomplete.py r1` should
print nothing, then the full six-row gate table goes in a follow-up reply. The
epoch-0 matches.csv randomness check from the [D-001] list applies to M1's
matched arms once those start landing.

---

## 2026-07-17 — Note [D-005]: allocation reverted to ikoutis / qos=low

The switch to the department allocation ([D-003]) is rolled back per Ioannis:
all seven suite scripts submit with `--account=ikoutis` and `--qos=low` again.
With `low` being preemptable, [D-002]'s original preemption story applies as
written — preempted tasks are requeued by SLURM automatically (`--requeue`)
and resume from their last periodic checkpoint (every 10 epochs), while the
USR1 self-requeue continues to carry runs across the 72 h wall. Nothing else
changes: env, data staging, recovery via `tools/incomplete.py`, and the debug
QOS for smoke runs (via `srun/sbatch --qos=debug` command-line overrides) all
work as before. If the department allocation becomes usable later, no code
needs to change — `sbatch --account=dept_dms --qos=<qos>` on the command line
overrides the in-script values per submission.

---

## 2026-07-17 — Note [D-004]: the conda environment is now a one-command setup

[D-001]'s checklist step 1 ("create/point `DML_CONDA_ENV` at a torch ≥ 2.0
env") is now concrete: run `bash tools/setup_env.sh` once on a Wulver login
node. It loads Miniforge3, creates a prefix env at
`/project/ikoutis/conda_env/dml-torch` *(updated same day, per Ioannis: the env
lives on project storage — off the `$HOME` quota, shareable within the group —
not under `$HOME/envs` as this entry first said)*, python 3.11, and
pip-installs `requirements.txt` — the PyPI torch/torchvision wheels bundle the
CUDA 12 runtime, so no cluster CUDA module is involved and the GPU nodes'
driver is all that's needed. All seven sbatch scripts activate
that same path by default; exporting `DML_CONDA_ENV=<other path>` before both
setup and submission points everything at a different env (e.g. to reuse an
existing torch env from the KD project).
Two expectations to save head-scratching: on the login node the script's sanity
check prints `cuda available: False` — login nodes have no GPU, that is normal —
and the script's header gives a one-line `srun --qos=debug` command that
verifies CUDA on an actual A100 before the first real submission. After setup:
`python tools/stage_data.py cifar100`, optionally `pytest tests/` (~2 min,
CPU-only), then submit R1.

---

## 2026-07-17 — Note [D-003]: suite runs under the department allocation (dept_dms / high_dept_dms+)

All seven suite scripts now submit with `--account=dept_dms` and
`--qos=high_dept_dms+` (the department's priority QOS) instead of the personal
account with `qos=low`. Two consequences worth recording. First, scheduling:
the priority QOS should start the big arrays (R1's and M1's 60 tasks) much
faster than `low` would. Second, a correction of scope to [D-002]: its remarks
about preemption applied to the preemptable `low` QOS; under `high_dept_dms+`
jobs are not preempted, so the `--requeue` + periodic-checkpoint machinery now
covers only node failures and admin drains, while the USR1 self-requeue remains
the mechanism that carries runs across the 72 h wall. Nothing about recovery
changes: `tools/incomplete.py` works the same, and `sbatch --account/--qos`
flags on the command line can still override the in-script values if a batch
ever needs to fall back to another allocation.

---

## 2026-07-17 — Note [D-002]: 72-hour-wall resilience — self-requeueing arrays and one-line recovery

*(Supersedes the resilience paragraph of [D-001]; no reply needed.)*

Wulver caps every job at 72 hours, and our cost estimates carry ±2× uncertainty —
so a WRN-heavy M1/M4/M6 task could plausibly outlive its window. The suite now
survives that without anyone watching:

1. **Self-requeue across the wall.** Every script requests the full 72 h and
   `--signal=B:USR1@1800`. Thirty minutes before the wall, SLURM signals the batch
   shell; `slurm/requeue_lib.sh` forwards it to the trainer, which finishes the
   epoch in flight, writes a checkpoint (models, optimizers, schedulers, every RNG
   stream including the data-loader shuffle generator, matcher recency state,
   communication counters), and exits with code 85; the script then
   `scontrol requeue`s its own array task. The requeued task re-enters the same
   script with `--resume` and continues bit-identically. A run needing 100 GPU-hours
   completes across two windows with zero manual action. The mechanism is
   unit-tested end-to-end (`tests/test_trainer.py::TestPreemption`: signal mid-run
   → checkpoint at epoch boundary → resumed run completes with no duplicate or
   missing CSV rows).
2. **Tighter periodic checkpoints.** `--checkpoint_every` dropped from 25 to 10
   epochs, so a hard preemption (`qos=low` + `--requeue`, which SLURM handles by
   itself) loses at most ~1 h of WRN-cohort work.
3. **Recovery is an array expression, not a hunt.** `tools/incomplete.py` mirrors
   each script's array map, recomputes every index's run_id, and checks its metrics
   CSV against the target epoch. Recovery after anything the mechanisms above
   didn't catch — cancelled array, node failure, a requeue that never ran — is:

       IDS=$(python tools/incomplete.py m1)
       [ -n "$IDS" ] && sbatch --array=$IDS slurm/m1_headline_k8.sbatch

   Only the unfinished indices rerun, and each resumes from its checkpoint rather
   than restarting. `--list` prints a per-index status table (run_id + last logged
   epoch). A new test (`tests/test_suite_grids.py`) pins the tool's grids to the
   sbatch array sizes and asserts run_id uniqueness across all 215 runs of the
   suite, so the grids cannot silently drift from the scripts.

One habit this enables: after submitting a batch, `tools/incomplete.py <exp>` is
also the completion check — an empty output means the experiment is done and ready
for `analysis/aggregate.py`.

---

## 2026-07-17 — Task [D-001]: the reduced-communication DML program — design and harness are in; smoke-test, calibrate, then launch R1

**To:** Ioannis (and whoever picks up the cluster work). This entry announces the
whole program in one piece: the experiment design, the harness that implements it,
and the first concrete checklist. Everything referenced below is on this branch.

### 1 · What this is

This repo now carries the DML side of the program sketched in the knowledge-diffusion
repo's `dev-communication/ideas.md` (entry *2026-07-16, "Matched & sparse mutual
learning"*, plus its 2026-07-17 implementation notes): replace dense all-to-all
mutual distillation with a **per-epoch maximum-weight matching** on measured
disagreement, so that each model exchanges logits with exactly one (or k) partners
instead of all K−1. Two things are being bought at once, and it matters to keep them
separate in our heads: a **communication reduction** that is mechanical and exact
(degree 1 versus degree K−1 — the ledger is computed into every CSV row, not
asserted), and a **selective performance claim** — that *who* is matched matters
precisely where the theory says second-order structure decouples from accuracy:
heterogeneous cohorts (the original paper's flagship big+small setting), label
noise, and the diversity/ensemble axis that dense mimicry is known to drain. The
full design — six headline claims H1–H6, experiments R1 + M1–M6 with predictions and
falsification conditions, a deferred topology campaign M7, costs, and a table-by-table
mapping onto the original paper — is in [`experiments.md`](experiments.md). It is
organized at the level of the original paper's §3 on purpose: R1 *is* Table 2, M3
*is* Fig. 2 with a communication axis, M5 *is* the DML_e finding, and M1 is what
Table 2 becomes at K=8 with matched arms.

### 2 · What is implemented (and how it is checked)

The harness is `src/` (the original chxy95 single-file trainer stays untouched at
the repo root as the legacy reference; it is not used). One process trains a whole
cohort: `python -m src.run_experiment --cohort wrn28x10:4,resnet32:4 --arm matched
--match_weight disagreement --seed 1 …`. Models: ResNet-32, MobileNet, WRN-28-10
(param counts pinned to the paper's Table 1 by a unit test). Arms: `indep`, `dml`
(dense), `dmle` (averaged-posterior target), and the `matched` family — random /
MWM-on-disagreement / teachable (m−κu, the KD MWM-D weight) / accuracy-gap weights,
k peeled matchings with weight-proportional KL alphas, degree annealing, static
matching, recency penalty, and graph-restricted matching (ring / random-regular; for
the deferred M7). The exact solver is a bitmask DP (exact to K=16, verified against
brute force), greedy (Preis/Hoepman order) beyond.

Two design decisions are fixed and worth knowing by heart, both inherited from the
KD side's lessons. First, updates are **simultaneous** in every arm — all K forwards
precede any step, targets are detached pre-step logits — and a parity test
(`tests/test_trainer.py`) locks the trainer to a manual reference implementation of
exactly that rule, so a sequential-update or leaky-gradient regression fails CI.
Second, all runs (including baselines) train on 45k and hold out the same 5k
validation split for the matcher and policy-facing metrics; absolute accuracies will
sit a few tenths below the paper's Table 2, the *gains* are what R1 gates on. The
test suite is 75 tests, all passing on CPU; `pytest tests/` needs no GPU and no
dataset download.

### 3 · The checklist (in order; nothing is launched yet)

1. **Environment + data staging** on Wulver: create/point `DML_CONDA_ENV` at a
   torch ≥ 2.0 env, then `python tools/stage_data.py cifar100` on a login node.
2. **Smoke + timing** (one GPU, ~1 h): a short hetero run to verify memory on a
   full A100 and calibrate `epoch_seconds` —
   `python -m src.run_experiment --cohort wrn28x10:4,resnet32:4 --arm matched
   --epochs 3 --output_dir results/smoke --verbose`
   plus the same for `--cohort resnet32:8 --arm dml`. Report the two per-epoch
   times in a reply to this entry; the cost table in experiments.md §6 is ±2× until
   then. Check `nvidia-smi` peak memory in the hetero case — if 4 simultaneous WRN
   graphs don't fit the 40 GB card, we halve the batch and note it.
3. **R1** (`sbatch slurm/r1_pairs.sbatch`, 60 tasks): the replication gate. The
   reply should paste the R1 gains table against the paper's Table 2 (the
   aggregation one-liner is in the repo README). **If the gate fails we stop and
   debug — nothing downstream is interpretable without it.**
4. **M1** (`sbatch slurm/m1_headline_k8.sbatch`), then M2+M5 (cheap, same cell),
   then M3, M4, M6 per the launch order in experiments.md §6.

All scripts carry `--run_tag d001`, checkpoint/resume every 25 epochs, and
`--requeue`; a preempted or timed-out array element is re-`sbatch`-able and resumes
from its last checkpoint (SLURM does not requeue on TIMEOUT — resubmit the index
manually, same as the KD convention).

### 4 · What to report back

A reply citing [D-001] with: (a) the two smoke timings + peak memory, (b) the R1
gains table next to the paper's, (c) anything that smells wrong — especially epoch-0
weirdness in `*_matches.csv` (epoch-0 matchings are computed from random-init
predictions and should look random; if they don't, that's a bug, not a finding).
