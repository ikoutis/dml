"""Recompute Appendix F.3 from one validated endpoint per (method, seed)."""

import csv
from math import isfinite
from pathlib import Path
from statistics import mean, stdev


# Order in Figure F.1 and Table F.3.
ARMS = ("indep", "topo-clusters2", "topo-clusters4", "topo-ring", "topo-prism",
        "mwmd1", "mwmd2", "topo-rregular3", "dml")
SLOTS = range(12)


def scores(row):
    # Use the saved per-learner test fractions before any rounding. Exactly
    # 100 correct out of 10,000 counts as chance, including for timing.
    return [100 * float(row[f"model_{i:02d}_test_acc"]) for i in SLOTS]


def ring_onsets(path):
    """First one-based epoch from which each learner stays at 1% until the end."""
    onset = [1] * len(SLOTS)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            for i, value in enumerate(scores(row)):
                if value != 1:
                    onset[i] = int(row["epoch"]) + 2  # next epoch, one-based
    return onset


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(records, out):
    """Combine 30 retained runs and 15 replacements. Missing estimates stay blank."""
    runs = {}
    for arm, seed, path, row in records:
        if (arm, seed) in runs:
            raise ValueError(f"Duplicate endpoint for {arm}, seed {seed}")
        runs[arm, seed] = Path(path), row
    if set(runs) != {(arm, seed) for arm in ARMS for seed in range(1, 6)}:
        raise ValueError("Expected the nine LeNet methods with seeds 1 through 5 each")

    learners, summary = [], []
    for arm in ARMS:
        seed_means = []
        failures = 0
        for seed in range(1, 6):
            path, row = runs[arm, seed]
            acc = scores(row)
            survivors = [x for x in acc if x != 1]
            failed = len(SLOTS) - len(survivors)
            failures += failed
            avg = mean(survivors) if survivors else None
            if avg is not None:
                seed_means.append(avg)
            onset = [None] * len(SLOTS)
            if arm == "topo-ring" and not survivors:
                onset = ring_onsets(path)
                print(f"Ring seed {seed}, persistent chance from epoch by slot (0-11): {onset}")
            for i, value in enumerate(acc):
                learners.append(dict(
                    arm=arm, seed=seed, slot=i, source=path.as_posix(),
                    run_tag=row["run_tag"], accuracy_pct=value, failed=int(value == 1),
                    nonfinite_final_train_loss=int(not isfinite(float(row[f"model_{i:02d}_train_loss"]))),
                    cohort_collapsed=int(not survivors), seed_survivor_mean_pct=avg,
                    ring_persistent_chance_epoch=onset[i]))

        # Each seed with survivors contributes equally, irrespective of how
        # many learners survive that seed. Counts use all five seeds.
        n = len(seed_means)
        avg = mean(seed_means) if n else None
        if arm == "indep":
            baseline = avg
        delta = avg - baseline if avg is not None and baseline is not None else None
        summary.append(dict(
            arm=arm, runs=5, collapsed=5-n, failed_learners=failures,
            surviving_runs=n, survivor_mean_pct=avg,
            survivor_sd_pct=stdev(seed_means) if n > 1 else None,
            minus_independent_pp=delta))
        gap = f"{delta:+.2f} pp" if delta is not None else "undefined"
        print(f"{arm:16} {5-n}/5 collapses, {n} runs with survivors, "
              f"gap to independent {gap}")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "learners.csv", learners)
    write_csv(out / "summary.csv", summary)
    print(f"Collapsed cohorts: {sum(r['collapsed'] for r in summary)}/45. "
          f"Failed independent learners: {summary[0]['failed_learners']}/60.")
