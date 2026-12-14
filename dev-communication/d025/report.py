"""Check D-025 runs and compare final accuracy within each (K, seed) pair."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev

OUT = Path("results/campaign/d025_uniform_cohorts")
ARCHIVES = {4: "m3_cohort_scaling", 8: "m1_headline"}
T4 = 2.7764451052  # Two-sided 95% Student t interval with five pairs.


def plan():
    with Path(__file__).with_name("runs.csv").open(newline="") as f:
        runs = list(csv.DictReader(f))
    if len(runs) != 10:
        raise ValueError("Expected ten tasks")
    for i, run in enumerate(runs):
        k, seed = (4 if i < 5 else 8), i % 5 + 1
        prefix = f"resnet32x{k}_cifar100_K{k}_"
        new = OUT / f"{prefix}unif1-step_seed{seed:04d}_d025_metrics.csv"
        old = (Path("results/suite") / ARCHIVES[k] /
               f"{prefix}dml_seed{seed:04d}_d001_metrics.csv")
        if run != dict(task=str(i), K=str(k), seed=str(seed),
                       metrics=new.as_posix(), full_peer_metrics=old.as_posix()):
            raise ValueError(f"Unexpected manifest row for task {i}: {run}")
    return runs


def accuracy(run, sampled):
    k = int(run["K"])
    path = Path(run["metrics" if sampled else "full_peer_metrics"])
    expected = dict(run_id=path.name[:-len("_metrics.csv")],
                    run_tag="d025" if sampled else "d001",
                    arm="sampled" if sampled else "dml",
                    arm_label="unif1-step" if sampled else "dml",
                    k_current=1 if sampled else k - 1, target="peers",
                    dataset="cifar100", cohort=f"resnet32:{k}", K=k,
                    seed=run["seed"], split_seed=0, label_noise_rate=0.0,
                    actual_noise_rate=0.0, n_train=45000, n_valid=5000, n_test=10000,
                    epochs=200, batch_size=64, base_lr=0.1, momentum=0.9,
                    weight_decay=0.0005, nesterov=True, lr_step=60, lr_gamma=0.1,
                    kd_T=1.0)
    if sampled:
        expected.update(resample="step", k_matchings=1, comm_accounting="p2p",
                        comm_on=0, comm_block=0, comm_duty=1.0, kd_scale=1.0)
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 200:
        raise ValueError(f"{path}: expected 200 epochs, found {len(rows)}")
    for i, row in enumerate(rows):
        where = f"{path} epoch {i}"
        for key, value in expected.items():
            if row.get(key) != str(value):
                raise ValueError(f"{where}: expected {key}={value}, got {row.get(key)}")
        # The trainer omits update_order for synchronous runs.
        if (row.get("update_order", "simultaneous") != "simultaneous"
                or row.get("labeled_slots") or "zombie_slot" in row):
            raise ValueError(f"{where}: unexpected schedule or supervision")
        if int(row["epoch"]) != i or not math.isclose(float(row["lr"]), 0.1 ** (1 + i // 60)):
            raise ValueError(f"{where}: incorrect epoch or learning rate")
        if not 0 <= float(row["avg_test_acc"]) <= 1:
            raise ValueError(f"{where}: invalid accuracy")
        if sampled and (float(row["comm_logit_floats_epoch"]) != 45000 * 100
                        or float(row["comm_matcher_ints_epoch"]) != 0):
            raise ValueError(f"{where}: expected one prediction per example and no matching")
    return 100 * float(rows[-1]["avg_test_acc"])


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["archive", "check", "final"])
    parser.add_argument("task", nargs="?", type=int, choices=range(10))
    args = parser.parse_args()
    if (args.mode == "check") != (args.task is not None):
        parser.error("Supply one task ID only for check")
    runs = plan()
    if args.mode == "check":
        score = accuracy(runs[args.task], True)
        print(f"Task {args.task} validated. Final accuracy {score:.4f}%")
        return

    pairs, summary = [], []
    for k in ARCHIVES:
        group = [r for r in runs if int(r["K"]) == k]
        full = [accuracy(r, False) for r in group]
        print(f"K={k}: {len(group)} full-peer runs validated, mean {mean(full):.4f}%")
        if args.mode == "archive":
            continue
        one = [accuracy(r, True) for r in group]
        gaps = [a - b for a, b in zip(full, one)]
        for r, a, b in zip(group, full, one):
            pairs.append(dict(K=k, seed=r["seed"], full_pct=a, one_pct=b,
                              full_minus_one_pp=a - b))
        gap = mean(gaps)
        half = T4 * stdev(gaps) / math.sqrt(len(gaps))
        summary.append(dict(K=k, seeds=len(gaps), full_pct=mean(full), full_sd=stdev(full),
                            one_pct=mean(one), one_sd=stdev(one), full_minus_one_pp=gap,
                            ci95_low_pp=gap - half, ci95_high_pp=gap + half))
        print(f"One teacher {mean(one):.4f}%, full minus one {gap:+.4f} pp "
              f"(95% CI {gap - half:+.4f} to {gap + half:+.4f})")
    if args.mode == "final":
        write_csv("paired.csv", pairs)
        write_csv("summary.csv", summary)


if __name__ == "__main__":
    main()
