"""Validate D-026 and compare final test accuracies on the same seeds."""
import argparse
import csv
import math
from collections import deque
from pathlib import Path
from statistics import mean, stdev

ARCHIVE = Path("results/suite/r7_partial_supervision")
OUT = Path("results/campaign/d026_equal_weights")
SEEDS = range(1, 4)
SLOTS = range(12)
T2 = 4.3026527297  # Two-sided 95% Student t interval for three pairs.


def stem(policy, seed, new=False):
    name = {"ring": "topo-ring", "full": "dml", "fixed": "rand2",
            "reassigned": "rand2"}[policy]
    if new:
        name += "-unif"
    if policy == "fixed":
        name += "-static"
    tag = "d026" if new else ("d023" if policy == "fixed" else "d022")
    return (OUT if new else ARCHIVE) / (
        f"resnet32x12_cifar100_K12_{name}-lab0-1-2_seed{seed:04d}_{tag}")


def plan():
    tasks = [("reassigned", s) for s in SEEDS] + [("fixed", s) for s in range(1, 7)]
    with Path(__file__).with_name("runs.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(tasks):
        raise ValueError("Expected nine tasks")
    for i, (policy, seed) in enumerate(tasks):
        expected = dict(task=str(i), policy=policy, seed=str(seed),
                        rematch_every_epochs=str(int(policy == "reassigned")),
                        metrics=stem(policy, seed, True).as_posix() + "_metrics.csv",
                        archive_metrics=stem(policy, seed).as_posix() + "_metrics.csv")
        if rows[i] != expected:
            raise ValueError(f"Unexpected manifest row for task {i}: {rows[i]}")
    return tasks


def verify(row, expected, where):
    for key, value in expected.items():
        if row.get(key) != str(value):
            raise ValueError(f"{where}: expected {key}={value}, got {row.get(key)}")


def accuracy(base, policy, seed):
    path = f"{base}_metrics.csv"
    degree = 11 if policy == "full" else 2
    arm = {"ring": "topology", "full": "dml"}.get(policy, "matched")
    expected = dict(run_id=base.name, run_tag=base.name[-4:], seed=seed,
                    arm=arm, arm_label=base.name.split("_")[3], target="peers",
                    graph="ring" if policy == "ring" else "complete", k_current=degree,
                    cohort="resnet32:12", K=12, labeled_slots="0,1,2", dataset="cifar100",
                    n_train=45000, n_valid=5000, n_test=10000, split_seed=0,
                    label_noise_rate=0.0, actual_noise_rate=0.0, batch_size=64,
                    epochs=200, base_lr=0.1, momentum=0.9, weight_decay=0.0005,
                    nesterov=True, lr_step=60, lr_gamma=0.1, kd_T=1.0, kd_scale=1.0,
                    comm_accounting="p2p", comm_on=0, comm_block=0, comm_duty=1.0)
    if arm == "matched":
        expected.update(k_matchings=2, k_anneal="", match_weight="random",
                        rematch_every_epochs=int(policy == "reassigned"), recency_lambda=0.0,
                        peel_weighting="uniform" if base.parent == OUT else "weight")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 200:
        raise ValueError(f"{path}: expected 200 epochs, got {len(rows)}")
    for i, row in enumerate(rows):
        where = f"{path} epoch {i}"
        verify(row, expected, where)
        if (row.get("update_order", "simultaneous") != "simultaneous" or "zombie_slot" in row
                or int(row["epoch"]) != i or not math.isclose(float(row["lr"]), 0.1 ** (1 + i // 60))):
            raise ValueError(f"{where}: wrong schedule or faulty teacher")
        if (float(row["comm_logit_floats_epoch"]) != 45000 * 100 * degree
                or float(row["comm_matcher_ints_epoch"]) != 0):
            raise ValueError(f"{where}: wrong communication volume")
        scores = [float(row[f"model_{slot:02d}_test_acc"]) for slot in SLOTS]
        ensemble = float(row["ensemble_test_acc"])
        if not all(0 <= x <= 1 for x in scores + [ensemble]):
            raise ValueError(f"{where}: invalid accuracy")
        for group, values in (("labeled", scores[:3]), ("unlabeled", scores[3:])):
            if not math.isclose(mean(values), float(row[f"avg_test_acc_{group}"])):
                raise ValueError(f"{where}: wrong {group} mean")
    return [100 * x for x in scores], 100 * ensemble


def edges(base, policy):
    """Read the two perfect matchings per refresh. Raw edge scores select teachers."""
    path = f"{base}_matches.csv"
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    draws = 1 if policy == "fixed" else 200
    if len(rows) != 12 * draws:
        raise ValueError(f"{path}: expected {12 * draws} edges, got {len(rows)}")
    result = []
    for epoch in range(draws):
        draw = {}
        for layer in (0, 1):
            start = 12 * epoch + 6 * layer
            seen = set()
            for row in rows[start:start + 6]:
                verify(row, dict(run_id=base.name, run_tag=base.name[-4:], epoch=epoch,
                                 layer=layer, k=2, weight_mode="random", solver="exact"), path)
                a, b = sorted((int(row["i"]), int(row["j"])))
                weight = float(row["weight"])
                if a == b or (a, b) in draw or not 0 <= weight <= 1:
                    raise ValueError(f"{path}: invalid edge at epoch {epoch}")
                seen.update((a, b))
                draw[a, b] = (layer, weight)
            if seen != set(SLOTS):
                raise ValueError(f"{path}: incomplete matching at epoch {epoch}")
        result.append(draw)
    return result


def task(policy, seed, new):
    old = stem(policy, seed)
    reference = edges(old, policy)
    if not new:
        accuracy(old, policy, seed)
        return reference
    base = stem(policy, seed, True)
    scores, ensemble = accuracy(base, policy, seed)
    if edges(base, policy) != reference:
        raise ValueError(f"{base}: matching or edge score differs from {old}")
    return scores, ensemble, reference


def learner_rows(policy, seed, scores, draws):
    graph = [set() for _ in SLOTS]
    first = {}
    for epoch, draw in enumerate(draws, start=1):
        for a, b in draw:
            if epoch == 1:
                graph[a].add(b)
                graph[b].add(a)
            if a < 3 <= b:
                first.setdefault(b, epoch)
    dist = dict.fromkeys(range(3), 0)
    queue = deque(dist)
    while queue:
        a = queue.popleft()
        for b in graph[a]:
            if b not in dist:
                dist[b] = dist[a] + 1
                queue.append(b)
    for slot in SLOTS:
        yield dict(policy=policy, seed=seed, slot=slot, labeled=slot < 3,
                   initial_hops=dist.get(slot, "unreachable"),
                   first_labeled_teacher_epoch=first.get(slot, ""), test_pct=scores[slot])


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(runs):
    learners, pairs, summary = [], [], []
    groups = {}
    for key, (scores, ensemble, draws) in runs.items():
        learners.extend(learner_rows(*key, scores, draws))
        groups[key] = dict(unlabeled=mean(scores[3:]), labeled=mean(scores[:3]), ensemble=ensemble)
    for group in ("unlabeled", "labeled", "ensemble"):
        for s in SEEDS:
            ring, full, rand, fixed = [groups[p, s][group] for p in
                                       ("ring", "full", "reassigned", "fixed")]
            pairs.append(dict(seed=s, group=group, ring_pct=ring, full_pct=full,
                              reassigned_pct=rand, fixed_pct=fixed, reassigned_minus_ring_pp=rand-ring,
                              full_minus_reassigned_pp=full-rand, reassigned_minus_fixed_pp=rand-fixed))
        for left, right in (("reassigned", "ring"), ("full", "reassigned")):
            a = [groups[left, s][group] for s in SEEDS]
            b = [groups[right, s][group] for s in SEEDS]
            delta = [x-y for x, y in zip(a, b)]
            gap, half = mean(delta), T2 * stdev(delta) / math.sqrt(len(delta))
            summary.append(dict(group=group, left=left, right=right, seeds=len(delta),
                                left_pct=mean(a), right_pct=mean(b), left_minus_right_pp=gap,
                                ci95_low_pp=gap-half, ci95_high_pp=gap+half))
            print(f"{group}: {left} minus {right} {gap:+.4f} pp "
                  f"(95% CI {gap-half:+.4f} to {gap+half:+.4f})")
    write_csv("learners.csv", learners)
    write_csv("paired.csv", pairs)
    write_csv("summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["archive", "check", "final"])
    parser.add_argument("task", nargs="?", type=int, choices=range(9))
    args = parser.parse_args()
    if (args.mode == "check") != (args.task is not None):
        parser.error("Supply one task ID only for check")
    tasks = plan()
    if args.mode == "check":
        scores, _, _ = task(*tasks[args.task], new=True)
        print(f"Task {args.task} validated. Unlabeled accuracy {mean(scores[3:]):.4f}%")
        return

    runs = {}
    for policy in ("ring", "full"):
        step = 1 if policy == "ring" else 11
        graph = {(i, j) for i in SLOTS for j in SLOTS if i < j and min(j-i, 12-j+i) <= step}
        for s in SEEDS:
            runs[policy, s] = (*accuracy(stem(policy, s), policy, s), [graph])
        print(f"{policy}: three controls validated, unlabeled mean "
              f"{mean(mean(runs[policy, s][0][3:]) for s in SEEDS):.4f}%")

    starts = {}
    for policy, seed in tasks:
        result = task(policy, seed, new=args.mode == "final")
        if args.mode == "final":
            runs[policy, seed] = result
            starts[policy, seed] = result[2][0]
        else:
            starts[policy, seed] = result[0]
    for s in SEEDS:
        if starts["fixed", s] != starts["reassigned", s]:
            raise ValueError(f"Seed {s}: starting graphs differ")
    print("Nine matching schedules validated, with identical starts for seeds 1-3.")
    if args.mode == "final":
        report(runs)


if __name__ == "__main__":
    main()
