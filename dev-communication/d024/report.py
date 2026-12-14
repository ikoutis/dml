"""D-024. Validate runs.csv and score paired schedules from the repo root."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev

OUT = Path("results/campaign/d024_update_order")
CELLS = [(12, "dml"), (12, "rand1"), (8, "dml"), (8, "rand1"), (2, "dml")]
ORDERS = ("simultaneous", "sequential")
# Two-sided 95% Student t critical values keyed by planned number of seeds.
T975 = {5: 2.7764451052, 10: 2.2621571629, 15: 2.1447866879}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def plan():
    with Path(__file__).with_name("runs.csv").open(newline="") as f:
        runs = list(csv.DictReader(f))
    keys = {(k, a, s, o) for k, a in CELLS
            for s in range(1, 16 if k == 2 else 11) for o in ORDERS}
    tasks = [int(r["task"]) for r in runs if r["task"]]
    require(sorted(tasks) == list(range(75)), "Expected tasks 0-74 exactly once")
    for r in runs:
        k, a, s, o = int(r["K"]), r["arm"], int(r["seed"]), r["update_order"]
        keys.remove((k, a, s, o))  # Also rejects duplicates or unplanned seeds.
        require(int(r["d"]) == (k - 1 if a == "dml" else 1), r)
        new = s > 5 or (k == 12 and (o == "sequential" or a == "rand1"))
        tag = "d024" if new else ("d011" if k == 12 else "d001")
        require(bool(r["task"]) == new and r["run_tag"] == tag, r)
        label = a + ("-seq" if o == "sequential" else "")
        name = f"resnet32x{k}_cifar100_K{k}_{label}_seed{s:04d}_{tag}"
        archive = ("r4_update_order" if o == "sequential" else
                   {2: "r1_pairs", 8: "m1_headline", 12: "m7_topology"}[k])
        folder = OUT if new else Path("results/suite") / archive
        require(Path(r["metrics"]) == folder / (name + "_metrics.csv"), r)
        r.update(key=(k, a, s, o), name=name, label=label)
    require(not keys, f"Missing cells {keys}")
    return runs


def read_run(r, matches):
    k, arm, seed, order = r["key"]
    path = Path(r["metrics"])
    identity = dict(run_id=r["name"], run_tag=r["run_tag"])
    expected = dict(identity, dataset="cifar100", cohort=f"resnet32:{k}", K=k,
                    seed=seed, arm_label=r["label"], target="peers", epochs=200,
                    arm="dml" if arm == "dml" else "matched", k_current=r["d"],
                    split_seed=0, n_train=45000, n_valid=5000, n_test=10000,
                    label_noise_rate=0.0, actual_noise_rate=0.0, batch_size=64,
                    base_lr=0.1, momentum=0.9, weight_decay=0.0005, nesterov=True,
                    lr_step=60, lr_gamma=0.1, kd_T=1.0)
    if arm == "rand1":
        expected.update(k_matchings=1, match_weight="random", graph="complete",
                        rematch_every_epochs=1, recency_lambda=0.0, k_anneal="")
    if r["task"]:
        expected.update(comm_on=0, comm_block=0, kd_scale=1.0, comm_duty=1.0)
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    require([int(x["epoch"]) for x in rows] == list(range(200)), "Need epochs 0-199 in order")
    for i, x in enumerate(rows):
        for col, val in expected.items():
            require(x[col] == str(val), f"Epoch {i} {col}={x[col]}, expected {val}")
        require(x.get("update_order", "simultaneous") == order, "Wrong schedule")
        require(not x.get("labeled_slots") and "zombie_slot" not in x, "Unexpected arm")
        require(math.isclose(float(x["lr"]), 0.1 ** (1 + i // 60)), f"LR at epoch {i}")
        require(0 <= float(x["avg_test_acc"]) <= 1, f"Accuracy at epoch {i}")
    if arm == "rand1":
        edges = [[] for _ in rows]
        with path.with_name(r["name"] + "_matches.csv").open(newline="") as f:
            for m in csv.DictReader(f):
                epoch = int(m["epoch"])
                require(0 <= epoch < 200 and m["weight_mode"] == "random"
                        and m["layer"] == "0" and m["k"] == "1"
                        and all(m[c] == v for c, v in identity.items()), "Bad match row")
                edges[epoch].append(tuple(sorted((int(m["i"]), int(m["j"])))))
        for epoch, pairs in enumerate(edges):
            require(sorted(i for pair in pairs for i in pair) == list(range(k)),
                    f"Invalid matching at epoch {epoch}")
            pairs.sort()
        previous = matches.setdefault((k, seed), edges)
        require(previous == edges, "Schedules used different partners")
    return 100 * float(rows[-1]["avg_test_acc"])


def report(scores, archive):
    details, summary = [], []
    for k, a in CELLS + [(12, "interaction"), (8, "interaction")]:
        if archive and k == 12:
            continue  # M7 has the synchronous full-peer side only.
        last = 5 if archive else (15 if k == 2 else 10)
        groups = [(1, last)] if archive else [(1, last), (1, 5), (6, last)]
        def effect(seed, arm):
            return scores[k, arm, seed, ORDERS[0]] - scores[k, arm, seed, ORDERS[1]]
        values = {}
        for s in range(1, last + 1):
            if a == "interaction":
                sync = seq = ""
                delta = effect(s, "dml") - effect(s, "rand1")
            else:
                sync, seq = (scores[k, a, s, o] for o in ORDERS)
                delta = effect(s, a)
            values[s] = delta
            details.append([k, a, s, sync, seq, delta])
        for lo, hi in groups:
            seeds = range(lo, hi + 1)
            v = [values[s] for s in seeds]
            n, m, sd = len(v), mean(v), stdev(v)
            h = T975[n] * sd / math.sqrt(n)
            acc = (["", ""] if a == "interaction" else
                   [mean(scores[k, a, s, o] for s in seeds) for o in ORDERS])
            summary.append([k, a, f"{lo}-{hi}", n, *acc, m, sd, m-h, m+h,
                            sum(x > 0 for x in v), sum(x == 0 for x in v)])
            print(f"K={k:2} {a:11} seeds {lo:2}-{hi:2}  {m:+.4f} [{m-h:+.4f}, {m+h:+.4f}] pp")
    if not archive:
        for name, cols, data in [
            ("paired", "K,contrast,seed,sync_pct,seq_pct,difference_pp", details),
            ("summary", "K,contrast,seeds,n,sync_pct,seq_pct,mean_pp,sd_pp,lo95_pp,hi95_pp,positive,zero", summary)
        ]:
            with (OUT / f"{name}.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(cols.split(","))
                writer.writerows(data)


def pilot_budget(pilots):
    """Replace the K=12 forecasts with observed hours for each schedule and arm."""
    observed = {}
    for r in pilots:
        with Path(r["metrics"]).open(newline="") as f:
            seconds = [float(x["epoch_seconds"]) for x in csv.DictReader(f)]
        require(all(math.isfinite(t) and t > 0 for t in seconds), r["name"])
        hours = sum(seconds) / 3600
        observed[r["arm"], r["update_order"]] = hours
        print(f"Task {r['task']} | {r['arm']} {r['update_order']} | {hours:.2f} slice-hours")
    total = 0.0
    for r in plan():
        if r["task"]:
            total += (observed[r["arm"], r["update_order"]] if r["K"] == "12"
                      else float(r["additional_mig_slice_hours"]))
    left = total - sum(observed.values())
    print(f"Updated estimate for 75 tasks: {total:.1f} MIG slice-hours, "
          f"including {left:.1f} for the remaining 71. Excludes retries and overhead.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["archive", "check", "final"])
    # No choices= here: Python < 3.12 rejects an empty nargs="*" list against choices.
    p.add_argument("ids", nargs="*", type=int, metavar="ID")
    args = p.parse_args()
    if any(not 0 <= i <= 74 for i in args.ids):
        p.error("task IDs must be between 0 and 74")
    if (args.mode == "check") != bool(args.ids):
        p.error("Only check takes task IDs and it needs at least one")
    runs = plan()
    if args.mode == "archive":
        runs = [r for r in runs if not r["task"]]
    if args.mode == "check":
        runs = [r for r in runs if r["task"] and int(r["task"]) in args.ids]
    scores, matches, errors = {}, {}, []
    for r in runs:
        try:
            scores[r["key"]] = read_run(r, matches)
        except (OSError, KeyError, ValueError, TypeError, csv.Error) as exc:
            errors.append(f"{r['task'] or 'archive'} {r['name']} | {exc}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Validated {len(scores)} runs.")
    if args.mode != "check":
        report(scores, args.mode == "archive")
    elif set(args.ids) == {25, 30, 40, 50}:
        pilot_budget(runs)


if __name__ == "__main__":
    main()
