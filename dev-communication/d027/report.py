"""D-027. Validate the archive and replace exactly the 15 ambiguous LeNet runs."""
import argparse
import csv
from math import isclose
import os
from pathlib import Path
import shlex
from statistics import mean
import sys

from outcomes import scores, summarize

ARCHIVE = Path("results/suite/m7l_lenet")
OUT = Path("results/campaign/d027_lenet")
# Original D-013 array order. The graph argument for full-peer DML is the default.
ORDER = ("indep", "mwmd1", "topo-ring", "mwmd2", "topo-prism", "topo-rregular3",
         "topo-clusters2", "topo-clusters4", "dml")
GRAPHS = {"topo-clusters2": "clusters:2", "topo-clusters4": "clusters:4",
          "topo-prism": "prism", "topo-ring": "ring", "topo-rregular3": "rregular:3"}
DEGREES = dict(zip(ORDER, (0, 1, 2, 2, 3, 3, 1, 3, 11)))
REPLACE = (40, 41, 42, 43, 44, 21, *range(31, 40))


def original(task):
    label, seed = ORDER[task // 5], task % 5 + 1
    return label, seed, ARCHIVE / f"lenetx12_cifar100_K12_{label}_seed{seed:04d}_d013_metrics.csv"


def plan():
    with Path(__file__).with_name("runs.csv").open(newline="", encoding="utf-8-sig") as f:
        tasks = list(csv.DictReader(f))
    if len(tasks) != len(REPLACE):
        raise ValueError("Expected 15 replacements")
    for i, (task, prior) in enumerate(zip(tasks, REPLACE)):
        label, seed, old = original(prior)
        path = OUT / f"task-{i:02d}" / old.name.replace("_d013_", "_d027_")
        expected = dict(task=str(i), d013_task=str(prior), arm_label=label, seed=str(seed),
                        graph=GRAPHS.get(label, "complete"), archive_metrics=old.as_posix(),
                        metrics=path.as_posix())
        if any(task[k] != value for k, value in expected.items()):
            raise ValueError(f"Manifest mismatch for task {i}")
    return tasks


def validate(path, label, seed, new=False, duplicates=0, partial=False):
    """Never use a repeated endpoint to estimate accuracy. Return validated rows."""
    tag = "d027" if new else "d013"
    arm = "topology" if label in GRAPHS else ("matched" if label.startswith("mwmd") else label)
    expected = dict(run_id=path.name.removesuffix("_metrics.csv"), run_tag=tag,
                    dataset="cifar100", cohort="lenet:12", K=12, cohort_params=1089312,
                    arm=arm, arm_label=label, graph=GRAPHS.get(label, "complete"),
                    graph_seed=seed if label == "topo-rregular3" else 0, seed=seed,
                    k_current=DEGREES[label], target="peers", epochs=200, n_train=45000,
                    n_valid=5000, n_test=10000, batch_size=64, base_lr=0.1, momentum=0.9,
                    weight_decay=0.0005, nesterov=True, lr_step=60, lr_gamma=0.1,
                    kd_T=1.0, split_seed=0, label_noise_rate=0.0, actual_noise_rate=0.0)
    if new:
        expected.update(kd_scale=1.0, comm_on=0, comm_block=0, comm_accounting="p2p",
                        comm_duty=1.0, k_matchings=1, k_anneal="")
    if arm == "matched":
        expected.update(k_matchings=DEGREES[label], match_weight="disagreement",
                        peel_weighting="weight", rematch_every_epochs=1)
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    epochs = [int(row["epoch"]) for row in rows]
    if duplicates:
        if (len(rows) != 200 + duplicates or set(epochs) != set(range(200))
                or epochs.count(199) != 2):
            raise ValueError(f"{path}: D-013 duplicate pattern has changed")
    elif (len(rows) > 200 or (not partial and len(rows) != 200)
          or epochs != list(range(len(rows)))):
        raise ValueError(f"{path}: missing, repeated or out-of-order epochs")
    for row, epoch in zip(rows, epochs):
        where = f"{path} epoch {epoch}"
        for field, value in expected.items():
            if row.get(field) != str(value):
                raise ValueError(f"{where}: {field}={row.get(field)} expected {value}")
        if (row.get("update_order", "simultaneous") != "simultaneous"
                or row.get("labeled_slots") or "zombie_slot" in row
                or not isclose(float(row["lr"]), .1 ** (1 + epoch // 60))):
            raise ValueError(f"{where}: changed schedule, label access or teacher fault")
        acc = scores(row)
        if (not all(0 <= x <= 100 for x in acc)
                or not isclose(mean(acc), 100*float(row["avg_test_acc"]), abs_tol=1e-8)
                or not all(row[f"model_{i:02d}_arch"] == "lenet" for i in range(12))):
            raise ValueError(f"{where}: inconsistent learner scores or architectures")
        if float(row["comm_logit_floats_epoch"]) != DEGREES[label] * 45000 * 100:
            raise ValueError(f"{where}: unexpected volume")
        # A nonfinite loss can accompany genuine collapse. Record it, never select runs by it.
    return rows


def audit(tasks):
    replace = {int(t["d013_task"]): t for t in tasks}
    retained = []
    for i in range(45):
        label, seed, path = original(i)
        extra = int(replace[i]["archive_rows"]) - 200 if i in replace else 0
        rows = validate(path, label, seed, duplicates=extra)
        if i not in replace:
            retained.append((label, seed, path, rows[-1]))
    print(f"D-013 verified: {len(retained)} intact, {len(tasks)} with repeated epochs.")
    return retained


def replacement(task, partial=False):
    path = Path(task["metrics"])
    label, seed = task["arm_label"], int(task["seed"])
    return validate(path, label, seed, new=True, partial=partial)


def command(task):
    label, graph = task["arm_label"], task["graph"]
    args = [sys.executable, "-m", "src.run_experiment",
            "--dataset", "cifar100", "--data_dir", "data", "--split_seed", "0",
            "--n_valid", "5000", "--cohort", "lenet:12", "--seed", task["seed"],
            "--arm", "dml" if label == "dml" else "topology", "--graph", graph,
            "--graph_seed", "0", "--target", "peers", "--update_order", "simultaneous",
            "--label_noise_rate", "0", "--kd_T", "1", "--kd_scale", "1",
            "--epochs", "200", "--batch_size", "64", "--eval_batch_size", "500",
            "--num_workers", "4", "--lr", "0.1", "--momentum", "0.9",
            "--weight_decay", "0.0005", "--nesterov", "true", "--lr_step", "60",
            "--lr_gamma", "0.1", "--comm_accounting", "p2p", "--device", "cuda",
            "--run_tag", "d027", "--output_dir", str(Path(task["metrics"]).parent),
            "--checkpoint_every", "10", "--resume", "--verbose"]
    return args


def start(task):
    # The launcher holds this file lock across training, signal handling and validation.
    import fcntl
    lock = Path(task["metrics"]).parent / ".writer.lock"
    if not os.path.samestat(os.fstat(9), lock.stat()):
        raise ValueError("Use launch.sbatch to acquire the task lock")
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = Path(task["metrics"])
    checkpoint = path.with_name(path.name.replace("_metrics.csv", "_ckpt.pt"))
    if path.exists():
        history = replacement(task, partial=True)
        if len(history) == 200:
            print(f"Already complete and validated: {path}")
            return
        if history and not checkpoint.is_file():
            raise ValueError(f"Partial run without checkpoint: preserve {path.parent} before restarting")
    elif checkpoint.exists():
        raise ValueError(f"Checkpoint without metrics in {path.parent}")
    import torch
    import torchvision
    import numpy
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check the allocation.")
    print("Versions", sys.version, torch.__version__, torchvision.__version__, numpy.__version__,
          torch.version.cuda, torch.cuda.get_device_name(0),
          f"{torch.cuda.get_device_properties(0).total_memory/2**30:.2f} GiB", flush=True)
    args = command(task)
    print(shlex.join(args), flush=True)
    os.execv(args[0], args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["archive", "plan", "train", "check", "final"])
    parser.add_argument("id", type=int, nargs="?", choices=range(15))
    args = parser.parse_args()
    if (args.action in ("train", "check")) != (args.id is not None):
        parser.error("Only train and check take a task ID")
    tasks = plan()
    if args.action == "plan":
        for t in tasks:
            print(t["task"], shlex.join(command(t)))
    elif args.action == "train":
        start(tasks[args.id])
    elif args.action == "check":
        replacement(tasks[args.id])
        print(f"Task {args.id}: 200 unique epochs in order.")
    else:
        records = audit(tasks)
        if args.action == "final":
            for t in tasks:
                rows = replacement(t)
                records.append((t["arm_label"], int(t["seed"]), Path(t["metrics"]), rows[-1]))
            summarize(records, OUT)


if __name__ == "__main__":
    main()
