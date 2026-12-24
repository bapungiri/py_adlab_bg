"""Cohort-pooled RNN on animal choices, tested by leave-one-rat-out and across cohorts.

One SLURM array task = (iteration, held-out rat). The task fits one 'VanillaRNNModel'
(no rat identity) to the other rats of the held-out rat's cohort, then scores it on:

    held_out      the held-out rat, all of its windows (a rat the network never saw)
    cross_cohort  every rat of the other cohort, all windows (also never seen)
    train         each training rat on the windows it was trained on

Sessions follow 'fit_rnn.py': each rat's first 30 days are dropped and blocks
shorter than 100 trials removed. Each training rat contributes N_WINDOWS randomly
drawn windows (all of them if it has fewer) and counts equally in the loss.
Iterations redraw the windows and the weight initialisation.

    python fit_rnn_pooled.py --list                  # task index mapping
    sbatch --array=0-104 job_fit_rnn_pooled.slurm    # all tasks
    python fit_rnn_pooled.py --merge <array job id>  # combine the partial tables
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import mab_subjects
from banditpy.models import PooledRNNFit2Arm

COHORTS = {
    "unstruc": mab_subjects.unstruc.p8020_good_intact_sess,
    "struc": mab_subjects.struc.p8020_good_intact_sess,
}
RATS = [e for exps in COHORTS.values() for e in exps]
N_ITER = 5
TASKS = [(it, exp) for it in range(N_ITER) for exp in RATS]

HIDDEN_SIZE = 48
N_WINDOWS = 30  # per training rat; the smallest rats (BGF10, BGF12) have 32-33
SEGMENT_STARTS = "window"
N_EPOCHS = 500
LR = 1e-3
SAVE_NAME = f"fit_rnn_pooled_p8020_intact_N{HIDDEN_SIZE}"

RESULTS_DIR = Path("/mnt/pve/Homes/bapun/Data/results")
PARTIALS_DIR = RESULTS_DIR / "partials" / SAVE_NAME


def prep(exp):
    """Task as in fit_rnn.py: drop the first 30 days, blocks of >= 100 trials, window ids."""
    task = exp.b2a
    task.auto_block_window_ids()
    start, stop = task.datetime[0], task.datetime[-1]
    if pd.Timedelta(stop - start).days > 30:
        task = task.filter_by_datetime(start=start + pd.Timedelta(days=30))
    return task.filter_by_trials(min_trials=100)


def sample_windows(task, n, rng):
    """Keep 'n' randomly drawn windows of 'task' (all of them if it has fewer)."""
    ids = np.unique(task.window_ids)
    if len(ids) > n:
        ids = rng.choice(ids, size=n, replace=False)
    return task._filtered(np.isin(task.window_ids, ids))


def run_task(task_index, n_epochs=N_EPOCHS):
    iteration, held = TASKS[task_index]
    cohort = held.group_tag
    other = "struc" if cohort == "unstruc" else "unstruc"
    train_exps = [e for e in COHORTS[cohort] if e.sub_name != held.sub_name]
    print(f"Task {task_index}: iteration {iteration}, held out {held.sub_name} ({cohort}); "
          f"training on {len(train_exps)} rats, {N_WINDOWS} windows each", flush=True)

    # windows depend on (iteration, rat) only, so a rat gets the same draw in every
    # fold of an iteration
    train_tasks = []
    for e in train_exps:
        rng = np.random.default_rng([iteration, RATS.index(e)])
        train_tasks.append(sample_windows(prep(e), N_WINDOWS, rng))

    t0 = time.time()
    fit = PooledRNNFit2Arm(train_tasks, hidden_size=HIDDEN_SIZE, segment_starts=SEGMENT_STARTS,
                           seed=1000 * iteration + task_index)
    fit.fit(n_epochs=n_epochs, lr=LR, progress_bar=True)
    print(f"Trained in {(time.time() - t0) / 60:.1f} min, final loss {fit.nll_history[-1]:.4f}", flush=True)

    base = dict(task_index=task_index, iteration=iteration, held_out=held.sub_name,
                train_cohort=cohort, hidden_size=HIDDEN_SIZE, n_windows=N_WINDOWS,
                segment_starts=SEGMENT_STARTS, n_epochs=n_epochs, final_train_loss=fit.nll_history[-1])
    rows = [dict(base, eval_rat=held.sub_name, eval_cohort=cohort, split="held_out", **fit.evaluate(prep(held)))]
    for e in COHORTS[other]:
        rows.append(dict(base, eval_rat=e.sub_name, eval_cohort=other, split="cross_cohort", **fit.evaluate(prep(e))))
    for e, t in zip(train_exps, train_tasks):
        rows.append(dict(base, eval_rat=e.sub_name, eval_cohort=cohort, split="train", **fit.evaluate(t)))
    df = pd.DataFrame(rows)

    run_dir = PARTIALS_DIR / os.environ.get("SLURM_ARRAY_JOB_ID", "local")
    run_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{task_index:03d}_it{iteration}_{held.sub_name}"
    df.to_pickle(run_dir / f"{stem}.pkl")
    fit.save(run_dir / f"{stem}.pt", extra=dict(base, train_rats=[e.sub_name for e in train_exps]))
    print(f"Wrote {run_dir / stem}.pkl/.pt", flush=True)
    return df


def merge(job_id, allow_missing=False):
    run_dir = PARTIALS_DIR / job_id
    files = sorted(run_dir.glob("*.pkl"))
    done = {int(f.name.split("_", 1)[0]) for f in files}
    missing = sorted(set(range(len(TASKS))) - done)
    if missing and not allow_missing:
        sys.exit(f"Not merging {run_dir}: missing tasks {missing}")
    df = pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)
    try:
        mab_subjects.GroupData().save(df, SAVE_NAME, write_stub=False)
    except Exception:
        df.to_csv(RESULTS_DIR / f"{SAVE_NAME}.csv", index=False)
    print(f"Merged {len(files)} tasks from {run_dir} -> {SAVE_NAME}" + (f" (missing {missing})" if missing else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-index", type=int, default=None, help="defaults to SLURM_ARRAY_TASK_ID")
    ap.add_argument("--n-epochs", type=int, default=N_EPOCHS)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--merge", default=None, help="array job id whose partials to combine")
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args()

    if args.list:
        for i, (it, e) in enumerate(TASKS):
            print(f"{i:3d}  it{it}  {e.group_tag:8s} {e.sub_name}")
        print(f"n_tasks = {len(TASKS)}")
    elif args.merge is not None:
        merge(args.merge, args.allow_missing)
    else:
        idx = args.task_index if args.task_index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
        run_task(idx, n_epochs=args.n_epochs)
