"""Shared GRU per cohort with a readout per rat, tested on held-out rats and across cohorts.

One SLURM array task = (iteration, fold). A fold trains one 'SharedGRUFit2Arm' (shared
recurrent dynamics, one linear readout per training rat) on one cohort:

    held_out <rat>  trained on the rat's cohort without it; the rat is then scored with a
                    readout fit on its own data ('readout_cv': frozen GRU, readout fit on
                    half of its windows, scored on the other half, and the reverse)
    all <cohort>    trained on every rat of the cohort; every rat of the OTHER cohort is
                    scored the same way (cross_cohort), and every training rat too
                    (train_cv: dynamics trained on the rat, readout cross-validated).
                    Before training, every rat is also scored on the network at its random
                    initial weights (untrained): a readout on untrained hidden states is
                    already a regression on recent choice/reward history, so this is the
                    floor the learned dynamics have to beat.

So 'held_out' vs 'cross_cohort' compares own-cohort and other-cohort dynamics on the
same rat, neither of which saw it, with the readout fit identically in both.

The 'qlearn' tasks fit the 6-param Qlearn (QlearnStickyBeta1, as in fit_policy_wrapper)
to each rat with the same two interleaved folds of windows, so the Qlearn and RNN
numbers are scored on the same trials by models that did not see them.

'--synthetic' replaces every rat's choices by the 6-param Qlearn simulated with that
rat's fitted parameters ('fit_qlearn_sticky_b1_p8020_intact', scope 'all') on its own
task, as a recovery check: the GRU should reach the generating model's NLL.

Sessions follow 'fit_rnn_pooled.py': first 30 days dropped, blocks >= 100 trials, the
hidden state reset at each window start.

    python fit_rnn_shared.py --list
    sbatch --array=0-7 job_fit_rnn_shared.slurm --sweep         # hidden-size sweep first
    sbatch --array=0-<n-1> job_fit_rnn_shared.slurm --hidden-size <best>   # GRU folds
    sbatch --array=0-20 job_fit_rnn_shared.slurm --qlearn      # Qlearn baseline, one rat per task
    python fit_rnn_shared.py --merge <array job id> [--qlearn] [--synthetic]
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import mab_subjects
from banditpy.models import SharedGRUFit2Arm

COHORTS = {
    "unstruc": mab_subjects.unstruc.p8020_good_intact_sess,
    "struc": mab_subjects.struc.p8020_good_intact_sess,
}
RATS = [e for exps in COHORTS.values() for e in exps]
OTHER = {"unstruc": "struc", "struc": "unstruc"}
N_ITER = 3
# folds per iteration: one per held-out rat, then one 'all' fold per cohort
FOLDS = [("held_out", e.sub_name, e.group_tag) for e in RATS] + [("all", None, c) for c in COHORTS]
TASKS = [(it, f) for it in range(N_ITER) for f in FOLDS]

HIDDEN_SIZE = 48  # default; set with --hidden-size after the sweep
SWEEP_SIZES = (8, 16, 32, 48)
# hidden-size sweep: the whole-cohort fold of each cohort at each size (iteration 0 seeds)
SWEEP = [(h, c) for h in SWEEP_SIZES for c in COHORTS]
TRAIN_KW = dict(max_epochs=1000, batch_size=32, lr=1e-3, clip=1.0, patience=30, lr_patience=10)
QLEARN_FIT = "fit_qlearn_sticky_b1_p8020_intact"
QLEARN_PARAMS = ["alpha_c", "alpha_u", "bias", "alpha_h", "sticky", "beta"]

RESULTS_DIR = Path("/mnt/pve/Homes/bapun/Data/results")


def save_name(synthetic=False, qlearn=False, hidden_size=HIDDEN_SIZE, sweep=False):
    if qlearn:
        base = "fit_qlearn_cv_shared_split"
    elif sweep:
        base = "fit_rnn_shared_p8020_intact_sweep"
    else:
        base = f"fit_rnn_shared_p8020_intact_N{hidden_size}"
    return base + ("_synthetic" if synthetic else "")


def prep(exp):
    """Task as in fit_rnn_pooled.py: drop the first 30 days, blocks of >= 100 trials, window ids."""
    task = exp.b2a
    task.auto_block_window_ids()
    start, stop = task.datetime[0], task.datetime[-1]
    if pd.Timedelta(stop - start).days > 30:
        task = task.filter_by_datetime(start=start + pd.Timedelta(days=30))
    return task.filter_by_trials(min_trials=100)


def QlearnStickyBeta1():
    """As fit_policy_wrapper.QlearnStickyBeta1 (importing that module starts a fit)."""
    from banditpy.models.policy import Qlearn

    policy = Qlearn()
    policy.params.alpha_h.enable()
    policy.params.sticky.enable()
    policy.beta_schedule.set_bounds(beta=(1.0, 10.0))
    return policy


def qlearn_params():
    q = mab_subjects.GroupData().__getattr__(QLEARN_FIT).latest
    q = q[(q.fit_scope == "all") & q.param_names.isin(QLEARN_PARAMS)]
    return {n: dict(zip(g.param_names, g.param_values.astype(float))) for n, g in q.groupby("name")}


def get_task(exp, synthetic, params=None):
    """The rat's task, or for '--synthetic' the same task with Qlearn-simulated choices."""
    from banditpy.models import DecisionModel

    task = prep(exp)
    if not synthetic:
        return task
    model = DecisionModel(task, policy=QlearnStickyBeta1(), reset_mode=task.is_window_start)
    model.params = params[exp.sub_name]
    return model.simulate_posterior_predictive(seed=RATS.index(exp))


def window_folds(task, n_folds=2):
    """Fold of every trial: windows interleaved 0, 1, 0, 1, ... (as 'readout_cv')."""
    from banditpy.models.rnn.pooled_fit import segment_mask

    win = np.cumsum(segment_mask(task, "window")) - 1
    return win % n_folds


def run_task(task_index, synthetic=False, hidden_size=HIDDEN_SIZE, sweep=False):
    if sweep:
        hidden_size, cohort = SWEEP[task_index]
        iteration, kind, held = 0, "all", None
    else:
        iteration, (kind, held, cohort) = TASKS[task_index]
    params = qlearn_params() if synthetic else None
    train_exps = [e for e in COHORTS[cohort] if e.sub_name != held]
    print(f"Task {task_index}: iteration {iteration}, {kind} {held or cohort}; "
          f"training on {len(train_exps)} {cohort} rats" + (" (synthetic)" if synthetic else ""), flush=True)
    tasks = {e.sub_name: get_task(e, synthetic, params) for e in RATS}

    t0 = time.time()
    fit = SharedGRUFit2Arm([tasks[e.sub_name] for e in train_exps], hidden_size=hidden_size,
                           seed=1000 * iteration + task_index)
    # floor: the same network at its random initial weights, every rat scored with its own readout
    untrained = []
    if kind == "all":
        untrained = [dict(eval_rat=e.sub_name, eval_cohort=e.group_tag, split="untrained", **fit.readout_cv(tasks[e.sub_name]))
                     for e in RATS]
    fit.fit(**TRAIN_KW, progress_bar=True)
    print(f"Trained in {(time.time() - t0) / 60:.1f} min, best epoch {fit.best_epoch}, "
          f"val {min(fit.history['val']):.4f}", flush=True)

    base = dict(task_index=task_index, iteration=iteration, fold=kind, held_out=held, train_cohort=cohort,
                hidden_size=hidden_size, synthetic=synthetic, best_epoch=fit.best_epoch,
                n_epochs=len(fit.history["val"]), best_val=min(fit.history["val"]))
    if kind == "held_out":
        evals = [(held, cohort, "held_out")]
    else:
        evals = [(e.sub_name, OTHER[cohort], "cross_cohort") for e in COHORTS[OTHER[cohort]]]
        evals += [(e.sub_name, cohort, "train_cv") for e in train_exps]
    rows = [dict(base, eval_rat=r, eval_cohort=c, split=s, **fit.readout_cv(tasks[r])) for r, c, s in evals]
    rows += [dict(base, **u) for u in untrained]
    df = pd.DataFrame(rows)
    print(df[["eval_rat", "split", "nll_per_trial", "accuracy"]].round(4).to_string(), flush=True)

    run_dir = (RESULTS_DIR / "partials" / save_name(synthetic, hidden_size=hidden_size, sweep=sweep)
               / os.environ.get("SLURM_ARRAY_JOB_ID", "local"))
    run_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{task_index:03d}_it{iteration}_{held or 'all_' + cohort}" + (f"_N{hidden_size}" if sweep else "")
    df.to_pickle(run_dir / f"{stem}.pkl")
    fit.save(run_dir / f"{stem}.pt", extra=dict(base, train_rats=[e.sub_name for e in train_exps]))
    print(f"Wrote {run_dir / stem}.pkl/.pt", flush=True)


def run_qlearn(rat_index, synthetic=False, n_starts=24, n_jobs=6):
    """6-param Qlearn fit on each fold of windows, scored on the other fold (L-BFGS-B,
    24 starts, as the 'sticky_b1_p8020_intact' preset)."""
    from banditpy.models import DecisionModel
    from banditpy.models.optim import LBFGSOptimizer

    exp = RATS[rat_index]
    params = qlearn_params()
    task = get_task(exp, synthetic, params)
    fold = window_folds(task)
    rows = []
    nll_sum, n_correct, n = 0.0, 0, 0
    for f in (0, 1):
        tr, te = task._filtered(fold != f), task._filtered(fold == f)
        m = DecisionModel(tr, policy=QlearnStickyBeta1(), reset_mode=tr.is_window_start)
        m.fit(optimizer=LBFGSOptimizer(), n_starts=n_starts, n_jobs=n_jobs, early_stop=False, progress=False)
        mt = DecisionModel(te, policy=QlearnStickyBeta1(), reset_mode=te.is_window_start)
        mt.params = dict(m.params)
        tn = mt.get_trial_nll()
        p = mt.predict_proba()
        nll_sum += tn.sum()
        n_correct += int(np.sum(p.argmax(1) == mt.choices))
        n += len(tn)
        rows.append(dict(rat=exp.sub_name, cohort=exp.group_tag, fold=f, n_test=len(tn),
                         nll_test=tn.mean(), **{k: m.params[k] for k in QLEARN_PARAMS}))
        print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out["nll_per_trial"], out["accuracy"], out["n_trials"] = nll_sum / n, n_correct / n, n
    if synthetic:  # the generating model's NLL on the same trials, for reference
        m = DecisionModel(task, policy=QlearnStickyBeta1(), reset_mode=task.is_window_start)
        m.params = params[exp.sub_name]
        out["nll_generating"] = m.get_trial_nll().mean()
    run_dir = RESULTS_DIR / "partials" / save_name(synthetic, qlearn=True) / os.environ.get("SLURM_ARRAY_JOB_ID", "local")
    run_dir.mkdir(parents=True, exist_ok=True)
    out.to_pickle(run_dir / f"{rat_index:03d}_{exp.sub_name}.pkl")
    print(f"Wrote {run_dir}", flush=True)


def merge(job_id, synthetic=False, qlearn=False, hidden_size=HIDDEN_SIZE, sweep=False, allow_missing=False):
    name = save_name(synthetic, qlearn, hidden_size, sweep)
    run_dir = RESULTS_DIR / "partials" / name / job_id
    files = sorted(run_dir.glob("*.pkl"))
    n_expected = len(RATS) if qlearn else len(SWEEP) if sweep else len(TASKS)
    missing = sorted(set(range(n_expected)) - {int(f.name.split("_", 1)[0]) for f in files})
    if missing and not allow_missing:
        sys.exit(f"Not merging {run_dir}: missing tasks {missing}")
    df = pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)
    try:
        mab_subjects.GroupData().save(df, name, write_stub=False)
    except Exception:
        df.to_csv(RESULTS_DIR / f"{name}.csv", index=False)
    print(f"Merged {len(files)} tasks from {run_dir} -> {name}" + (f" (missing {missing})" if missing else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-index", type=int, default=None, help="defaults to SLURM_ARRAY_TASK_ID")
    ap.add_argument("--synthetic", action="store_true", help="Qlearn-simulated choices (recovery check)")
    ap.add_argument("--qlearn", action="store_true", help="Qlearn baseline on the same folds (index = rat)")
    ap.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE)
    ap.add_argument("--sweep", action="store_true", help="hidden-size sweep (index into SWEEP)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--merge", default=None, help="array job id whose partials to combine")
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args()

    if args.list:
        for i, (it, (kind, held, cohort)) in enumerate(TASKS):
            print(f"{i:3d}  it{it}  {kind:8s} {held or cohort}")
        print(f"n_tasks = {len(TASKS)};  qlearn tasks: {len(RATS)}")
        for i, (h, c) in enumerate(SWEEP):
            print(f"sweep {i:2d}  N{h:<3d} all {c}")
        print(f"sweep tasks: {len(SWEEP)}")
    elif args.merge is not None:
        merge(args.merge, args.synthetic, args.qlearn, args.hidden_size, args.sweep, args.allow_missing)
    else:
        idx = args.task_index if args.task_index is not None else int(os.environ["SLURM_ARRAY_TASK_ID"])
        if args.qlearn:
            run_qlearn(idx, args.synthetic)
        else:
            run_task(idx, args.synthetic, args.hidden_size, args.sweep)
