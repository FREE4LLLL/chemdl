"""Repeat frozen v2 with independent target splits or, for Corn, pool draws."""
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from _audit.wf20261201_03_risk_ablation_full import publish, load_tasks, read_accepted, target_split
from _audit.wf20261202_08_stability import T3, FROZEN, TASKS, POOLS
from _audit.wf20261202_08_backfill_folds import fingerprint, standardize_targets
from chemdl.unified_pipeline import fit_di_vopt_ridge

SEEDS = (20261203, 20261213, 20261223)


def run_task(name, task):
    _, xc, yc, xt, yt, frozen = task
    corn = name.startswith("Corn_phys_")
    original = name == "Tablets_X1_to_X2"
    records = {p: [] for p in POOLS}
    cache = {}
    for seed in SEEDS:
        values = {p: [] for p in POOLS}
        for i in range(len(frozen)):
            if corn:
                cal, archived_pool, ev, _ = frozen[i]
                pool = np.random.default_rng(seed+i).permutation(cal)[:len(archived_pool)]
            else:
                cal = np.arange(len(xc))
                pool, ev, _ = target_split(len(xt), seed+i, original)
            if not len(ev) or not len(pool) or np.intersect1d(pool, ev).size:
                raise ValueError(f"Invalid partition for {name} seed={seed} fold={i}")
            yn, yen = standardize_targets(yc[cal], yt[ev])
            evaluated = {}
            for size in POOLS:
                used = pool[:size]
                if len(used) not in evaluated:
                    pred, info = fit_di_vopt_ridge(xc[cal], yn, xt[used], ops_bank="phys18",
                                                 allow_target_center=True, _cal_cache=cache,
                                                 return_artifacts=False)
                    evaluated[len(used)] = dict(rmsep=float(np.sqrt(np.mean((pred(xt[ev])-yen)**2))),
                                                tc=info["target_centered"], eta=info["eta"],
                                                effective_pool=len(used), n_eval=len(ev),
                                                split=fingerprint([cal, used, ev]))
                values[size].append(evaluated[len(used)])
        for size in POOLS:
            rows = values[size]
            records[size].append(dict(seed=seed, folds=rows, rmsep=float(np.mean([r["rmsep"] for r in rows]))))
    summary = {}
    for size, rows in records.items():
        means = [row["rmsep"] for row in rows]
        avg, sd = float(np.mean(means)), float(np.std(means, ddof=1))
        summary[size] = dict(rmsep=avg, seed_sd=sd, sensitive=sd > 0.05*avg, seeds=rows)
    return summary


if __name__ == "__main__":
    out = Path("reports/workflow/codex/outbox/WF-20261203-08-multiseed.json")
    if out.exists():
        raise SystemExit(f"Output already exists: {out}")
    plans = load_tasks(read_accepted(T3), read_accepted(FROZEN), False)
    results = {}
    for name in TASKS:
        results[name] = run_task(name, plans[name])
        print(name, [(p, d["seed_sd"], d["sensitive"]) for p,d in results[name].items()], flush=True)
    publish(out, dict(tasks=results, seeds=SEEDS,
                      protocol="Corn fixed physical cal/eval, redraw pool; Tablets original=True; S1/L4 original=False"))
