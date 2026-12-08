"""Phys10 MMD–PLS adaptation with fold-local preprocessing and grouped CV."""
import os
from pathlib import Path
import time
import warnings

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold, KFold

from _audit._round3_unseen_loaders import load_round3_unseen_tasks
from _audit.wf20261201_03_risk_ablation_full import publish, SOURCE_GROUPS
from _audit.wf20261202_08_backfill_folds import fingerprint, load_tasks, read_accepted, T3, FROZEN
from _audit.wf20261202_08_mmd_matchedridge import rbf_mmd2, SUBSAMPLE_CAP
from chemdl.unified_pipeline import _build_phys10_ops

RPDS = (3.1, 5.0, 6.5, 8.1)
OUT = Path("reports/workflow/codex/outbox/WF-20261203-08-mmd-pls.json")


def get_groups(plans):
    groups = {}
    for task in load_round3_unseen_tasks():
        if task["task_id"].startswith("R3_PeaForage_"):
            name = "PeaForage_" + task["task_id"].split("__")[-1]
            np.testing.assert_array_equal(task["X_cal"], plans[name][1])
            groups[name] = task["groups_cal"]
    df = pd.read_csv("data_ext/industrial/milk_transmittance_zenodo8263430.csv")
    x = -np.log10(np.clip(df[[f"Trans_Tot_{i}" for i in range(1,257)]].to_numpy(float),1e-5,None))
    for name, col in (("M4_Milk_Fat_CrossCow","Fat"),("M5_Milk_Prot_CrossCow","Prot")):
        ok = np.isfinite(x).all(1) & np.isfinite(pd.to_numeric(df[col], errors="coerce"))
        if df.loc[ok, "Cow_ID"].isna().any():
            raise ValueError(f"{name}: missing cow identifier")
        cows = df.loc[ok,"Cow_ID"].astype(str).to_numpy()
        unique = np.unique(cows)
        source = np.random.default_rng(20261124).permutation(unique)[:int(0.7*len(unique))]
        cal = np.isin(cows,source)
        np.testing.assert_array_equal(x[ok][cal], plans[name][1])
        groups[name] = cows[cal]
    return groups


def source_candidates(x, y, groups):
    split = list(KFold(4,shuffle=True,random_state=42).split(x) if groups is None
                 else GroupKFold(4).split(x,groups=groups))
    width = min(10, x.shape[1], *(len(tr)-1 for tr,_ in split))
    fitted = [(_build_phys10_ops(x[tr]), tr, val) for tr,val in split]
    scores = []
    for name, op in _build_phys10_ops(x).items():
        cv = [(inner[name](x[tr]), inner[name](x[val]), tr, val) for inner,tr,val in fitted]

        def losses(lv):
            residual = np.empty_like(y)
            for a,b,tr,val in cv:
                model = PLSRegression(n_components=lv).fit(a,y[tr])
                residual[val] = y[val]-model.predict(b).reshape(y[val].shape)
            return np.square(residual).mean(axis=1)

        lv, current = 1, losses(1)
        while lv < width:
            nxt = losses(lv+1)
            delta = current-nxt
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                p = ttest_1samp(delta, 0., alternative="greater").pvalue
            if not np.isfinite(p) or p >= .05:
                break
            lv, current = lv+1, nxt
        z = op(x)
        model = PLSRegression(n_components=lv).fit(z,y)
        scores.append((name, lv, float(np.sqrt(current.mean())), op, model, model.predict(z).reshape(y.shape)))
    return scores


def run_task(task, groups):
    _, xc,yc,xt,yt,splits = task
    results = []
    cached = None
    for fold,(cal,pool,ev,_) in enumerate(splits):
        start = time.perf_counter()
        y = yc[cal]
        mu,sd = y.mean(0), np.maximum(y.std(0),1e-9)
        yn = (y-mu)/sd
        if cached is None or not np.array_equal(cal,cached[0]):
            cached = cal, source_candidates(xc[cal],yn,None if groups is None else groups[cal])
        keep = np.arange(len(cal)) if len(cal)<=SUBSAMPLE_CAP else np.sort(
            np.random.default_rng(20261202+fold).choice(len(cal),SUBSAMPLE_CAP,replace=False))
        candidates = []
        for op,lv,rmsecv,transform,model,source in cached[1]:
            target = model.predict(transform(xt[pool])).reshape(len(pool),yn.shape[1])
            score = float(np.mean([rbf_mmd2(source[keep,j],target[:,j]) for j in range(yn.shape[1])]))
            candidates.append((op,lv,rmsecv,score,transform,model))
        fold_result = dict(fold=fold, split=fingerprint([cal,pool,ev]), grouped=groups is not None,
                           n_candidates=len(candidates), subsampled=len(keep)<len(cal), rpd={})
        for rpd in RPDS:
            tau = ((float(yn[:,0].std(ddof=1)) if yn.shape[1]==1 else 1.0)/rpd)
            qualified = [c for c in candidates if c[2]<tau and np.isfinite(c[3])]
            a,b,c,d,op,model = min(qualified,key=lambda r:(r[3],r[2],r[0],r[1])) if qualified else min(
                candidates,key=lambda r:(r[2],r[0],r[1]))
            pred = model.predict(op(xt[ev])).reshape(len(ev),yn.shape[1])
            fold_result["rpd"][rpd] = dict(op=a,lv=b,rmsecv=c,mmd2=d if np.isfinite(d) else None,
                                           n_qualified=len(qualified),fallback=not qualified,
                                           rmsep=float(np.sqrt(np.mean((pred-(yt[ev]-mu)/sd)**2))))
        fold_result["elapsed_s"] = time.perf_counter()-start
        results.append(fold_result)
    return results


def summary(folds,rpd):
    rows = [r["rpd"][rpd] for r in folds]
    good = [r["rmsep"] for r in rows if not r["fallback"]]
    return dict(coverage=len(good)/len(rows), n_qualified_folds=len(good),
                conditional_rmsep=float(np.mean(good)) if good else None,
                all_rmsep=float(np.mean([r["rmsep"] for r in rows])))


if __name__ == "__main__":
    if OUT.exists():
        raise SystemExit(f"Output exists: {OUT}")
    plans = load_tasks(read_accepted(T3), read_accepted(FROZEN), False)
    groups = get_groups(plans)
    tasks = {}
    for name, task in plans.items():
        folds = run_task(task,groups.get(name))
        tasks[name] = dict(source=SOURCE_GROUPS.get(name), kind=task[0]["kind"],folds=folds,
                           summary={r:summary(folds,r) for r in RPDS})
        print(name, tasks[name]["summary"][3.1], flush=True)
    publish(OUT, dict(protocol="Phys10/PLS, 4-fold KFold or grouped Cow_ID/plot, LV 1..10; MMD source cap 1000",
                      tasks=tasks, summary={r:summary([f for t in tasks.values() for f in t["folds"]],r) for r in RPDS}))
