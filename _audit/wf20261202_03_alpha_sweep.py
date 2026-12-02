"""WF-20261202-03 item 3: alpha sensitivity for criterion C (PRESS + lambda*W1).

The saved four-arm file stores every candidate's mse_loo / w1 / op / lg, but NOT
its RMSEP. So "reselect without retraining" cannot be done purely from the archive:
the winner's prediction still has to be formed.

This script takes the cheapest correct route: for each fold it finds the set of
winners across all alphas (at most one per alpha), then fits a ridge model only for
those few (op, lg) pairs and reports their RMSEP. That is ~60x less work than
re-scoring all 300 candidates.

Lam is renormalized per fold exactly as in the saved run:
    lam(alpha) = alpha * median(mse_loo over pool) / median(w1 over pool)

Output: _audit/res_wf20261202_03_alpha_sweep.json
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chemdl.diffprep_phys import DEFAULT_LG_GRID          # noqa: E402
from chemdl.unified_pipeline import _build_phys10_ops, _fit_isotropic_calibration  # noqa: E402
from _audit.wf20261201_03_risk_ablation_full import (     # noqa: E402
    ARMS, SOURCE_GROUPS, IID_KINDS, load_tasks, read_accepted, ratio_stats, positive_mean,
)

SRC = ROOT / "_audit" / "res_wf20261202_02_four_arm.json"
T3 = ROOT / "_audit" / "res_t3_unified_31tasks_2026_12_01.json"
FROZEN = ROOT / "_audit" / "corn_physical_split_2026_11_30.json"
ALPHAS = (0.02, 0.05, 0.1, 0.2, 0.5)


def pick_winner(cands, score_key):
    return min(cands, key=lambda c: (c[score_key], c["mse_loo"], c["op"], c["lg"]))


def predict_for(Xcal, Ycal, Xeval, op_name, lg):
    """Refit one (operator, gamma) on the calibration fold and predict the eval block."""
    ymu = Ycal.mean(axis=0, keepdims=True)
    ysd = np.clip(Ycal.std(axis=0, keepdims=True), 1e-9, None)
    Yn = (Ycal - ymu) / ysd
    Zc = _build_phys10_ops(Xcal)[op_name](Xcal)
    cal = _fit_isotropic_calibration(Zc, Yn)
    coef = 1.0 / (cal["S2"] + math.exp(lg))
    W = cal["Vh"].T @ ((cal["S"] * coef)[:, None] * cal["UtY"])
    Ze = _build_phys10_ops(Xcal)[op_name](Xeval)
    pred = ((Ze - cal["zm"]) / cal["zs"]) @ W
    return pred, ymu, ysd


def main():
    saved = json.loads(SRC.read_text(encoding="utf-8"))
    archive = read_accepted(T3)
    frozen = read_accepted(FROZEN)
    plans = load_tasks(archive, frozen, False)

    out = {"protocol": "same frozen splits/pool/grid as res_wf20261202_02_four_arm.json",
           "note": "only the alphas' winning (op,lg) pairs are refit; scores come from the archive",
           "alphas": list(ALPHAS), "tasks": {}, "errors": {}}

    for name, task in plans.items():
        try:
            archived, Xc, Yc, Xt, Yt, splits = task
            rec = saved["tasks"].get(name)
            if rec is None:
                out["errors"][name] = "missing in archive"
                continue
            kind = archived["kind"]
            per_alpha = {a: [] for a in ALPHAS}
            b_series, a_series = [], []
            for fold, (cal, pool, ev, _prov) in enumerate(splits):
                f_rec = rec["folds"][fold]
                cands = f_rec["candidates"]
                norm = f_rec["normalization"]
                med_mse, med_w1 = norm["median_mse_loo"], norm["median_w1"]

                # candidate scores under each alpha (pure arithmetic, no refit)
                for c in cands:
                    c["_C"] = c["mse_loo"] + (a_lam := 0)  # placeholder, replaced below
                winners = {}
                for alpha in ALPHAS:
                    lam = alpha * med_mse / max(med_w1, 1e-12)
                    best = min(cands, key=lambda c: (c["mse_loo"] + lam * c["w1"],
                                                     c["mse_loo"], c["op"], c["lg"]))
                    winners[alpha] = (best["op"], best["lg"])

                cache = {}
                for alpha, key in winners.items():
                    if key not in cache:
                        Xcal, Ycal = Xc[cal], Yc[cal]
                        pred, ymu, ysd = predict_for(Xcal, Ycal, Xt[ev], key[0], key[1])
                        Yen = (Yt[ev] - ymu) / ysd
                        cache[key] = float(np.sqrt(np.mean((pred - Yen) ** 2)))
                    per_alpha[alpha].append(cache[key])

                a_series.append(f_rec["pick"]["A"]["rmsep"])
                b_series.append(f_rec["pick"]["B"]["rmsep"])

            means = {a: positive_mean(per_alpha[a]) for a in ALPHAS}
            base = positive_mean(a_series)
            out["tasks"][name] = {
                "kind": kind,
                "source": SOURCE_GROUPS.get(name) if kind not in IID_KINDS else None,
                "rmsep_A": round(base, 6),
                "rmsep_B": round(positive_mean(b_series), 6),
                "rmsep_by_alpha": {str(a): round(means[a], 6) for a in ALPHAS},
                "vs_A_pct_by_alpha": {str(a): round((means[a] / base - 1) * 100, 3) for a in ALPHAS},
            }
            print(f"{name}: A={base:.4f} B={out['tasks'][name]['rmsep_B']:.4f} "
                  + " ".join(f"a{a}:{out['tasks'][name]['vs_A_pct_by_alpha'][str(a)]:+.1f}%"
                             for a in ALPHAS), flush=True)
        except Exception as e:
            out["errors"][name] = f"{type(e).__name__}: {e}"[:200]
            print(f"{name}: ERROR {out['errors'][name]}", flush=True)

    # ---- aggregate ----
    drift = [n for n, v in out["tasks"].items() if v["kind"] not in IID_KINDS]
    iid = [n for n, v in out["tasks"].items() if v["kind"] in IID_KINDS]

    def agg(names, key):
        base = np.array([out["tasks"][n]["rmsep_A"] for n in names])
        if key == "B":
            cand = np.array([out["tasks"][n]["rmsep_B"] for n in names])
        else:
            cand = np.array([out["tasks"][n]["rmsep_by_alpha"][str(key)] for n in names])
        r = cand / np.clip(base, 1e-12, None)
        return {"n": len(names),
                "geom_ratio": float(np.exp(np.mean(np.log(np.clip(r, 1e-12, None))))),
                "median_pct": float((np.median(r) - 1) * 100),
                "wins": int(np.sum(r < 0.995)), "ties": int(np.sum(np.abs(r - 1) <= 0.005)),
                "losses": int(np.sum(r > 1.005))}

    def src_agg(key):
        groups = {}
        for n in drift:
            g = out["tasks"][n]["source"]
            if g:
                groups.setdefault(g, []).append(n)
        lr = []
        for g, names in groups.items():
            if key == "B":
                vals = [np.log(out["tasks"][n]["rmsep_B"] / out["tasks"][n]["rmsep_A"]) for n in names]
            else:
                vals = [np.log(out["tasks"][n]["rmsep_by_alpha"][str(key)] /
                               out["tasks"][n]["rmsep_A"]) for n in names]
            lr.append(float(np.mean(vals)))
        lr = np.asarray(lr)
        return {"n_groups": len(lr), "geom_ratio": float(np.exp(lr.mean())),
                "median_pct": float((np.exp(np.median(lr)) - 1) * 100),
                "wins": int(np.sum(lr < np.log(0.995))),
                "ties": int(np.sum(np.abs(lr) <= abs(np.log(1.005)))),
                "losses": int(np.sum(lr > np.log(1.005)))}

    curve = {"B": {"drift": agg(drift, "B"), "source": src_agg("B"), "iid": agg(iid, "B")}}
    for a in ALPHAS:
        curve[str(a)] = {"drift": agg(drift, a), "source": src_agg(a), "iid": agg(iid, a)}
    out["summary"] = curve
    out["n_drift"], out["n_iid"] = len(drift), len(iid)

    print("\n=== alpha curve ===")
    print(f"{'arm':>6} {'drift geom':>11} {'W/T/L':>10} {'source geom':>12} {'iid geom':>10}")
    for k, v in curve.items():
        d_, s_, i_ = v["drift"], v["source"], v["iid"]
        print(f"{k:>6} {d_['geom_ratio']:>11.4f} {d_['wins']:>3}/{d_['ties']}/{d_['losses']:<3} "
              f"{s_['geom_ratio']:>12.4f} {i_['geom_ratio']:>10.4f}")

    p = ROOT / "_audit" / "res_wf20261202_03_alpha_sweep.json"
    if p.exists():
        p = ROOT / "_audit" / "res_wf20261202_03_alpha_sweep_v2.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {p}  (errors: {len(out['errors'])})")


if __name__ == "__main__":
    main()
