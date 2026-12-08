"""WF-20261202-08 item 4c: SIC-PCA-MatchedRidge (adapted) on the 155 frozen folds.

Protocol (method-protocol.md §1.2):
  SIC(theta) = (1/(n_p m)) ||A_p (W_theta - W_u)||_F^2
             - (s2/n_p) tr(A_p (M_t^-1 - M_u^-1) A_s^T A_s (M_t^-1 - M_u^-1) A_p^T)
             + (s2/n_p) tr(A_p M_t^-1 A_s^T A_s M_t^-1 A_p^T)

  adapted form:
    * per operator, truncate the source SVD to the smallest r holding 99% variance,
      capped at min(floor(0.5 n_s), r99) and at least 1
    * unpenalized anchor W_u uses gamma_u = 1e-8 (numerical anchor, not a tuned knob)
    * noise  s2 = ||Y - A_s,r W_u||_F^2 / [(n_s - r - 1) m]   (per response, then averaged)
    * theta = (operator, log gamma) on the same Phys10 x 30 grid as every other arm
    * all operators share the source row-RMS scaling and standardized responses

The two trace terms are evaluated in eigen-coordinates to avoid r x r inversions:
with A_s,r = U S V^T,
    M_t^-1 A_s,r^T A_s,r M_t^-1 = V diag(s^2/(s^2+g)^2) V^T
    A_p M_t^-1 A_s,r^T A_s,r M_t^-1 A_p^T  is formed directly from  A_p V.

Output: _audit/res_wf20261202_08_sic_adapted.json
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chemdl.diffprep_phys import DEFAULT_LG_GRID                      # noqa: E402
from chemdl.unified_pipeline import _build_phys10_ops                  # noqa: E402
from _audit.wf20261201_03_risk_ablation_full import (                 # noqa: E402
    IID_KINDS, SOURCE_GROUPS, load_tasks, read_accepted,
)

T3 = ROOT / "_audit" / "res_t3_unified_31tasks_2026_12_01.json"
FROZEN = ROOT / "_audit" / "corn_physical_split_2026_11_30.json"
OUT = ROOT / "_audit" / "res_wf20261202_08_sic_adapted.json"
OUT_SUBSET = ROOT / "_audit" / "res_wf20261202_08_sic_adapted_subset.json"
GAMMA_U = 1e-8
VAR_KEEP = 0.99
DF_MIN = 5


def standardize_op(Xc, Xp):
    zm = Xc.mean(0, keepdims=True)
    Zcc = Xc - zm
    zs = float(np.sqrt((Zcc * Zcc).sum(1).mean() + 1e-12))
    return (Xc - zm) / zs, (Xp - zm) / zs


def sic_for_operator(Ac, Ap, Yn):
    """Enumerate (r, gamma); return the SIC-optimal candidate for this operator."""
    n_s, L = Ac.shape
    m = Yn.shape[1]
    U, S, Vh = np.linalg.svd(Ac, full_matrices=False)
    s2_all = S ** 2
    cum = np.cumsum(s2_all) / max(float(s2_all.sum()), 1e-12)
    r99 = int(np.searchsorted(cum, VAR_KEEP) + 1)
    r = int(max(1, min(int(0.5 * n_s), r99)))
    if n_s - r - 1 < DF_MIN:
        r = max(1, n_s - DF_MIN - 1)
    Ur, Sr, Vr = U[:, :r], S[:r], Vh[:r, :]
    Ar = Ur * Sr                                   # A_s,r in the r-dim basis
    UtY = Ur.T @ Yn                                # (r, m)
    # unpenalized anchor
    Mu = Ar.T @ Ar + GAMMA_U * np.eye(r)
    Wu = np.linalg.solve(Mu, Ar.T @ Yn)
    resid = Yn - Ar @ Wu
    df = max(n_s - r - 1, 1)
    sigma2 = float((resid ** 2).sum()) / (df * m)
    ApV = Ap @ Vr.T                                # (n_p, r)
    best = None
    for lg in DEFAULT_LG_GRID:
        g = math.exp(float(lg))
        f = Sr ** 2 / (Sr ** 2 + g)                # shrinkage factors
        coef_t = Sr / (Sr ** 2 + g)                # W_theta coefficients
        coef_u = Sr / (Sr ** 2 + GAMMA_U)          # W_u coefficients
        Wt = Vr.T @ (coef_t[:, None] * UtY)
        Wu_v = Vr.T @ (coef_u[:, None] * UtY)
        # term 1: squared prediction difference on the pooled target spectra
        dW = Wt - Wu_v
        t1 = float(((Ap @ dW) ** 2).sum()) / (len(Ap) * m)
        # terms 2 and 3: exact traces in eigen coordinates
        #   tr(A_p M_t^-1 A_s^T A_s M_t^-1 A_p^T) = sum_j (A_p V)_ij^2 * s_j^2 / (s_j^2+g)^2
        AP2 = ApV ** 2                             # (n_p, r)
        a_t = (Sr ** 2) / (Sr ** 2 + g) ** 2
        a_u = (Sr ** 2) / (Sr ** 2 + GAMMA_U) ** 2
        tr_t = float((AP2 @ a_t).sum())
        tr_u = float((AP2 @ a_u).sum())
        # cross term uses 2 * coef_t * coef_u * s^2
        a_x = 2.0 * (Sr ** 2) / ((Sr ** 2 + g) * (Sr ** 2 + GAMMA_U))
        tr_x = float((AP2 @ a_x).sum())
        tr_diff = tr_t + tr_u - tr_x
        t2 = -(sigma2 / len(Ap)) * tr_diff
        t3 = (sigma2 / len(Ap)) * tr_t
        sic = t1 + t2 + t3
        rec = {"lg": float(lg), "sic": float(sic), "r": int(r), "sigma2": sigma2}
        if best is None or rec["sic"] < best["sic"]:
            best = rec
    return best, r, sigma2


def main():
    only = sys.argv[sys.argv.index("--tasks") + 1].split(",") if "--tasks" in sys.argv else None
    # a subset run must never overwrite the full archive
    suffix = "_subset" if only else ""
    archive = read_accepted(T3)
    frozen = read_accepted(FROZEN)
    plans = load_tasks(archive, frozen, False)

    out = {"protocol": "SIC-PCA-MatchedRidge (adapted), r = min(floor(n_s/2), r99), gamma_u=1e-8",
           "var_keep": VAR_KEEP, "gamma_u": GAMMA_U,
           "tasks": {}, "errors": {}}
    t0 = time.perf_counter()

    for name, task in plans.items():
        if only and name not in only:
            continue
        try:
            archived, Xc, Yc, Xt, Yt, splits = task
            folds = []
            for fold, (cal_i, pool_i, ev, _p) in enumerate(splits):
                Xcal, Ycal = Xc[cal_i], Yc[cal_i]
                Xp, Xe = Xt[pool_i], Xt[ev]
                ymu, ysd = Ycal.mean(0, keepdims=True), np.clip(Ycal.std(0, keepdims=True), 1e-9, None)
                Yn = (Ycal - ymu) / ysd
                Yen = (Yt[ev] - ymu) / ysd
                best = None
                for op_name, op_fn in _build_phys10_ops(Xcal).items():
                    Ac, Ap = standardize_op(op_fn(Xcal), op_fn(Xp))
                    rec, r, s2 = sic_for_operator(Ac, Ap, Yn)
                    rec.update({"op": op_name, "n_ops_feasible": 1})
                    if best is None or rec["sic"] < best["sic"]:
                        best = rec
                # score the winner
                op_fn = _build_phys10_ops(Xcal)[best["op"]]
                Ac, Ap = standardize_op(op_fn(Xcal), op_fn(Xp))
                U, S, Vh = np.linalg.svd(Ac, full_matrices=False)
                r = best["r"]
                Ur, Sr, Vr = U[:, :r], S[:r], Vh[:r, :]
                UtY = Ur.T @ Yn
                g = math.exp(best["lg"])
                f = Sr ** 2 / (Sr ** 2 + g)
                W = Vr.T @ ((f / Sr)[:, None] * UtY)
                _, Ae = standardize_op(op_fn(Xcal), op_fn(Xe))
                pred = Ae @ W
                folds.append({"fold": fold, "n_cal": int(len(cal_i)), "n_pool": int(len(pool_i)),
                              "n_eval": int(len(ev)), "op": best["op"], "lg": best["lg"],
                              "r": int(r), "sic": best["sic"],
                              "rmsep": float(np.sqrt(np.mean((pred - Yen) ** 2)))})
            out["tasks"][name] = {
                "kind": archived["kind"],
                "source": SOURCE_GROUPS.get(name) if archived["kind"] not in IID_KINDS else None,
                "rmsep": float(np.mean([f["rmsep"] for f in folds])),
                "r_mean": float(np.mean([f["r"] for f in folds])),
                "folds": folds,
            }
            print(f"{name:30s} rmsep={out['tasks'][name]['rmsep']:.4f} "
                  f"r_mean={out['tasks'][name]['r_mean']:.0f}", flush=True)
            (OUT_SUBSET if only else OUT).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            out["errors"][name] = f"{type(e).__name__}: {e}"[:300]
            print(f"{name}: ERROR {out['errors'][name]}", flush=True)
            if "--verbose" in sys.argv:
                import traceback
                print(traceback.format_exc()[-1200:], flush=True)

    out["summary"] = {"n_tasks": len(out["tasks"]),
                      "elapsed_s": round(time.perf_counter() - t0, 1)}
    (OUT_SUBSET if only else OUT).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {(OUT_SUBSET if only else OUT)}  ({out['summary']['elapsed_s']}s, errors: {len(out['errors'])})")


if __name__ == "__main__":
    main()
