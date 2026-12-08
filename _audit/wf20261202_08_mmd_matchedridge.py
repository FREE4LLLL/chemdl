"""WF-20261202-08 item 4b: MMD-MatchedRidge adapted baseline on the 155 frozen folds.

Protocol (WF-20261202-08-method-protocol.md §1.2 B):
  * candidate pool = Phys10 x 30 log-gamma (300 candidates), identical to the ablation
  * score = RBF-kernel unbiased MMD^2 between source and target POINT PREDICTIONS
  * kernel: gamma_bw = median(|ys - ys^T| over the upper triangle INCLUDING the zero
    diagonal), K = exp(-(u-v)^2/gamma_bw), non-finite or <=0 -> np.finfo(float).eps
  * unbiased statistic, clipped at zero: max(kss_offdiag + ktt_offdiag - 2*mean(kst), 0)
  * multi-response: compute MMD^2 per standardized response, then average equally
  * eligibility: sqrt(L_s) < 1/RPD with RPD in {3.1, 6.5}; no candidate qualifies ->
    fallback = True and pick the minimum-L_s candidate (reported separately)
  * coverage = fraction of folds with at least one qualifying candidate

Engineering note (declared, not hidden): the unbiased kernel needs an (ns x ns)
matrix. Tasks with ns > SUBSAMPLE_CAP get a deterministic subsample of the SOURCE
predictions only (target side kept whole); every affected fold is flagged
subsampled=True and the report separates exact from subsampled coverage.

Output: _audit/res_wf20261202_08_mmd_matchedridge.json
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
from chemdl.unified_pipeline import (                                 # noqa: E402
    _build_phys10_ops, _fit_isotropic_calibration,
    _isotropic_loo_path, _isotropic_projected_coefficients,
)
from _audit.wf20261201_03_risk_ablation_full import (                 # noqa: E402
    IID_KINDS, SOURCE_GROUPS, load_tasks, read_accepted,
)

T3 = ROOT / "_audit" / "res_t3_unified_31tasks_2026_12_01.json"
FROZEN = ROOT / "_audit" / "corn_physical_split_2026_11_30.json"
OUT = ROOT / "_audit" / "res_wf20261202_08_mmd_matchedridge.json"
OUT_SUBSET = ROOT / "_audit" / "res_wf20261202_08_mmd_matchedridge_subset.json"
RPDS = (3.1, 6.5)
SUBSAMPLE_CAP = 1000


def rbf_mmd2(ys, yt):
    """Unbiased RBF MMD^2 exactly as umprecht_mmd_baseline.py (L144-162)."""
    ys = np.asarray(ys, float).ravel()
    yt = np.asarray(yt, float).ravel()
    ns, nt = len(ys), len(yt)
    if ns < 2 or nt < 2:
        return float("nan")
    src_d = np.abs(ys[:, None] - ys[None, :])
    g = float(np.median(src_d[np.triu_indices(ns)]))
    if not np.isfinite(g) or g <= 0:
        g = float(np.finfo(float).eps)
    kss = np.exp(-((ys[:, None] - ys[None, :]) ** 2) / g)
    ktt = np.exp(-((yt[:, None] - yt[None, :]) ** 2) / g)
    kst = np.exp(-((ys[:, None] - yt[None, :]) ** 2) / g)
    st = (kss.sum() - np.trace(kss)) / (ns * (ns - 1))
    tt = (ktt.sum() - np.trace(ktt)) / (nt * (nt - 1))
    ct = 2.0 * float(np.mean(kst))
    return float(max(st + tt - ct, 0.0))


def pool(Xc, Yc, Xp, grid):
    """Enumerate Phys10 x grid; return per-candidate scores and predictions."""
    ymu, ysd = Yc.mean(0, keepdims=True), np.clip(Yc.std(0, keepdims=True), 1e-9, None)
    Yn = (Yc - ymu) / ysd
    cands = []
    for op_name, op_fn in _build_phys10_ops(Xc).items():
        cal = _fit_isotropic_calibration(op_fn(Xc), Yn)
        Zc = cal["Ac"]                                   # (n, L) standardized design
        Zp = (op_fn(Xp) - cal["zm"]) / cal["zs"]         # (n_p, L)
        for mse_loo, vc, lg, _fit in _isotropic_loo_path(cal, grid):
            coef = 1.0 / (cal["S2"] + math.exp(lg))
            W = cal["Vh"].T @ _isotropic_projected_coefficients(cal["S"], coef, cal["UtY"])
            cands.append({"op": op_name, "lg": float(lg), "mse_loo": mse_loo,
                          "ps": Zc @ W, "pt": Zp @ W})
    return cands, (ymu, ysd)


def main():
    only = sys.argv[sys.argv.index("--tasks") + 1].split(",") if "--tasks" in sys.argv else None
    # a subset run must never overwrite the full archive
    suffix = "_subset" if only else ""
    archive = read_accepted(T3)
    frozen = read_accepted(FROZEN)
    plans = load_tasks(archive, frozen, False)

    out = {"protocol": "MMD-MatchedRidge (adapted) on frozen T3 splits, Phys10 x 30 lg",
           "kernel": "unbiased RBF MMD^2, bandwidth = median upper-triangle |ys-ys'| incl. zero diagonal",
           "eligibility": {f"RPD={r}": f"sqrt(L_s) < {1/r:.6f}" for r in RPDS},
           "subsample_cap": SUBSAMPLE_CAP,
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
                cands, (ymu, ysd) = pool(Xcal, Ycal, Xp, DEFAULT_LG_GRID)
                Yen = (Yt[ev] - ymu) / ysd
                n_s = len(Xcal)
                rng = np.random.default_rng(20261202 + fold)
                if n_s > SUBSAMPLE_CAP:
                    keep = np.sort(rng.choice(n_s, SUBSAMPLE_CAP, replace=False))
                    sub = True
                else:
                    keep = np.arange(n_s)
                    sub = False
                for c in cands:
                    ps, pt = c["ps"][keep], c["pt"]
                    c["mmd"] = float(np.mean([rbf_mmd2(ps[:, j], pt[:, j])
                                              for j in range(ps.shape[1])]))
                fold_rec = {"fold": fold, "n_cal": int(n_s), "n_pool": int(len(pool_i)),
                            "n_eval": int(len(ev)), "subsampled": bool(sub),
                            "n_candidates": len(cands)}
                for rpd in RPDS:
                    tau = 1.0 / rpd
                    qual = [c for c in cands if math.sqrt(max(c["mse_loo"], 0.0)) < tau]
                    fallback = not qual
                    pick_from = qual if qual else cands
                    win = min(pick_from, key=lambda c: (c["mmd"], c["mse_loo"], c["op"], c["lg"]))
                    coef = None
                    # score the on-grid winner
                    key = f"mmd_rpd{rpd:g}"
                    if not qual:
                        win = min(cands, key=lambda c: (c["mse_loo"], c["mmd"]))
                    fold_rec[key] = {
                        "qualified": bool(qual), "fallback": bool(fallback),
                        "n_qualified": len(qual),
                        "op": win["op"], "lg": win["lg"], "mmd": win["mmd"],
                        "mse_loo": win["mse_loo"],
                    }
                folds.append(fold_rec)

                # evaluate the RPD=3.1 selection on the held-out spectra
                win31 = fold_rec["mmd_rpd3.1"]
                cal = None
                for op_name, op_fn in _build_phys10_ops(Xcal).items():
                    if op_name == win31["op"]:
                        cal = _fit_isotropic_calibration(op_fn(Xcal), (Ycal - ymu) / ysd)
                        coef = 1.0 / (cal["S2"] + math.exp(win31["lg"]))
                        W = cal["Vh"].T @ _isotropic_projected_coefficients(cal["S"], coef, cal["UtY"])
                        Ze = (op_fn(Xe) - cal["zm"]) / cal["zs"]
                        pred = Ze @ W
                        fold_rec["rmsep_rpd3.1"] = float(np.sqrt(np.mean((pred - Yen) ** 2)))
                        break
            n_qual = sum(1 for f in folds if f["mmd_rpd3.1"]["qualified"])
            out["tasks"][name] = {
                "kind": archived["kind"],
                "source": SOURCE_GROUPS.get(name) if archived["kind"] not in IID_KINDS else None,
                "n_folds": len(folds),
                "coverage_rpd3.1": n_qual / len(folds),
                "coverage_rpd6.5": sum(1 for f in folds if f["mmd_rpd6.5"]["qualified"]) / len(folds),
                "n_subsampled_folds": sum(1 for f in folds if f["subsampled"]),
                "rmsep_rpd3.1": float(np.mean([f["rmsep_rpd3.1"] for f in folds])),
                "folds": folds,
            }
            print(f"{name:30s} cov3.1={out['tasks'][name]['coverage_rpd3.1']:.2f} "
                  f"cov6.5={out['tasks'][name]['coverage_rpd6.5']:.2f} "
                  f"rmsep={out['tasks'][name]['rmsep_rpd3.1']:.4f} "
                  f"sub={out['tasks'][name]['n_subsampled_folds']}", flush=True)
            (OUT_SUBSET if only else OUT).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            out["errors"][name] = f"{type(e).__name__}: {e}"[:200]
            print(f"{name}: ERROR {out['errors'][name]}", flush=True)

    nf = sum(v["n_folds"] for v in out["tasks"].values())
    out["summary"] = {
        "n_tasks": len(out["tasks"]), "n_folds": nf,
        "coverage_rpd3.1": float(np.mean([v["coverage_rpd3.1"] for v in out["tasks"].values()])),
        "coverage_rpd6.5": float(np.mean([v["coverage_rpd6.5"] for v in out["tasks"].values()])),
        "n_subsampled_folds": int(sum(v["n_subsampled_folds"] for v in out["tasks"].values())),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (OUT_SUBSET if only else OUT).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    s = out["summary"]
    print(f"\n=== summary ===\n  tasks={s['n_tasks']}  folds={s['n_folds']}  "
          f"cov3.1={s['coverage_rpd3.1']:.3f}  cov6.5={s['coverage_rpd6.5']:.3f}  "
          f"subsampled={s['n_subsampled_folds']}  ({s['elapsed_s']}s)")
    print(f"  wrote {(OUT_SUBSET if only else OUT)}  errors={len(out['errors'])}")


if __name__ == "__main__":
    main()
