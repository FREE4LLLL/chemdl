"""WF-20261203-04: Exact Allen-PRESS identity verification & true fold-local 4-fold CV audit.

Covers Major 2 requirements from di-vopt-revision-20261202-simple.md:
1. Machine-precision verification (~1e-15) of fixed-design Allen-PRESS with unpenalized intercept
   (frozen phi, frozen zs, frozen ysd; fold-centered A_{-i} and Y_{-i}), diagnosing DSH's 4.4e-2 gap.
2. True fold-local 4-fold CV (refitting phi/MSC/EMSC reference, zm, zs, ymu, ysd inside every inner fold)
   vs. closed-form fixed-design Eq. (2) on representative tasks:
   - Corn_phys_m5_to_mp5 (Phys10 & raw-only control)
   - Tablets_X1_to_X2 (MSC/EMSC-heavy cross-instrument transfer)
   - P6_Timber_Std_to_Mod_Density (portable MicroNIR, n_cal=54)
   - P7_Timber_Std_iid_Density (small-sample i.i.d. control, n_cal=32)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chemdl.corn import load_corn
from chemdl.tablets import load_tablets
from chemdl.transfer import prep_snv
from chemdl.unified_pipeline import DEFAULT_LG_GRID, _build_phys10_ops
from _audit.run_prospective_blind_2026_12_02 import _load_timber_micronir


def _op_factory(op_name: str):
    return lambda X_fit: _build_phys10_ops(X_fit)[op_name]


def verify_exact_allen_press() -> dict:
    """Verify exact Allen-PRESS identity to ~1e-15 on Corn m5[:64], snv, moisture."""
    corn = load_corn()
    Xc = np.asarray(corn["m5"][:64], dtype=np.float64)
    yc = np.asarray(corn["y"][:64, 0:1], dtype=np.float64)

    Z = prep_snv(Xc)
    zm = Z.mean(axis=0)
    Zc = Z - zm
    zs = float(np.sqrt(np.mean(np.sum(Zc * Zc, axis=1))))
    A = Zc / zs
    ymu = yc.mean(axis=0)
    ysd = yc.std(axis=0)
    Yn = (yc - ymu) / ysd

    U, S, _ = np.linalg.svd(A, full_matrices=False)
    UtY = U.T @ Yn
    n = len(A)

    rows = []
    for lg in (-8.0, -4.0, 0.0):
        gam = float(np.exp(lg))
        d = (S * S) / (S * S + gam)
        yhat = (U * d) @ UtY
        h = 1.0 / n + np.sum((U * U) * d, axis=1)
        press_closed = float(np.mean(((Yn - yhat) / (1.0 - h)[:, None]) ** 2))

        errs_exact = []
        errs_no_xcenter = []
        errs_recalc_zs = []
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            Ai, yi = A[mask], Yn[mask]
            a_mu, y_mu = Ai.mean(axis=0), yi.mean(axis=0)
            Ac_i, yc_i = Ai - a_mu, yi - y_mu

            # 1) Exact fixed-design LOO with unpenalized intercept (frozen zs, fold-centered A_{-i}, Y_{-i})
            Ui, Si, Vti = np.linalg.svd(Ac_i, full_matrices=False)
            wi = Vti.T @ ((Si / (Si * Si + gam))[:, None] * (Ui.T @ yc_i))
            pred_exact = (A[i] - a_mu) @ wi + y_mu
            errs_exact.append(float(np.mean((Yn[i] - pred_exact) ** 2)))

            # 2) Omitting A_{-i} centering (reproduces DSH's 4.4e-2 discrepancy)
            Ui2, Si2, Vti2 = np.linalg.svd(Ai, full_matrices=False)
            wi2 = Vti2.T @ ((Si2 / (Si2 * Si2 + gam))[:, None] * (Ui2.T @ yc_i))
            pred_no_xc = A[i] @ wi2 + y_mu
            errs_no_xcenter.append(float(np.mean((Yn[i] - pred_no_xc) ** 2)))

            # 3) Recomputing zs inside fold (introduces ~1e-4 scaling drift)
            Z_tr = Z[mask]
            zm_tr = Z_tr.mean(axis=0)
            Zc_tr = Z_tr - zm_tr
            zs_tr = float(np.sqrt(np.mean(np.sum(Zc_tr * Zc_tr, axis=1))))
            A_tr = Zc_tr / zs_tr
            Ui3, Si3, Vti3 = np.linalg.svd(A_tr, full_matrices=False)
            wi3 = Vti3.T @ ((Si3 / (Si3 * Si3 + gam))[:, None] * (Ui3.T @ yc_i))
            pred_re_zs = ((Z[i] - zm_tr) / zs_tr) @ wi3 + y_mu
            errs_recalc_zs.append(float(np.mean((Yn[i] - pred_re_zs) ** 2)))

        p_exact = float(np.mean(errs_exact))
        p_no_xc = float(np.mean(errs_no_xcenter))
        p_re_zs = float(np.mean(errs_recalc_zs))
        rows.append({
            "log_gamma": lg,
            "press_closed": press_closed,
            "explicit_fixed_X_intercept": p_exact,
            "abs_diff_exact": abs(press_closed - p_exact),
            "explicit_no_X_center": p_no_xc,
            "rel_diff_no_X_center": abs(press_closed - p_no_xc) / press_closed,
            "explicit_recalc_zs": p_re_zs,
            "rel_diff_recalc_zs": abs(press_closed - p_re_zs) / press_closed,
        })
    return {
        "dataset": "Corn m5[:64], moisture, snv",
        "max_abs_diff_exact": max(r["abs_diff_exact"] for r in rows),
        "rows": rows,
    }


def _fit_iso_eval(Xc: np.ndarray, Yc: np.ndarray, Xp: np.ndarray, Xev: np.ndarray,
                  op_factory, lg_grid: np.ndarray):
    """Evaluate closed-form Allen-PRESS + Eq.(2) on a single operator."""
    fn = op_factory(Xc)
    Zc = np.asarray(fn(Xc), dtype=np.float64)
    Zp = np.asarray(fn(Xp), dtype=np.float64)
    Zev = np.asarray(fn(Xev), dtype=np.float64)

    zm = Zc.mean(axis=0)
    Zcc = Zc - zm
    zs = float(np.sqrt(np.mean(np.sum(Zcc * Zcc, axis=1)))) + 1e-12
    Ac = Zcc / zs
    Ap = (Zp - zm) / zs
    Aev = (Zev - zm) / zs

    ymu = Yc.mean(axis=0)
    ysd = np.where(Yc.std(axis=0) > 1e-12, Yc.std(axis=0), 1.0)
    Yn = (Yc - ymu) / ysd

    U, S, Vt = np.linalg.svd(Ac, full_matrices=False)
    UtY = U.T @ Yn
    ApV = Ap @ Vt.T
    AevV = Aev @ Vt.T
    n = len(Ac)

    s2 = S * S
    gams = np.exp(lg_grid)
    press_arr = np.empty(len(lg_grid), dtype=np.float64)
    vc_arr = np.empty(len(lg_grid), dtype=np.float64)
    vp_arr = np.empty(len(lg_grid), dtype=np.float64)

    for j, gam in enumerate(gams):
        d = s2 / (s2 + gam)
        yhat = (U * d) @ UtY
        h = 1.0 / n + np.sum((U * U) * d, axis=1)
        press_arr[j] = float(np.mean(((Yn - yhat) / np.maximum(1.0 - h, 1e-9)[:, None]) ** 2))
        vc_arr[j] = 1.0 / n + float(np.mean(np.sum((U * d) ** 2, axis=1)))
        f = S / (s2 + gam)
        vp_arr[j] = 1.0 / n + float(np.mean(np.sum((ApV * f) ** 2, axis=1)))

    j0 = int(np.argmin(press_arr))
    sig2 = float(press_arr[j0] / (1.0 + vc_arr[j0]))
    risks = press_arr + sig2 * np.maximum(vp_arr - vc_arr, 0.0)
    return {
        "press": press_arr,
        "vc": vc_arr,
        "vp": vp_arr,
        "sig2": sig2,
        "risk": risks,
        "S": S,
        "UtY": UtY,
        "AevV": AevV,
        "ymu": ymu,
        "ysd": ysd,
    }


def _fold_local_4fold_cv_mse(Xc: np.ndarray, Yc: np.ndarray, op_factory, lg_grid: np.ndarray, seed: int = 42) -> np.ndarray:
    """True fold-local 4-fold CV MSE: refits op (incl. MSC/EMSC), zm, zs, ymu, ysd inside each inner fold."""
    kf = KFold(n_splits=4, shuffle=True, random_state=seed)
    ymu_full = Yc.mean(axis=0)
    ysd_full = np.where(Yc.std(axis=0) > 1e-12, Yc.std(axis=0), 1.0)
    Yn_full = (Yc - ymu_full) / ysd_full

    sq_errs = np.zeros(len(lg_grid), dtype=np.float64)
    total_elems = 0
    gams = np.exp(lg_grid)

    for tr, va in kf.split(Xc):
        Xtr, Ytr = Xc[tr], Yc[tr]
        Xva = Xc[va]
        # Refit preprocessing operator strictly on inner train fold
        fn = op_factory(Xtr)
        Ztr = np.asarray(fn(Xtr), dtype=np.float64)
        Zva = np.asarray(fn(Xva), dtype=np.float64)

        zm = Ztr.mean(axis=0)
        Ztr_c = Ztr - zm
        zs = float(np.sqrt(np.mean(np.sum(Ztr_c * Ztr_c, axis=1)))) + 1e-12
        Atr = Ztr_c / zs
        Ava = (Zva - zm) / zs

        ymu_tr = Ytr.mean(axis=0)
        ysd_tr = np.where(Ytr.std(axis=0) > 1e-12, Ytr.std(axis=0), 1.0)
        Ytr_n = (Ytr - ymu_tr) / ysd_tr

        U, S, Vt = np.linalg.svd(Atr, full_matrices=False)
        UtY = U.T @ Ytr_n
        AvaV = Ava @ Vt.T
        s2 = S * S

        for j, gam in enumerate(gams):
            coef = S / (s2 + gam)
            pred_n = (AvaV * coef) @ UtY
            pred_raw = pred_n * ysd_tr + ymu_tr
            pred_std_full = (pred_raw - ymu_full) / ysd_full
            sq_errs[j] += float(np.sum((Yn_full[va] - pred_std_full) ** 2))
        total_elems += Yn_full[va].size

    return sq_errs / max(total_elems, 1)


def _predict_std_rmsep(res: dict, j: int, Yev: np.ndarray) -> float:
    gam = float(np.exp(DEFAULT_LG_GRID[j]))
    S = res["S"]
    coef = S / (S * S + gam)
    pred_n = (res["AevV"] * coef) @ res["UtY"]
    Yev_n = (Yev - res["ymu"]) / res["ysd"]
    return float(np.sqrt(np.mean((Yev_n - pred_n) ** 2)))


def run_task_audit(name: str, folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
                   ops_subset: list[str] | None = None) -> dict:
    sample_ops = list(_build_phys10_ops(folds[0][0]).keys())
    if ops_subset is not None:
        sample_ops = [k for k in sample_ops if k in ops_subset]
    bank = [(k, _op_factory(k)) for k in sample_ops]

    t_closed_total = 0.0
    t_foldlocal_total = 0.0
    fold_records = []

    for fi, (Xc, Yc, Xp, Xev, Yev) in enumerate(folds):
        if Yc.ndim == 1:
            Yc = Yc[:, None]
            Yev = Yev[:, None]

        # Arm A: Closed-form fixed-design Eq. (2)
        t0 = time.perf_counter()
        closed_by_op = {}
        best_a = (float("inf"), "", -1)
        for op_name, op_fn in bank:
            r = _fit_iso_eval(Xc, Yc, Xp, Xev, op_fn, DEFAULT_LG_GRID)
            closed_by_op[op_name] = r
            j_best = int(np.argmin(r["risk"]))
            sc = float(r["risk"][j_best])
            if sc < best_a[0]:
                best_a = (sc, op_name, j_best)
        t_closed_total += time.perf_counter() - t0

        # Arm B: True fold-local 4-fold CV MSE + Eq. (2) excess variance
        t1 = time.perf_counter()
        best_b = (float("inf"), "", -1)
        fl_mse_by_op = {}
        for op_name, op_fn in bank:
            cv_mse = _fold_local_4fold_cv_mse(Xc, Yc, op_fn, DEFAULT_LG_GRID, seed=42 + fi)
            fl_mse_by_op[op_name] = cv_mse
            r = closed_by_op[op_name]
            j0 = int(np.argmin(cv_mse))
            sig2_fl = float(cv_mse[j0] / (1.0 + r["vc"][j0]))
            risk_fl = cv_mse + sig2_fl * np.maximum(r["vp"] - r["vc"], 0.0)
            j_best = int(np.argmin(risk_fl))
            sc = float(risk_fl[j_best])
            if sc < best_b[0]:
                best_b = (sc, op_name, j_best)
        t_foldlocal_total += time.perf_counter() - t1

        op_a, j_a = best_a[1], best_a[2]
        op_b, j_b = best_b[1], best_b[2]
        rmsep_a = _predict_std_rmsep(closed_by_op[op_a], j_a, Yev)
        rmsep_b = _predict_std_rmsep(closed_by_op[op_b], j_b, Yev)

        # Fixed-candidate PRESS vs fold-local CV MSE difference at Arm A's chosen (op_a, j_a)
        press_a = float(closed_by_op[op_a]["press"][j_a])
        fl_mse_at_a = float(fl_mse_by_op[op_a][j_a])

        fold_records.append({
            "fold": fi,
            "n_cal": int(len(Xc)),
            "n_pool": int(len(Xp)),
            "n_eval": int(len(Xev)),
            "closed_op": op_a,
            "closed_lg": float(DEFAULT_LG_GRID[j_a]),
            "foldlocal_op": op_b,
            "foldlocal_lg": float(DEFAULT_LG_GRID[j_b]),
            "op_agree": op_a == op_b,
            "exact_agree": (op_a == op_b and j_a == j_b),
            "press_at_a": press_a,
            "foldlocal_mse_at_a": fl_mse_at_a,
            "abs_press_diff": abs(press_a - fl_mse_at_a),
            "rmsep_closed": rmsep_a,
            "rmsep_foldlocal": rmsep_b,
        })

    mean_a = float(np.mean([r["rmsep_closed"] for r in fold_records]))
    mean_b = float(np.mean([r["rmsep_foldlocal"] for r in fold_records]))
    return {
        "task": name,
        "n_folds": len(folds),
        "op_agree_rate": float(np.mean([r["op_agree"] for r in fold_records])),
        "exact_agree_rate": float(np.mean([r["exact_agree"] for r in fold_records])),
        "mean_abs_press_diff": float(np.mean([r["abs_press_diff"] for r in fold_records])),
        "mean_rmsep_closed": mean_a,
        "mean_rmsep_foldlocal": mean_b,
        "ratio_foldlocal_over_closed": mean_b / mean_a,
        "elapsed_closed_s": round(t_closed_total, 3),
        "elapsed_foldlocal_s": round(t_foldlocal_total, 3),
        "folds": fold_records,
    }


def build_folds():
    tasks = {}

    # 1. Corn m5 -> mp5 (5-fold physical sample disjoint cal vs eval, pool = mp5[cal])
    corn = load_corn()
    X_m5 = np.asarray(corn["m5"], dtype=np.float64)
    X_mp5 = np.asarray(corn["mp5"], dtype=np.float64)
    Y_corn = np.asarray(corn["y"], dtype=np.float64)
    kf5 = KFold(n_splits=5, shuffle=True, random_state=20261130)
    corn_folds = []
    for tr, te in kf5.split(X_m5):
        corn_folds.append((X_m5[tr], Y_corn[tr], X_mp5[tr], X_mp5[te], Y_corn[te]))
    tasks["Corn_phys_m5_to_mp5_Phys10"] = (corn_folds, None)
    tasks["Corn_phys_m5_to_mp5_RawOnly"] = (corn_folds, ["raw"])

    # 2. Tablets X1 -> X2 (MSC/EMSC heavy; part 0 = 155 cal, part 1 = 460 test)
    tab = load_tablets()
    part = np.asarray(tab["part"])
    m_cal = part == 0
    m_val = part == 1
    X1, Y1 = np.asarray(tab["X1"][m_cal], dtype=np.float64), np.asarray(tab["y"][m_cal], dtype=np.float64)
    X2, Y2 = np.asarray(tab["X2"][m_val], dtype=np.float64), np.asarray(tab["y"][m_val], dtype=np.float64)
    tab_folds = []
    for r in range(5):
        rng = np.random.default_rng(20261130 + r)
        perm = rng.permutation(len(X2))
        mid = len(X2) // 2
        tab_folds.append((X1, Y1, X2[perm[:mid]], X2[perm[mid:]], Y2[perm[mid:]]))
    tasks["Tablets_X1_to_X2_Phys10"] = (tab_folds, None)

    # 3 & 4. Timber P6 (Std->Mod, n_cal=54) and P7 (Std i.i.d., n_cal=32)
    groups, X_timb, _, y_dens = _load_timber_micronir()
    m_std = np.isin(groups, ["I", "II", "III"])
    X_std, y_std_d = X_timb[m_std], y_dens[m_std]
    X_mod, y_mod_d = X_timb[~m_std], y_dens[~m_std]
    p6_folds = []
    for r in range(5):
        rng = np.random.default_rng(20261202 + r)
        perm = rng.permutation(len(X_mod))
        mid = len(X_mod) // 2
        p6_folds.append((X_std, y_std_d, X_mod[perm[:mid]], X_mod[perm[mid:]], y_mod_d[perm[mid:]]))
    tasks["P6_Timber_Std_to_Mod_Density"] = (p6_folds, None)

    p7_folds = []
    for r in range(5):
        rng = np.random.default_rng(20261202 + 100 + r)
        perm = rng.permutation(len(X_std))
        cal, pool, ev = perm[:32], perm[32:43], perm[43:]
        p7_folds.append((X_std[cal], y_std_d[cal], X_std[pool], X_std[ev], y_std_d[ev]))
    tasks["P7_Timber_Std_iid_Density"] = (p7_folds, None)

    return tasks


def main():
    t0 = time.perf_counter()
    exact_check = verify_exact_allen_press()
    tasks = build_folds()
    results = {}
    for name, (folds, subset) in tasks.items():
        results[name] = run_task_audit(name, folds, ops_subset=subset)

    out = {
        "description": "WF-20261203-04 Exact Allen-PRESS verification & true fold-local 4-fold CV audit",
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
        "exact_allen_press_check": exact_check,
        "fold_local_cv_tasks": results,
    }
    out_path = ROOT / "_audit" / "res_wf20261203_fold_local_cv.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"Exact Allen-PRESS max_abs_diff = {exact_check['max_abs_diff_exact']:.3e}")
    for name, res in results.items():
        print(
            f"{name:32s} | op_agree={res['op_agree_rate']:.0%} | "
            f"closed={res['mean_rmsep_closed']:.4f} vs foldlocal={res['mean_rmsep_foldlocal']:.4f} "
            f"(ratio={res['ratio_foldlocal_over_closed']:.4f}) | "
            f"t_closed={res['elapsed_closed_s']:.2f}s vs t_fl={res['elapsed_foldlocal_s']:.2f}s"
        )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
