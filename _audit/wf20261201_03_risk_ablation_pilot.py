"""Frozen Phys10 isotropic ridge candidates and held-out scoring for WF-20261201-03."""
from __future__ import annotations

import math
import os
import sys

import numpy as np
from scipy.stats import wasserstein_distance

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from chemdl.unified_pipeline import (
    _ensure_2d_y,
    _fit_isotropic_calibration,
    _isotropic_loo_path,
    _isotropic_projected_coefficients,
    _isotropic_target_variance,
)

ARMS = ("A", "B", "B_loo", "C")


def w1(a, b):
    """Exact 1-D Wasserstein-1 between equally weighted empirical samples."""
    return float(wasserstein_distance(np.asarray(a, float).ravel(), np.asarray(b, float).ravel()))


def select_candidates(Xc, Yc, Xt_pool, ops, grid, lam=1.0, lam_mode="fixed", alpha=0.1):
    """Freeze candidate scores and winners with calibration and unlabeled pool only."""
    Yc, _ = _ensure_2d_y(Yc)
    ymu = Yc.mean(axis=0, keepdims=True)
    ysd = np.clip(Yc.std(axis=0, keepdims=True), 1e-9, None)
    Yn = (Yc - ymu) / ysd
    grid = np.asarray(grid, float)
    if len(Xc) != len(Yc) or min(len(Xc), len(Xt_pool), len(grid), len(ops)) == 0:
        raise ValueError("Calibration, target pool, operators and gamma grid must be nonempty and aligned")
    if lam_mode not in ("fixed", "normalized"):
        raise ValueError(f"unknown lambda mode: {lam_mode!r}")

    candidates = []
    operator_states = {}
    for op_name, op_fn in ops.items():
        cal = _fit_isotropic_calibration(op_fn(Xc), Yn)
        pool_proj = ((op_fn(Xt_pool) - cal["zm"]) / cal["zs"]) @ cal["Vh"].T
        pool_second_moment = np.mean(pool_proj * pool_proj, axis=0)
        rows = []
        for mse_loo, vc, lg, pred_cal in _isotropic_loo_path(cal, grid):
            coef = 1.0 / (cal["S2"] + math.exp(lg))
            projected_weights = _isotropic_projected_coefficients(cal["S"], coef, cal["UtY"])
            pred_pool = pool_proj @ projected_weights
            vt = float(_isotropic_target_variance(pool_second_moment, cal["S2"], len(Yc), lg))
            distance = float(np.mean([w1(a, b) for a, b in zip(pred_cal.T, pred_pool.T)]))
            # leave-one-out variance factor (codex WF-20261202-01, M-B):
            # deleting row i leaves (v_i - h_i^2)/(1 - h_i)^2, averaged here.
            f_i = cal["S2"] / (cal["S2"] + math.exp(lg))
            h_i = (1.0 / len(Yc)) + (cal["U2"] @ f_i)
            v_i = (1.0 / len(Yc)) + (cal["U2"] @ (f_i * f_i))
            vc_loo = float(np.mean((v_i - h_i * h_i) / np.maximum((1.0 - h_i) ** 2, 1e-9)))
            rows.append({"op": op_name, "lg": lg, "mse_loo": mse_loo,
                         "vc": vc, "vc_loo": vc_loo, "vt": vt, "w1": distance})

        # Stage 2 estimates residual variance within each preprocessing operator.
        best_loo = min(rows, key=lambda row: row["mse_loo"])
        sig2 = best_loo["mse_loo"] / (1.0 + best_loo["vc"])
        for row in rows:
            row["sig2"] = sig2
            row["A"] = row["mse_loo"]
            row["B"] = row["mse_loo"] + sig2 * max(0.0, row["vt"] - row["vc"])
            row["B_loo"] = row["mse_loo"] + sig2 * max(0.0, row["vt"] - row["vc_loo"])
        candidates.extend(rows)

        # Keep only the arrays needed to form winner coefficients after all scores are known.
        operator_states[op_name] = (op_fn, {key: cal[key] for key in ("zm", "zs", "S", "S2", "UtY", "Vh")})

    med_mse = float(np.median([row["mse_loo"] for row in candidates]))
    med_w1 = float(np.median([row["w1"] for row in candidates]))
    if lam_mode == "normalized":
        lam = alpha * med_mse / max(med_w1, 1e-12)
    for row in candidates:
        row["C"] = row["mse_loo"] + lam * row["w1"]

    winners = {
        arm: min(candidates, key=lambda row: (row[arm], row["mse_loo"], row["op"], row["lg"]))
        for arm in ARMS
    }
    models = {}
    for arm, winner in winners.items():
        op_fn, cal = operator_states[winner["op"]]
        coef = 1.0 / (cal["S2"] + math.exp(winner["lg"]))
        weights = cal["Vh"].T @ _isotropic_projected_coefficients(cal["S"], coef, cal["UtY"])
        models[arm] = (op_fn, cal["zm"], cal["zs"], weights)
    return {
        "candidates": candidates,
        "winners": winners,
        "lambda": float(lam),
        "normalization": {"mode": lam_mode, "alpha": alpha, "median_mse_loo": med_mse, "median_w1": med_w1},
        "_models": models,
        "_ymu": ymu,
        "_ysd": ysd,
    }


def evaluate_winners(selection, Xt_eval, Yt_eval):
    """Apply the frozen winners and report calibration-standardized RMSEP."""
    Yt_eval, _ = _ensure_2d_y(Yt_eval)
    ymu, ysd = selection["_ymu"], selection["_ysd"]
    if Yt_eval.shape != (len(Xt_eval), ymu.shape[1]) or len(Yt_eval) == 0:
        raise ValueError("Evaluation spectra and responses must be nonempty and aligned")
    Yen = (Yt_eval - ymu) / ysd

    picks = {}
    preprocessed = {}
    for arm, winner in selection["winners"].items():
        name = winner["op"]
        op_fn, zm, zs, weights = selection["_models"][arm]
        if name not in preprocessed:
            preprocessed[name] = (op_fn(Xt_eval) - zm) / zs
        pred_std = preprocessed[name] @ weights
        pred_raw = pred_std * ysd + ymu
        picks[arm] = {
            "op": name, "lg": winner["lg"], "score": winner[arm],
            "rmsep": float(np.sqrt(np.mean((pred_std - Yen) ** 2))),
            "rmsep_raw": float(np.sqrt(np.mean((pred_raw - Yt_eval) ** 2))),
            "predictions": pred_raw, "predictions_standardized": pred_std,
        }
    return picks


def evaluate_task(Xc, Yc, Xt_pool, Xt_eval, Yt_eval, ops, grid, lam=1.0,
                  return_cands=False, lam_mode="fixed", alpha=0.1):
    """Compatibility entry point for the pilot and its audit diagnostics."""
    selection = select_candidates(Xc, Yc, Xt_pool, ops, grid, lam, lam_mode, alpha)
    if return_cands:
        return selection["candidates"]
    picks = evaluate_winners(selection, Xt_eval, Yt_eval)
    for pick in picks.values():
        del pick["predictions"], pick["predictions_standardized"]
    return picks, len(selection["candidates"])


def main():
    from _audit.wf20261201_03_risk_ablation_full import main as run

    run(["--pilot", *sys.argv[1:]])


if __name__ == "__main__":
    main()
