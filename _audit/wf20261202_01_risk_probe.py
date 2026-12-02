"""WF-20261202-01 M-B diagnostics for fixed-operator isotropic ridge."""
from __future__ import annotations

import json
import math
from itertools import product
from pathlib import Path

import numpy as np

from chemdl.unified_pipeline import (
    DEFAULT_LG_GRID,
    PREPS,
    _ensure_2d_y,
    _fit_isotropic_calibration,
    _isotropic_loo_path,
    _isotropic_projected_coefficients,
    _isotropic_target_variance,
)

PATH_LOG_STEP = float(DEFAULT_LG_GRID[1] - DEFAULT_LG_GRID[0])
OUTPUT = Path(__file__).with_name("res_wf20261202_01_risk_probe.json")


def loo_prediction_variance(cal: dict, log_gamma: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-row fit and LOO prediction variances per unit response-noise variance.

    The ridge penalty and feature scales are fixed. The unpenalized intercept
    is re-estimated after each deletion. Variance excludes held-out label noise.
    """
    fraction = cal["S2"] / (cal["S2"] + math.exp(log_gamma))
    intercept_variance = 1.0 / len(cal["Yc"])
    leverage = intercept_variance + cal["U2"] @ fraction
    fitted_variance = intercept_variance + cal["U2"] @ (fraction ** 2)
    deleted_variance = (fitted_variance - leverage ** 2) / (1.0 - leverage) ** 2
    return fitted_variance, deleted_variance


def _excess_disagreement(source, target, weights):
    source_mse = float(np.mean((source @ weights) ** 2))
    target_mse = float(np.mean((target @ weights) ** 2))
    return {
        "source_mse": source_mse,
        "target_mse": target_mse,
        "positive_excess_mse": max(0.0, target_mse - source_mse),
    }


def probe_ridge(source, response, target_pool, log_gamma: float) -> dict:
    """Report fixed-candidate diagnostics with a source PRESS anchor."""
    y, _ = _ensure_2d_y(response)
    yn = (y - y.mean(axis=0)) / np.maximum(y.std(axis=0), 1e-9)
    cal = _fit_isotropic_calibration(source, yn)
    anchor_mse, anchor_vc, anchor_lg, _ = min(
        _isotropic_loo_path(cal, DEFAULT_LG_GRID), key=lambda row: row[0],
    )
    source_proj = cal["Ac"] @ cal["Vh"].T
    target_proj = ((target_pool - cal["zm"]) / cal["zs"]) @ cal["Vh"].T

    def weights(lg):
        return _isotropic_projected_coefficients(
            cal["S"], 1.0 / (cal["S2"] + math.exp(lg)), cal["UtY"],
        )

    vc_in_rows, vc_loo_rows = loo_prediction_variance(cal, log_gamma)
    vc_in, vc_loo = float(vc_in_rows.mean()), float(vc_loo_rows.mean())
    vt = float(_isotropic_target_variance(
        target_proj ** 2, cal["S2"], len(y), log_gamma,
    ).mean())
    # Keep the archived sigma² estimate fixed to isolate the baseline change.
    sig2 = anchor_mse / (1.0 + anchor_vc)
    return {
        "log_gamma": float(log_gamma),
        "source_press_anchor_log_gamma": anchor_lg,
        "source_press_anchor_mse": anchor_mse,
        "source_v_in": vc_in,
        "source_v_loo": vc_loo,
        "target_v": vt,
        "variance_excess_in": max(0.0, vt - vc_in),
        "variance_excess_loo": max(0.0, vt - vc_loo),
        "weighted_variance_excess_in": sig2 * max(0.0, vt - vc_in),
        "weighted_variance_excess_loo": sig2 * max(0.0, vt - vc_loo),
        "anchor_disagreement": _excess_disagreement(
            source_proj, target_proj, weights(log_gamma) - weights(anchor_lg),
        ),
        "path_disagreement": _excess_disagreement(
            source_proj, target_proj,
            weights(log_gamma + PATH_LOG_STEP) - weights(log_gamma - PATH_LOG_STEP),
        ),
    }


def synthetic_controls() -> dict:
    signs = np.tile(list(product((-1.0, 1.0), repeat=3)), (8, 1))
    source = signs[:, :2] * [1.0, 0.01]
    y = signs[:, 0] + signs[:, 1] + 0.05 * signs[:, 2]
    weak_axis_broadening = source.copy()
    weak_axis_broadening[:, 1] *= 4.0
    strong_axis_translation = source.copy()
    strong_axis_translation[:, 0] += 1.0
    # Candidate near the weak singular-value scale with all data sets fixed.
    lg = float(DEFAULT_LG_GRID[np.argmin(abs(DEFAULT_LG_GRID - math.log(0.01 ** 2 * len(y))))])
    return {
        "identical_pool": probe_ridge(source, y, source, lg),
        "weak_axis_broadening": probe_ridge(source, y, weak_axis_broadening, lg),
        "strong_axis_translation": probe_ridge(source, y, strong_axis_translation, lg),
    }


def tree_nsc_fold_zero() -> dict:
    from _audit._round3_unseen_loaders import load_round3_unseen_tasks
    from _audit.wf20261201_03_risk_ablation_full import SRC, read_accepted, validated_target_folds

    task_name = "S3_TreeNSC_Sugars"
    archived = read_accepted(SRC)["tasks_31"][task_name]
    data = next(task for task in load_round3_unseen_tasks()
                if task["task_id"] == "R3_TreeNSC_Woody__Sugars")
    source, target = data["X_cal"], data["X_test"]
    first_seed = archived["repeats"][0]["seed"]
    cal, pool, _, provenance = next(validated_target_folds(
        len(source), len(target), first_seed, False, archived["repeats"],
    ))
    log_gamma = DEFAULT_LG_GRID[np.argmin(abs(DEFAULT_LG_GRID - (-6.55)))]
    return {
        "task": task_name,
        "fold": 0,
        "operator": "snv",
        "n_source": len(cal),
        "n_pool": len(pool),
        **provenance,
        **probe_ridge(PREPS["snv"](source[cal]), data["y_cal"][cal],
                      PREPS["snv"](target[pool]), log_gamma),
    }


def main():
    result = {
        "scope": "Fixed-candidate diagnostics without combined score or target labels",
        "path_log_gamma_step": PATH_LOG_STEP,
        "synthetic": synthetic_controls(),
        "tree_nsc_fold_zero": tree_nsc_fold_zero(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
