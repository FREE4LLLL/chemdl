"""WF-20261203-09: Recompute original-scale robust statistics (median, range, MAE) from frozen external replay."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPLAY_PATH = ROOT / "paper_assets" / "review_bundle" / "artifacts" / "WF-20261203-02-external-replay.json"
OUT_PATH = ROOT / "runs" / "WF-20261203-09-external-robust-stats.json"


def main() -> None:
    rep = json.loads(REPLAY_PATH.read_text(encoding="utf-8"))
    summary: dict[str, dict] = {}

    for tname in (
        "P1_WheatDON_Milled_to_Intact",
        "P2_WheatDON_Intact_to_Milled",
        "P3_WheatDON_Austria_to_France_Intact",
        "P6_Timber_Std_to_Mod_Density",
    ):
        is_wheat = tname.startswith("P1") or tname.startswith("P2") or tname.startswith("P3")
        folds = rep["tasks"][tname]["half"]["folds"]
        summary[tname] = {"scale": "original_workbook_numeric_direct_expm1" if is_wheat else "kg/m3", "methods": {}}

        for mkey in ("grid8", "di_pls", "coral_full", "v2"):
            fold_rmsep = []
            fold_mae = []
            for f in folds:
                m = f["methods"][mkey]
                y_model = np.asarray(f["y_model_scale"], dtype=np.float64)
                pred_model = np.asarray(m["pred_std"], dtype=np.float64) * float(f["source_sd"]) + float(f["source_mean"])
                if is_wheat:
                    y_orig = np.expm1(y_model)
                    pred_orig = np.expm1(pred_model)
                else:
                    y_orig = y_model
                    pred_orig = pred_model
                err = pred_orig - y_orig
                fold_rmsep.append(float(np.sqrt(np.mean(err * err))))
                fold_mae.append(float(np.mean(np.abs(err))))

            summary[tname]["methods"][mkey] = {
                "fold_rmsep": [round(x, 6) for x in fold_rmsep],
                "rmsep_mean": round(float(np.mean(fold_rmsep)), 6),
                "rmsep_median": round(float(np.median(fold_rmsep)), 6),
                "rmsep_min": round(float(np.min(fold_rmsep)), 6),
                "rmsep_max": round(float(np.max(fold_rmsep)), 6),
                "fold_mae": [round(x, 6) for x in fold_mae],
                "mae_mean": round(float(np.mean(fold_mae)), 6),
                "mae_median": round(float(np.median(fold_mae)), 6),
            }

    out = {
        "source_replay": "reports/workflow/codex/outbox/WF-20261203-02-external-replay.json",
        "prereg_sha256": rep.get("prereg_sha256"),
        "code_sha256": rep.get("code_sha256"),
        "back_transform": "Direct expm1(pred_std * source_sd + source_mean) without bias correction for P1-P3; identity for P6",
        "tasks": summary,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Print anchor verification
    p2g = summary["P2_WheatDON_Intact_to_Milled"]["methods"]["grid8"]
    p2v = summary["P2_WheatDON_Intact_to_Milled"]["methods"]["v2"]
    p3g = summary["P3_WheatDON_Austria_to_France_Intact"]["methods"]["grid8"]
    p3v = summary["P3_WheatDON_Austria_to_France_Intact"]["methods"]["v2"]
    print(f"P2 Grid8 RMSEP range: {p2g['rmsep_min']:.2f} - {p2g['rmsep_max']:.2f}, median: {p2g['rmsep_median']:.2f}, MAE mean: {p2g['mae_mean']:.2f}")
    print(f"P2 v2    RMSEP range: {p2v['rmsep_min']:.2f} - {p2v['rmsep_max']:.2f}, median: {p2v['rmsep_median']:.2f}, MAE mean: {p2v['mae_mean']:.2f}")
    print(f"P3 Grid8 RMSEP median: {p3g['rmsep_median']:.2f}, MAE mean: {p3g['mae_mean']:.2f}")
    print(f"P3 v2    RMSEP median: {p3v['rmsep_median']:.2f}, MAE mean: {p3v['mae_mean']:.2f}")
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
