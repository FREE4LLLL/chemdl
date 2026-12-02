"""WF-20261202-03 item 2 (M8): v2 + Stage 3 (K=5) vs same-budget KS+AugRidge (K=5).

Two comparisons, kept separate as codex asked:
  (i)  updater only  : both arms use the SAME KS-selected K samples;
                       v2+Stage3(sel_ks)  vs  KS+AugRidge
  (ii) whole pipeline: Stage 3 uses its own VOpt sample selection;
                       v2+Stage3(sel_act) vs  KS+AugRidge

All arms share frozen T3 splits and K=5. Both Stage 3 arms use the public
pipeline entry point with Phys18 + PCA target centering.

Output: _audit/res_wf20261202_03_stage3_ks_public.json
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chemdl.diffprep_phys import DEFAULT_LG_GRID                       # noqa: E402
from chemdl.transfer import rmsep, select_kennard_stone               # noqa: E402
from chemdl.unified_pipeline import (                                  # noqa: E402
    _build_phys10_ops, fit_aug_ridge_baseline, fit_unified_spectral_pipeline,
)
from _audit.wf20261201_03_risk_ablation_full import (                  # noqa: E402
    IID_KINDS, SOURCE_GROUPS, load_tasks, publish, ratio_stats, read_accepted,
)

T3 = ROOT / "_audit" / "res_t3_unified_31tasks_2026_12_01.json"
FROZEN = ROOT / "_audit" / "corn_physical_split_2026_11_30.json"
K = 5
OUTPUT = ROOT / "_audit" / "res_wf20261202_03_stage3_ks_public.json"


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    archive = read_accepted(T3)
    frozen = read_accepted(FROZEN)
    plans = load_tasks(archive, frozen, False)

    out = {"protocol": "frozen T3; public Stage 3 entry point; Phys18 + PCA TC; K=5",
           "arms": {"ks_augridge": "KS on SNV spectra + augmented ridge",
                    "v2_s3_ks": "KS selection, Stage-3 updater (updater-only comparison)",
                    "v2_s3_act": "Stage-3 own VOpt selection + updater (whole pipeline)"},
           "tasks": {}, "errors": {}}

    for name, task in plans.items():
        try:
            archived, Xc, Yc, Xt, Yt, splits = task
            kind = archived["kind"]
            if kind in IID_KINDS:
                continue

            rows = {"ks_augridge": [], "v2_s3_ks": [], "v2_s3_act": []}
            details = []
            for fold, (cal, pool, ev, provenance) in enumerate(splits):
                Xcal, Ycal = Xc[cal], Yc[cal]
                ymu = Ycal.mean(axis=0, keepdims=True)
                ysd = np.clip(Ycal.std(axis=0, keepdims=True), 1e-9, None)
                ycn = (Ycal - ymu) / ysd
                Yen = (Yt[ev] - ymu) / ysd
                Xp = Xt[pool]
                Xe = Xt[ev]

                # Keep the SNV metric used for KS in the original experiment.
                snv = _build_phys10_ops(Xcal)["snv"]
                sel_ks = select_kennard_stone(snv(Xp), K)

                def labels(indices):
                    return (Yt[pool[indices]] - ymu) / ysd

                p_aug = fit_aug_ridge_baseline(
                    Xcal, ycn, Xp[sel_ks], labels(sel_ks), lg_grid=DEFAULT_LG_GRID,
                )
                rows["ks_augridge"].append(float(rmsep(p_aug(Xe), Yen)))

                detail = {"fold": fold, **provenance}
                for arm, selected in (("v2_s3_ks", sel_ks), ("v2_s3_act", None)):
                    pred, info = fit_unified_spectral_pipeline(
                        Xcal, ycn, X_tgt_unlab=Xp, lg_grid=DEFAULT_LG_GRID,
                        active_budget_k=K, sel_idx=selected, oracle_label_fn=labels,
                        ops_bank="phys18", allow_target_center=True,
                    )
                    indices = np.asarray(info["sel_idx"])
                    if len(set(indices)) != K or (selected is not None and not np.array_equal(indices, selected)):
                        raise ValueError("Stage 3 selected an unexpected set of target labels")
                    rows[arm].append(float(rmsep(pred(Xe), Yen)))
                    detail[arm] = {"target_indices": pool[indices].tolist(),
                                   "branch": info["chosen_branch"]}
                details.append(detail)

            means = {k: float(np.mean(v)) for k, v in rows.items()}
            base = means["ks_augridge"]
            out["tasks"][name] = {
                "kind": kind, "source": SOURCE_GROUPS.get(name),
                "means": means,
                "vs_ks_pct": {k: round((v / base - 1) * 100, 3) for k, v in means.items()},
                "per_fold": rows,
                "fold_details": details,
            }
            print(f"{name:30s} KS+Aug {base:.4f} | s3_updater {(means['v2_s3_ks']/base-1)*100:+6.2f}% "
                  f"| s3_pipeline {(means['v2_s3_act']/base-1)*100:+6.2f}%", flush=True)
        except Exception as e:
            out["errors"][name] = f"{type(e).__name__}: {e}"[:200]
            print(f"{name}: ERROR {out['errors'][name]}", flush=True)

    if out["errors"] or len(out["tasks"]) != 25:
        raise RuntimeError(f"Incomplete Stage 3 benchmark: {out['errors']}")
    out["summary"] = {}
    for name, arm, ref in (
        ("same_ks_labels", "v2_s3_ks", "ks_augridge"),
        ("active_pipeline", "v2_s3_act", "ks_augridge"),
        ("active_vs_ks_same_updater", "v2_s3_act", "v2_s3_ks"),
    ):
        out["summary"][name] = ratio_stats([t["means"][arm] / t["means"][ref]
                                           for t in out["tasks"].values()])
    publish(OUTPUT, out)
    print(out["summary"])


if __name__ == "__main__":
    main()
