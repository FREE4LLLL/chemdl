"""WF-20261202-03 item 1 (M7): repaired APF-WD on the accepted 31-task frozen splits.

The APF implementation in bench_head2head_2026_11_30.py already carries the WF-02
repairs (per-inner-fold operator fitting with that fold's own reference spectrum,
and PLS components capped by the smallest training fold). This script only drives
it onto the SAME frozen T3 splits used by every other table.

Baselines compared: grid8 (prep-grid + ridge, from the archive) and v2 (explicit
Phys18 + PCA TC, from the archive). APF-WD is recomputed here.

Output: _audit/res_wf20261202_03_apf_wd_corrected.json
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chemdl.transfer import rmsep                                       # noqa: E402
from _audit.bench_head2head_2026_11_30 import fit_predict_apf_wd_phys10  # noqa: E402
from _audit.wf20261201_03_risk_ablation_full import (                    # noqa: E402
    IID_KINDS, SOURCE_GROUPS, load_tasks, publish, ratio_stats, read_accepted,
)

T3 = ROOT / "_audit" / "res_t3_unified_31tasks_2026_12_01.json"
FROZEN = ROOT / "_audit" / "corn_physical_split_2026_11_30.json"
OUTPUT = ROOT / "_audit" / "res_wf20261202_03_apf_wd_corrected.json"


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    archive = read_accepted(T3)
    frozen = read_accepted(FROZEN)
    plans = load_tasks(archive, frozen, False)

    out = {"protocol": "accepted 31-task frozen splits; APF-WD = Gu-2026 dual metric "
                       "(norm RMSECV^2 + norm WD^2) over Phys10 x LV{6..10}, 4 inner folds",
           "baselines": {name: str(T3.relative_to(ROOT)) for name in ("grid8", "v2")},
           "tasks": {}, "errors": {}}

    for name, task in plans.items():
        t0 = time.perf_counter()
        try:
            archived, Xc, Yc, Xt, Yt, splits = task
            kind = archived["kind"]
            rows = []
            for fold, (cal, pool, ev, provenance) in enumerate(splits):
                Xcal, Ycal = Xc[cal], Yc[cal]
                ymu = Ycal.mean(axis=0, keepdims=True)
                ysd = np.clip(Ycal.std(axis=0, keepdims=True), 1e-9, None)
                ycn = (Ycal - ymu) / ysd
                Yen = (Yt[ev] - ymu) / ysd
                pred = fit_predict_apf_wd_phys10(Xcal, ycn, Xt[pool], Xt[ev])
                reference = archived["repeats"][fold]
                rows.append({"fold": fold, **provenance, "apf_wd": float(rmsep(pred, Yen)),
                             "grid8": reference["grid8"], "v2": reference["v2"]})
            means = {key: float(np.mean([row[key] for row in rows]))
                     for key in ("apf_wd", "grid8", "v2")}
            out["tasks"][name] = {
                "kind": kind,
                "source": SOURCE_GROUPS.get(name) if kind not in IID_KINDS else None,
                "means": means,
                "per_fold": rows,
                "sec": round(time.perf_counter() - t0, 1),
            }
            print(f"{name:30s} APF-WD {means['apf_wd']:.4f}  ({time.perf_counter()-t0:.1f}s)", flush=True)
        except Exception as e:
            out["errors"][name] = f"{type(e).__name__}: {e}"[:200]
            print(f"{name}: ERROR {out['errors'][name]}", flush=True)

    if out["errors"] or len(out["tasks"]) != 31:
        raise RuntimeError(f"Incomplete APF-WD benchmark: {out['errors']}")
    out["summary"] = {
        f"apf_vs_{ref}": ratio_stats([t["means"]["apf_wd"] / t["means"][ref]
                                     for t in out["tasks"].values()])
        for ref in ("grid8", "v2")
    }
    publish(OUTPUT, out)
    print(out["summary"])


if __name__ == "__main__":
    main()
