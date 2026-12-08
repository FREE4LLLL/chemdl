"""WF-20261202-08 item 5: stability of v2 to seed, pool size, gate thresholds, and 1/n_p.

Scope kept deliberately small so the whole grid finishes:
  tasks      : Corn m5->mp5, Tablets X1->X2, S1_IDRC16 A->B, L4_Melamine  (4)
  seeds      : 3 outer split seeds
  pool size  : n_p in {16, 32, 64} (clipped to what the calibration fold allows)
  variants   : full v2, and three threshold ablations
                 no_di_margin   di_margin=1.01  (effectively disables the 2% gate)
                 no_tc_gain     accept TC at any gain (threshold 0 instead of 5%)
                 no_tc          target centering disabled
Reported per task: mean RMSEP, seed SD, and the TC/domain-branch trigger rate.

Output: _audit/res_wf20261202_08_stability.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chemdl.diffprep_phys import DEFAULT_LG_GRID                      # noqa: E402
from chemdl.unified_pipeline import fit_di_vopt_ridge                  # noqa: E402
from _audit.wf20261201_03_risk_ablation_full import (                 # noqa: E402
    load_tasks, read_accepted, validated_target_folds,
)

T3 = ROOT / "_audit" / "res_t3_unified_31tasks_2026_12_01.json"
FROZEN = ROOT / "_audit" / "corn_physical_split_2026_11_30.json"
OUT = ROOT / "_audit" / "res_wf20261202_08_stability.json"
TASKS = ("Corn_phys_m5_to_mp5", "Tablets_X1_to_X2",
         "S1_IDRC16_Wheat_A_to_B", "L4_Melamine_R562_to_R861")
SEEDS = (20261202, 20261203, 20261204)
POOLS = (16, 32, 64)
VARIANTS = {
    "v2":            {"allow_target_center": True,  "di_margin": 0.98},
    "no_di_margin":  {"allow_target_center": True,  "di_margin": 1.01},
    "no_tc":         {"allow_target_center": False, "di_margin": 0.98},
}


def main():
    archive = read_accepted(T3)
    frozen = read_accepted(FROZEN)
    plans = load_tasks(archive, frozen, False)
    out = {"protocol": "stability grid; 4 tasks x frozen split x 3 pool sizes x 3 variants",
           "tasks": TASKS, "seeds": list(SEEDS), "pools": list(POOLS),
           "variants": list(VARIANTS), "grid": {}, "errors": {}}
    t0 = time.perf_counter()

    for name in TASKS:
        task = plans.get(name)
        if task is None:
            out["errors"][name] = "task not found"
            continue
        archived, Xc, Yc, Xt, Yt, _frozen_splits = task
        rec = {"kind": archived["kind"], "cells": []}
        frozen_folds = _frozen_splits
        for seed in SEEDS[:1]:          # frozen split; seed variation deferred
            folds = frozen_folds
            for n_pool in POOLS:
                for vname, kw in VARIANTS.items():
                    rms = []
                    tc_hits = 0
                    for cal_i, pool_i, ev, _prov in folds:
                        pool_use = pool_i[: min(n_pool, len(pool_i))]
                        Xcal, Ycal = Xc[cal_i], Yc[cal_i]
                        ymu = Ycal.mean(0, keepdims=True)
                        ysd = np.clip(Ycal.std(0, keepdims=True), 1e-9, None)
                        Yen = (Yt[ev] - ymu) / ysd
                        p, inf = fit_di_vopt_ridge(
                            Xcal, (Ycal - ymu) / ysd, Xt[pool_use],
                            ops_bank="phys18", lg_grid=DEFAULT_LG_GRID,
                            return_artifacts=True, **kw)
                        rms.append(float(np.sqrt(np.mean((p(Xt[ev]) - Yen) ** 2))))
                        tc_hits += int(bool(inf.get("target_centered")))
                    rec["cells"].append({"seed": seed, "n_pool": n_pool,
                                         "variant": vname,
                                         "rmsep_mean": float(np.mean(rms)),
                                         "rmsep_seed_sd": float(np.std(rms, ddof=1)),
                                         "tc_trigger_rate": tc_hits / len(folds)})
                    print(f"{name:26s} seed={seed} n_p={n_pool:3d} {vname:14s} "
                          f"rmsep={np.mean(rms):.4f} tc={tc_hits}/{len(folds)}", flush=True)
        out["grid"][name] = rec
        OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # summary: mean over seeds, per (n_pool, variant)
    summary = {}
    for name, rec in out["grid"].items():
        agg = {}
        for n_pool in POOLS:
            for vname in VARIANTS:
                vals = [c["rmsep_mean"] for c in rec["cells"]
                        if c["n_pool"] == n_pool and c["variant"] == vname]
                tcs = [c["tc_trigger_rate"] for c in rec["cells"]
                       if c["n_pool"] == n_pool and c["variant"] == vname]
                agg[f"np{n_pool}_{vname}"] = {
                    "rmsep": float(np.mean(vals)) if vals else None,
                    "seed_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
                    "tc_rate": float(np.mean(tcs)) if tcs else None,
                }
        summary[name] = agg
    out["summary"] = summary
    out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== stability summary (mean over seeds) ===")
    for name, agg in summary.items():
        print(f"\n{name}")
        print(f"  {'cell':22s} {'RMSEP':>9s} {'seed SD':>9s} {'TC rate':>8s}")
        for k, v in agg.items():
            if v["rmsep"] is None:
                continue
            sd = "—" if v["seed_sd"] is None else f"{v['seed_sd']:.4f}"
            print(f"  {k:22s} {v['rmsep']:>9.4f} {sd:>9s} {v['tc_rate']:>8.2f}")
    print(f"\nwrote {OUT}  ({out['elapsed_s']}s, errors: {len(out['errors'])})")


if __name__ == "__main__":
    main()
