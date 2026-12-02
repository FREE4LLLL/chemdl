"""Paired, reused-task evaluation of the response-protected gate on frozen T3 splits."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _audit.wf20261201_03_risk_ablation_full import (
    FROZEN, SRC, IID_KINDS, SOURCE_GROUPS, load_tasks, publish, ratio_stats, read_accepted,
)
import numpy as np

from chemdl.unified_pipeline import fit_di_vopt_ridge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    plans = load_tasks(read_accepted(SRC), read_accepted(FROZEN), pilot=False)
    rows = {}
    for name, (archived, Xc, Yc, Xt, Yt, splits) in plans.items():
        folds = []
        cache = {}
        for k, (cal, pool, ev, origin) in enumerate(splits):
            yc = Yc[cal]
            mu, sd = yc.mean(0), np.maximum(yc.std(0), 1e-9)
            pred, info = fit_di_vopt_ridge(
                Xc[cal], (yc - mu) / sd, Xt[pool], ops_bank="phys18",
                allow_target_center=True, target_center_protection="response",
                return_artifacts=False, _cal_cache=cache,
            )
            yh = pred(Xt[ev])
            rmsep = float(np.sqrt(np.mean((yh - (Yt[ev] - mu) / sd) ** 2)))
            ref = archived["repeats"][k]
            folds.append({"fold": k, **origin, "rmsep": rmsep, "v2_rmsep": ref["v2"],
                          "selected": info["chosen"], "tc": info["target_centered"],
                          "v2_tc": ref["vopt_details"]["v2"]["tc"],
                          "lg": info["log_gamma"], "eta": info["eta"]})
        ratio = float(np.mean([f["rmsep"] for f in folds]) / np.mean([f["v2_rmsep"] for f in folds]))
        rows[name] = {"folds": folds, "ratio": ratio, "kind": archived["kind"]}
        print(f"{name}: response/v2={ratio:.7f}", flush=True)
    drift = {n: r["ratio"] for n, r in rows.items() if r["kind"] not in IID_KINDS}
    iid = {n: r["ratio"] for n, r in rows.items() if r["kind"] in IID_KINDS}
    groups = {}
    for n, ratio in drift.items():
        groups.setdefault(SOURCE_GROUPS[n], []).append(np.log(ratio))
    if (len(drift), len(iid), len(groups)) != (25, 6, 12):
        raise ValueError("Incomplete benchmark")
    summary = {"drift": ratio_stats(list(drift.values())), "iid": ratio_stats(list(iid.values())),
               "source": ratio_stats([np.exp(np.mean(g)) for g in groups.values()]),
               "worst_drift": max(drift, key=drift.get), "worst_iid": max(iid, key=iid.get)}
    publish(args.output, {"baseline": "archived T3 Phys18 + PCA-gated TC",
                          "protocol": "frozen T3, reused validation; task tie tolerance 0.5%",
                          "tasks": rows, "summary": summary})
    print(summary)


if __name__ == "__main__":
    main()
