"""Reused-data test of Wheat DON transfer with sample-disjoint adaptation."""
from __future__ import annotations

import hashlib
from pathlib import Path

# The historical runner sets BLAS thread limits before importing NumPy.
from _audit.run_prospective_blind_2026_12_02 import ROOT, _eval_fold, _load_xlsx_wheat_don
from _audit.wf20261201_03_risk_ablation_full import publish
import numpy as np


DATA = ROOT / "data_ext" / "prospective_2026_12_02" / "z20931697_wheat_don"
OUTPUT = ROOT / "_audit" / "res_wf20261202_wheat_disjoint.json"
SEED = 20261202
METHODS = ("grid8", "di_pls", "coral_full", "v1", "v2", "v2_resp")


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    intact_file, milled_file = DATA / "nirs_intact.xlsx", DATA / "nirs_milled.xlsx"
    ids_i, countries_i, intact, y_i = _load_xlsx_wheat_don(intact_file)
    ids_m, countries_m, milled, y_m = _load_xlsx_wheat_don(milled_file)
    if len(set(ids_i)) != len(ids_i) or len(set(ids_m)) != len(ids_m):
        raise ValueError("Sample_ID is not unique within a presentation form")
    index_m = {sample: i for i, sample in enumerate(ids_m)}
    rows_i = [i for i, sample in enumerate(ids_i) if sample in index_m]
    rows_m = [index_m[ids_i[i]] for i in rows_i]
    if not np.array_equal(countries_i[rows_i], countries_m[rows_m]):
        raise ValueError("Paired Sample_ID values have mismatched countries")
    ids, y = ids_i[rows_i], y_i[rows_i]
    X_i, X_m = intact[rows_i], milled[rows_m]
    perm = np.random.default_rng(SEED).permutation(len(ids))
    eval_folds = np.array_split(perm, 5)
    if len(ids) != 408 or len(np.unique(np.concatenate(eval_folds))) != len(ids):
        raise ValueError("Unexpected common Wheat DON sample set")
    tasks = {}
    for name, source, target in (("P1_milled_to_intact", X_m, X_i),
                                 ("P2_intact_to_milled", X_i, X_m)):
        records = []
        for k, ev in enumerate(eval_folds):
            remain = np.setdiff1d(perm, ev)
            order = np.random.default_rng(SEED + k).permutation(remain)
            split = len(order) // 2
            pool, cal = order[:split], order[split:]
            paired = cal[:split]
            id_sets = [set(ids[idx]) for idx in (cal, pool, ev, paired)]
            if (id_sets[0] & id_sets[1] or id_sets[0] & id_sets[2] or id_sets[1] & id_sets[2]
                    or not id_sets[3] <= id_sets[0] or len(paired) != len(pool)):
                raise ValueError("Wheat DON sample assignment failed the identity checks")
            records.append({
                "fold": k, "cal_ids": ids[cal].tolist(), "disjoint_pool_ids": ids[pool].tolist(),
                "paired_pool_ids": ids[paired].tolist(), "eval_ids": ids[ev].tolist(),
                "disjoint": _eval_fold(source[cal], y[cal], target[pool], target[ev], y[ev]),
                "paired": _eval_fold(source[cal], y[cal], target[paired], target[ev], y[ev]),
            })
            if records[-1]["disjoint"]["grid8"] != records[-1]["paired"]["grid8"]:
                raise ValueError("The source-only baseline changed between pool protocols")
            print(name, k, "disjoint v2", records[-1]["disjoint"]["v2"], flush=True)
        tasks[name] = {
            "folds": records,
            "means": {arm: {method: float(np.mean([r[arm][method] for r in records]))
                            for method in METHODS} for arm in ("disjoint", "paired")},
        }
    inputs = (intact_file, milled_file, Path(__file__).resolve(),
              ROOT / "_audit" / "run_prospective_blind_2026_12_02.py",
              ROOT / "chemdl" / "unified_pipeline.py")
    publish(OUTPUT, {
        "scope": "post-unblinding sensitivity; same source/eval and same pool size within each contrast",
        "response": "intact-workbook log1p(Total DON), as in the first evaluation",
        "seed": SEED, "n_physical_samples": len(ids),
        "input_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in inputs},
        "tasks": tasks,
    })
    for name, task in tasks.items():
        print(name, task["means"])


if __name__ == "__main__":
    main()
