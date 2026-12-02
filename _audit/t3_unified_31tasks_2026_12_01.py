"""T3: Unified 31-task + physical-split Corn benchmark with sig2=source_mse ablation.

Follows Codex WF-20261130-08-decision.md:
- Single unified runner on frozen splits:
  1) 31 tasks (15 original + 16 S/M/L blind, unified 5-repeat split protocol)
  2) Corn physical-sample-independent 5-fold (m5->mp5, m5->mp6, frozen_folds)
- Methods:
  grid8, di_pls, coral,
  v1 (Phys10, TC=False, margin=0.98, sig2_mode='loo_norm'),
  v1_m100 (Phys10, TC=False, margin=1.00, sig2_mode='loo_norm'),
  v1_srcmse (Phys10, TC=False, margin=0.98, sig2_mode='source_mse'),
  v2 (Phys18, TC=True, margin=0.98, sig2_mode='loo_norm')
- Saves per-fold RMSEP, chosen operator, eta, log_gamma, cal_loo_mse, var_tgt, var_cal, sig2, tc.
- Reports task-level AND source-grouped equal-weight comparisons, 6 i.i.d. worst degradation,
  and Corn physical-split separately.

Output: _audit/res_t3_unified_31tasks_2026_12_01.json
Use --target-split cow-disjoint-v1 to evaluate M4/M5 on target cows held
out of the adaptation pool. This writes res_t3_milk_cow_disjoint_v1.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from pandas import isna
import scipy.io as sio
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chemdl.diffprep_phys import DEFAULT_LG_GRID  # noqa: E402
from chemdl.prep_grid import fit_prep_grid  # noqa: E402
from chemdl.transfer import fit_dipls, rmsep  # noqa: E402
from chemdl.unified_pipeline import _build_phys10_ops, fit_coral_ridge, fit_di_vopt_ridge  # noqa: E402


SOURCE_GROUPS = {
    "Corn_m5_to_mp5": "Corn",
    "Corn_m5_to_mp6": "Corn",
    "Tablets_X1_to_X2": "Tablets",
    "CRAW_Wheat_Moist": "CRAW_Wheat",
    "CRAW_Wheat_Prot": "CRAW_Wheat",
    "PeaForage_CP": "PeaForage",
    "PeaForage_ADF": "PeaForage",
    "PeaForage_NDF": "PeaForage",
    "AustrianSoil_SOC": "AustrianSoil",
    "AustrianSoil_TN": "AustrianSoil",
    "Melamine_R568_R862": "Melamine",
    "Wheat_A1_to_A3": "Wheat_Gu",
    "Mango_S1_to_S4": "Mango_Anderson",
    "S1_IDRC16_Wheat_A_to_B": "IDRC16",
    "S2_IDRC16_Wheat_A_to_C": "IDRC16",
    "M1_NeoSpectra_NEO1_to_NEO4": "NeoSpectra",
    "M2_NeoSpectra_NEO1_to_NEO5": "NeoSpectra",
    "M3_CRAW_Barley_Prot": "CRAW_Barley",
    "M4_CRAW_Corn_Prot": "CRAW_Corn",
    "M5_CRAW_Soy_Prot": "CRAW_Soy",
    "L1_OSSL_K_int": "OSSL",
    "L2_OSSL_Mg_int": "OSSL",
    "L3_OSSL_OC_ext_shift": "OSSL",
    "L4_Melamine_R562_to_R861": "Melamine",
    "L5_Mango_2015_to_2018": "Mango_Anderson",
}

COW_DISJOINT_PROTOCOL = "cow-disjoint-v1"
BLIND_SPLIT_SEED = 20261128
BLIND_SPLIT_SEED_STRIDE = 100
# M4 follows the five small tasks and the first three medium tasks.
FIRST_MILK_TASK_INDEX = 8


def _p2d(y):
    a = np.asarray(y, dtype=np.float64)
    return a[:, None] if a.ndim == 1 else a


def _compare(rows: list[dict], cand: str, ref: str) -> dict:
    ratios = np.array([r["means"][cand] / max(r["means"][ref], 1e-12) for r in rows], dtype=np.float64)
    log_r = np.log(ratios)
    return {
        "n": int(len(ratios)),
        "wins": int(np.sum(ratios < 0.995)),
        "ties": int(np.sum((ratios >= 0.995) & (ratios <= 1.005))),
        "losses": int(np.sum(ratios > 1.005)),
        "geom_ratio": round(float(np.exp(np.mean(log_r))), 4),
        "median_pct": round(float(np.median(ratios - 1.0) * 100.0), 2),
        "wilcoxon_p": float(wilcoxon(log_r).pvalue) if np.any(log_r != 0.0) else 1.0,
    }


def _compare_source_grouped(rows_dict: dict[str, dict], cand: str, ref: str) -> dict:
    groups: dict[str, list[float]] = {}
    for name, r in rows_dict.items():
        if name not in SOURCE_GROUPS:
            continue
        g = SOURCE_GROUPS[name]
        ratio = r["means"][cand] / max(r["means"][ref], 1e-12)
        groups.setdefault(g, []).append(float(np.log(ratio)))
    g_logs = np.array([float(np.mean(v)) for v in groups.values()], dtype=np.float64)
    g_ratios = np.exp(g_logs)
    return {
        "n_groups": int(len(g_ratios)),
        "wins": int(np.sum(g_ratios < 0.995)),
        "ties": int(np.sum((g_ratios >= 0.995) & (g_ratios <= 1.005))),
        "losses": int(np.sum(g_ratios > 1.005)),
        "geom_ratio": round(float(np.exp(np.mean(g_logs))), 4),
        "median_pct": round(float(np.median(g_ratios - 1.0) * 100.0), 2),
        "wilcoxon_p": float(wilcoxon(g_logs).pvalue) if np.any(g_logs != 0.0) else 1.0,
    }


def _eval_fold(Xc, Ycn, Xp, Xe, Yen, grid_pred, grid_fn, caches) -> dict:
    rec = {}
    rec["grid8"] = float(rmsep(grid_pred(Xe), Yen))

    p_dp = fit_dipls(grid_fn(Xc), Ycn, grid_fn(Xp), ncomp=8, gamma=1.0)
    rec["di_pls"] = float(rmsep(p_dp(grid_fn(Xe)), Yen))

    p_cor, _ = fit_coral_ridge(Xc, Ycn, Xp, lg_grid=DEFAULT_LG_GRID)
    rec["coral"] = float(rmsep(p_cor(Xe), Yen))

    configs = (
        ("v1", "phys10", False, 0.98, "loo_norm", caches[0]),
        ("v1_m100", "phys10", False, 1.00, "loo_norm", caches[0]),
        ("v1_srcmse", "phys10", False, 0.98, "source_mse", caches[0]),
        ("v2", "phys18", True, 0.98, "loo_norm", caches[1]),
    )
    rec["vopt_details"] = {}
    for tag, bank, tc, margin, s2m, cache in configs:
        pred, inf = fit_di_vopt_ridge(
            Xc, Ycn, Xp, lg_grid=DEFAULT_LG_GRID, ops_bank=bank,
            allow_target_center=tc, di_margin=margin, sig2_mode=s2m,
            return_artifacts=False, _cal_cache=cache,
        )
        rec[tag] = float(rmsep(pred(Xe), Yen))
        rec["vopt_details"][tag] = {
            "op": inf["chosen"],
            "eta": float(inf["eta"]),
            "log_gamma": float(inf["log_gamma"]),
            "cal_loo_mse": float(inf["cal_loo_rmse"] ** 2),
            "var_tgt": float(inf["var_tgt"]),
            "var_cal": float(inf["var_cal"]),
            "sig2": float(inf["sig2"]),
            "tc": bool(inf["target_centered"]),
            "risk": float(inf["vopt_risk"]),
            "iso_risk": float(inf["iso_risk"]),
        }
    return rec


def perm_sha256(perm):
    return hashlib.sha256(perm.astype("<i8").tobytes()).hexdigest()


def target_split(n_target, seed, original, *, target_groups=None):
    """Split target rows, optionally holding entire groups out of the pool."""
    if target_groups is not None:
        groups = np.asarray(target_groups, dtype=object)
        if groups.shape != (n_target,):
            raise ValueError("target_groups must contain one label per target row")
        if isna(groups).any() or any(isinstance(g, str) and not g.strip() for g in groups):
            raise ValueError("target_groups must not contain missing labels")
        unique, codes = np.unique(groups, return_inverse=True)
        if len(unique) < 2:
            raise ValueError("target_groups must contain at least two distinct groups")
        # Balance by number of groups, preserving row order within each partition.
        group_order = np.random.default_rng(seed).permutation(len(unique))
        in_pool = np.isin(codes, group_order[: len(unique) // 2])
        pool, test = np.flatnonzero(in_pool), np.flatnonzero(~in_pool)
        return pool, test, perm_sha256(np.concatenate((pool, test)))

    perm = np.random.default_rng(seed).permutation(n_target)
    cut = max(20, n_target // 2)
    if original and n_target - cut < 10:
        cut = max(15, n_target - 15)
    return perm[:cut], perm[cut:], perm_sha256(perm)


def corn_physical_split(n_samples, frozen_fold, fold):
    ev = np.asarray(frozen_fold, dtype=int)
    cal = np.setdiff1d(np.arange(n_samples), ev)
    pool = np.random.default_rng(7000 + fold).permutation(cal)[: max(15, len(cal) // 2)]
    return cal, pool, ev


def run_task(name: str, kind: str, c: np.ndarray, y: np.ndarray, t: np.ndarray, yt: np.ndarray, seed: int, original: bool, *, target_groups=None) -> dict:
    Yc2 = _p2d(y)
    Yt2 = _p2d(yt)
    mu, sd = Yc2.mean(0), np.maximum(Yc2.std(0), 1e-9)
    Ycn, Ytn = (Yc2 - mu) / sd, (Yt2 - mu) / sd

    grid_pred, g_name, _ = fit_prep_grid(c, Ycn, grid="grid8", lg_grid=DEFAULT_LG_GRID)
    grid_fn = _build_phys10_ops(c)[g_name]
    caches = [{}, {}]
    repeats = []
    for s in range(5):
        pool, test, digest = target_split(len(t), seed + s, original, target_groups=target_groups)
        fold_rec = _eval_fold(c, Ycn, t[pool], t[test], Ytn[test], grid_pred, grid_fn, caches)
        fold_rec.update({
            "seed": seed + s,
            "n_pool": int(len(pool)),
            "n_eval": int(len(test)),
            "perm_sha256": digest,
        })
        if target_groups is not None:
            groups = np.asarray(target_groups)
            fold_rec.update({
                "n_pool_groups": int(len(np.unique(groups[pool]))),
                "n_eval_groups": int(len(np.unique(groups[test]))),
            })
        repeats.append(fold_rec)

    methods = ("grid8", "di_pls", "coral", "v1", "v1_m100", "v1_srcmse", "v2")
    means = {m: float(np.mean([r[m] for r in repeats])) for m in methods}
    print(f"  {name:28s} [{kind:10s}] grid8={means['grid8']:.4f} v1={means['v1']:.4f} srcmse={means['v1_srcmse']:.4f} v2={means['v2']:.4f}", flush=True)
    return {"kind": kind, "means": means, "repeats": repeats}


def run_corn_physical() -> dict:
    with open(ROOT / "_audit" / "corn_physical_split_2026_11_30.json", "r", encoding="utf-8") as f:
        frozen_folds = json.load(f)["frozen_folds"]
    mat = sio.loadmat(ROOT / "_external" / "uctlmir" / "uctlmir" / "corn.mat")
    m5 = np.asarray(mat["m5spec"][0, 0]["data"], float)
    Y = np.asarray(mat["propvals"][0, 0]["data"], float)
    targets = {
        "Corn_phys_m5_to_mp5": np.asarray(mat["mp5spec"][0, 0]["data"], float),
        "Corn_phys_m5_to_mp6": np.asarray(mat["mp6spec"][0, 0]["data"], float),
    }
    res = {}
    for tname, Xt_all in targets.items():
        repeats = []
        for k in range(5):
            cal, pool, ev = corn_physical_split(len(Y), frozen_folds[k], k)
            Xc, Yc = m5[cal], Y[cal]
            mu, sd = Yc.mean(0), np.clip(Yc.std(0), 1e-9, None)
            Ycn, Yen = (Yc - mu) / sd, (Y[ev] - mu) / sd
            grid_pred, g_name, _ = fit_prep_grid(Xc, Ycn, grid="grid8", lg_grid=DEFAULT_LG_GRID)
            grid_fn = _build_phys10_ops(Xc)[g_name]
            fold_rec = _eval_fold(Xc, Ycn, Xt_all[pool], Xt_all[ev], Yen, grid_pred, grid_fn, [{}, {}])
            fold_rec.update({"fold": k, "n_cal": int(len(cal)), "n_pool": int(len(pool)), "n_eval": int(len(ev))})
            repeats.append(fold_rec)
        methods = ("grid8", "di_pls", "coral", "v1", "v1_m100", "v1_srcmse", "v2")
        means = {m: float(np.mean([r[m] for r in repeats])) for m in methods}
        print(f"  {tname:28s} [phys_split] grid8={means['grid8']:.4f} v1={means['v1']:.4f} srcmse={means['v1_srcmse']:.4f} v2={means['v2']:.4f}", flush=True)
        res[tname] = {"kind": "corn_phys_split", "means": means, "repeats": repeats}
    return res


def run_milk_cow_disjoint() -> None:
    from _audit.bench_routeC_blind_sml_2026_11_28 import _load_milk_crosscow_tasks

    started = time.time()
    tasks = {}
    for i, (task, target_groups) in enumerate(_load_milk_crosscow_tasks(ROOT, require_groups=True), FIRST_MILK_TASK_INDEX):
        name, _, kind, c, y, t, yt = task
        seed = BLIND_SPLIT_SEED + BLIND_SPLIT_SEED_STRIDE * i
        tasks[name] = run_task(name, kind, c, y, t, yt, seed, False, target_groups=target_groups)
    out = {
        "target_split_protocol": COW_DISJOINT_PROTOCOL,
        "target_group_column": "Cow_ID",
        "elapsed_s": round(time.time() - started, 2),
        "tasks": tasks,
    }
    path = ROOT / "_audit" / "res_t3_milk_cow_disjoint_v1.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {path} ({out['elapsed_s']}s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-split", choices=("frozen-row", COW_DISJOINT_PROTOCOL), default="frozen-row",
        help="Use the frozen 31-task protocol or the group-disjoint M4/M5 Milk benchmark",
    )
    if parser.parse_args().target_split == COW_DISJOINT_PROTOCOL:
        run_milk_cow_disjoint()
        return

    from _audit.bench_head2head_2026_11_30 import _load_15_unified_tasks
    from _audit.bench_routeC_blind_sml_2026_11_28 import _load_all_16_tasks

    t0 = time.time()
    tasks_31 = {}
    print("=== Running 15 unified tasks ===", flush=True)
    for name, kind, c, y, t, yt in _load_15_unified_tasks():
        tasks_31[name] = run_task(name, kind, c, y, t, yt, 2026, True)
    print("\n=== Running 16 S/M/L blind tasks ===", flush=True)
    for i, (name, tier, kind, c, y, t, yt) in enumerate(_load_all_16_tasks()):
        tasks_31[name] = run_task(name, kind, c, y, t, yt, BLIND_SPLIT_SEED + BLIND_SPLIT_SEED_STRIDE * i, False)
    print("\n=== Running Corn physical-sample-independent 5-fold ===", flush=True)
    corn_phys = run_corn_physical()

    shift_rows = [r for r in tasks_31.values() if r["kind"] not in ("iid_ctrl", "iid_ext")]
    shift_dict = {k: r for k, r in tasks_31.items() if r["kind"] not in ("iid_ctrl", "iid_ext")}
    iid_dict = {k: r for k, r in tasks_31.items() if r["kind"] in ("iid_ctrl", "iid_ext")}

    summary = {
        "task_level_25_shift": {
            "v1_srcmse_vs_v1": _compare(shift_rows, "v1_srcmse", "v1"),
            "v1_srcmse_vs_grid8": _compare(shift_rows, "v1_srcmse", "grid8"),
            "v2_vs_v1": _compare(shift_rows, "v2", "v1"),
            "v2_vs_grid8": _compare(shift_rows, "v2", "grid8"),
            "v1_vs_di_pls": _compare(shift_rows, "v1", "di_pls"),
            "v2_vs_di_pls": _compare(shift_rows, "v2", "di_pls"),
        },
        "source_grouped_13_sources": {
            "v1_srcmse_vs_v1": _compare_source_grouped(shift_dict, "v1_srcmse", "v1"),
            "v2_vs_v1": _compare_source_grouped(shift_dict, "v2", "v1"),
            "v2_vs_grid8": _compare_source_grouped(shift_dict, "v2", "grid8"),
        },
        "iid_6_controls_vs_grid8_pct": {
            k: {
                m: round((r["means"][m] / r["means"]["grid8"] - 1.0) * 100.0, 2)
                for m in ("di_pls", "coral", "v1", "v1_m100", "v1_srcmse", "v2")
            }
            for k, r in iid_dict.items()
        },
    }
    summary["iid_worst_deg_pct"] = {
        m: max(v[m] for v in summary["iid_6_controls_vs_grid8_pct"].values())
        for m in ("di_pls", "coral", "v1", "v1_m100", "v1_srcmse", "v2")
    }

    out = {
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "tasks_31": tasks_31,
        "corn_physical_split": corn_phys,
    }
    out_path = ROOT / "_audit" / "res_t3_unified_31tasks_2026_12_01.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\n=== Summary ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nSaved -> {out_path} ({out['elapsed_s']}s)")


if __name__ == "__main__":
    main()
