"""Strictly Frozen External Blind Stress Test Across 16 Small / Medium / Large Tasks.

Zero tuning, zero leakage, zero overlap with the 15 tasks in
`_audit/bench_routeC_unified_2026_11_27.py`:
  - 5 SMALL  (N <= 250):  S1..S5
  - 5 MEDIUM (N 500-1250): M1..M5
  - 6 LARGE  (N 1900-11362): L1..L6
  Comprising 12 cross-instrument / temporal / cow / concept shift tasks + 4 i.i.d. controls.

Output: _audit/res_routeC_blind_sml_2026_11_28.json
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from _audit._deploy_holdout_loaders import load_deploy_holdout_tasks
from _audit._round3_unseen_loaders import load_round3_unseen_tasks
from chemdl.diffprep_phys import DEFAULT_LG_GRID, fit_mk_phys5p_ridge, fit_vopt_grid8_ridge
from chemdl.prep_grid import fit_prep_grid
from chemdl.transfer import fit_dipls, rmsep, select_kennard_stone
from chemdl.unified_pipeline import (
    _build_phys10_ops,
    fit_aug_ridge_baseline,
    fit_coral_ridge,
    fit_di_vopt_ridge,
    fit_sbc_baseline,
    fit_stage3_active_refiner,
    select_vopt_active_samples,
)


def _p2d(y) -> np.ndarray:
    a = np.asarray(y, dtype=np.float64)
    return a[:, None] if a.ndim == 1 else a


def _row_hashes(X: np.ndarray) -> set[str]:
    Xa = np.ascontiguousarray(X, dtype=np.float64)
    return {hashlib.sha256(row.tobytes()).hexdigest() for row in Xa}


def _summarize_pair(a_vals: list[float], b_vals: list[float]) -> dict:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    a, b = a[ok], b[ok]
    if len(a) == 0:
        return {"n": 0, "W": 0, "T": 0, "L": 0, "geom_ratio": float("nan"), "median_pct": float("nan"), "wilcoxon_p": 1.0}
    ratios = a / np.maximum(b, 1e-12)
    wins = int(np.sum(ratios < 0.995))
    losses = int(np.sum(ratios > 1.005))
    ties = int(len(ratios) - wins - losses)
    p_val = float(wilcoxon(np.log(ratios)).pvalue) if np.any(np.abs(np.log(ratios)) > 1e-12) else 1.0
    return {
        "n": int(len(a)),
        "W": wins,
        "T": ties,
        "L": losses,
        "geom_ratio": round(float(np.exp(np.mean(np.log(ratios)))), 4),
        "median_pct": round(float(np.median((ratios - 1.0) * 100.0)), 2),
        "wilcoxon_p": float(p_val),
    }


def _load_craw_intersect_inst(
    cal_path: Path, test_path: Path, target_col: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    d1 = pd.read_csv(cal_path)
    d2 = pd.read_csv(test_path)
    c1 = {float(c): c for c in d1.columns if str(c).replace(".", "", 1).replace("-", "", 1).isdigit()}
    c2 = {float(c): c for c in d2.columns if str(c).replace(".", "", 1).replace("-","", 1).isdigit()}
    wls = sorted(set(c1) & set(c2))
    X1 = d1[[c1[w] for w in wls]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    y1 = pd.to_numeric(d1[target_col], errors="coerce").to_numpy(dtype=np.float64)
    ok1 = np.isfinite(X1).all(1) & np.isfinite(y1)
    X1, y1 = X1[ok1], y1[ok1]

    X2 = d2[[c2[w] for w in wls]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    y2 = pd.to_numeric(d2[target_col], errors="coerce").to_numpy(dtype=np.float64)
    ok2 = np.isfinite(X2).all(1) & np.isfinite(y2)
    X2, y2 = X2[ok2], y2[ok2]

    h1 = _row_hashes(X1)
    keep2 = np.array([hashlib.sha256(np.ascontiguousarray(r, dtype=np.float64).tobytes()).hexdigest() not in h1 for r in X2], dtype=bool)
    return X1, _p2d(y1), X2[keep2], _p2d(y2[keep2])


def _load_craw_year(csv_path: Path, target_col: str, cut_year: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    spec_cols = sorted(
        [c for c in df.columns if str(c).replace(".", "", 1).replace("-", "", 1).isdigit()],
        key=lambda c: float(c),
    )
    X = df[spec_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    y = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=np.float64)
    yr = pd.to_numeric(df["Year"], errors="coerce").to_numpy(dtype=np.float64)
    ok = np.isfinite(X).all(1) & np.isfinite(y) & np.isfinite(yr)
    X, y, yr = X[ok], y[ok], yr[ok].astype(np.int64)
    m_cal = yr <= cut_year
    return X[m_cal], _p2d(y[m_cal]), X[~m_cal], _p2d(y[~m_cal])


def _load_milk_crosscow_tasks(root: Path, *, require_groups: bool = False):
    """Return M4/M5 task tuples and their row-aligned target Cow_ID vectors."""
    dfm = pd.read_csv(root / "data_ext" / "industrial" / "milk_transmittance_zenodo8263430.csv")
    t_cols = [f"Trans_Tot_{i}" for i in range(1, 257)]
    X_milk = -np.log10(np.clip(dfm[t_cols].to_numpy(dtype=np.float64), 1e-5, None))
    cows_all = dfm["Cow_ID"].astype(str).to_numpy()
    tasks = []
    for tname, tcol in (("M4_Milk_Fat_CrossCow", "Fat"), ("M5_Milk_Prot_CrossCow", "Prot")):
        ym = pd.to_numeric(dfm[tcol], errors="coerce").to_numpy(dtype=np.float64)
        ok = np.isfinite(X_milk).all(1) & np.isfinite(ym)
        if require_groups and dfm.loc[ok, "Cow_ID"].isna().any():
            raise ValueError(f"{tname}: missing Cow_ID in cleaned rows")
        Xm_ok, ym_ok, gc_ok = X_milk[ok], ym[ok], cows_all[ok]
        uniq_c = np.unique(gc_ok)
        perm_c = np.random.default_rng(20261124).permutation(uniq_c)
        cal_cows = set(perm_c[: int(0.7 * len(uniq_c))].tolist())
        m_cal = np.array([c in cal_cows for c in gc_ok], dtype=bool)
        assert len(set(gc_ok[m_cal].tolist()) & set(gc_ok[~m_cal].tolist())) == 0
        task = (tname, "medium", "shift_cow", Xm_ok[m_cal], _p2d(ym_ok[m_cal]), Xm_ok[~m_cal], _p2d(ym_ok[~m_cal]))
        tasks.append((task, gc_ok[~m_cal]))
    return tasks



def _load_all_16_tasks() -> list[tuple[str, str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    ct = ROOT / "data_ext" / "ct_bench"
    craw = ROOT / "data_ext" / "industrial" / "craw"
    dp = {x["task_id"]: x for x in load_deploy_holdout_tasks(ROOT)}
    r3 = {x["task_id"]: x for x in load_round3_unseen_tasks(ROOT)}

    tasks = []

    # --- SMALL (5 tasks) ---
    idrc = np.load(ct / "idrc2016_wheat_parsed.npz", allow_pickle=True)
    perm_idrc = np.random.default_rng(20261128).permutation(len(idrc["y"]))
    c_i, t_i = perm_idrc[:124], perm_idrc[124:]
    tasks.append(("S1_IDRC16_Wheat_A_to_B", "small", "shift_inst",
                  np.asarray(idrc["X_A"][c_i], float), _p2d(idrc["y"][c_i]),
                  np.asarray(idrc["X_B"][t_i], float), _p2d(idrc["y"][t_i])))
    tasks.append(("S2_IDRC16_Wheat_A_to_C", "small", "shift_inst",
                  np.asarray(idrc["X_A"][c_i], float), _p2d(idrc["y"][c_i]),
                  np.asarray(idrc["X_C"][t_i], float), _p2d(idrc["y"][t_i])))

    t_s3 = r3["R3_TreeNSC_Woody__Sugars"]
    tasks.append(("S3_TreeNSC_Sugars", "small", "iid_ext", t_s3["X_cal"], _p2d(t_s3["y_cal"]), t_s3["X_test"], _p2d(t_s3["y_test"])))

    t_s4 = r3["R3_IFPEN_Hydrocarbon__Density"]
    tasks.append(("S4_IFPEN_Hydrocarbon", "small", "iid_ext", t_s4["X_cal"], _p2d(t_s4["y_cal"]), t_s4["X_test"], _p2d(t_s4["y_test"])))

    t_s5 = dp["Deploy_Wheat_A3_Official__Protein"]
    tasks.append(("S5_Wheat_A3_LowN", "small", "iid_ext", t_s5["X_cal"], _p2d(t_s5["y_cal"]), t_s5["X_test"], _p2d(t_s5["y_test"])))

    # --- MEDIUM (5 tasks) ---
    neo = np.load(ct / "neospectra_blind_holdout_parsed.npz", allow_pickle=True)
    p_n14 = np.random.default_rng(20261129).permutation(len(neo["NEO1_NEO4_Y"]))
    c14, t14 = p_n14[:260], p_n14[260:]
    tasks.append(("M1_NeoSpectra_NEO1_to_NEO4", "medium", "shift_inst",
                  np.asarray(neo["NEO1_NEO4_Xs"][c14], float), _p2d(neo["NEO1_NEO4_Y"][c14]),
                  np.asarray(neo["NEO1_NEO4_Xt"][t14], float), _p2d(neo["NEO1_NEO4_Y"][t14])))

    p_n56 = np.random.default_rng(20261130).permutation(len(neo["NEO5_NEO6_Y"]))
    c56, t56 = p_n56[:549], p_n56[549:]
    tasks.append(("M2_NeoSpectra_NEO5_to_NEO6", "medium", "shift_inst",
                  np.asarray(neo["NEO5_NEO6_Xs"][c56], float), _p2d(neo["NEO5_NEO6_Y"][c56]),
                  np.asarray(neo["NEO5_NEO6_Xt"][t56], float), _p2d(neo["NEO5_NEO6_Y"][t56])))

    Xc_m3, yc_m3, Xt_m3, yt_m3 = _load_craw_year(craw / "Protein" / "Maize_sensAIfood_Protein_549_NIRS5000_CRAW.csv", "Protein", 2006)
    tasks.append(("M3_CRAW_Maize_Prot_Temp", "medium", "shift_year", Xc_m3, yc_m3, Xt_m3, yt_m3))

    tasks.extend(task for task, _ in _load_milk_crosscow_tasks(ROOT))

    # --- LARGE (6 tasks) ---
    t_l1 = r3["R3_AustrianSoil_Pre21toPost21__pH_CaCl2"]
    tasks.append(("L1_AustrianSoil_pH_Temp", "large", "shift_year", t_l1["X_cal"], _p2d(t_l1["y_cal"]), t_l1["X_test"], _p2d(t_l1["y_test"])))

    Xc_l2, yc_l2, Xt_l2, yt_l2 = _load_craw_year(craw / "Moisture" / "Wheat_sensAIfood_Moist_3305_NIRS5000_CRAW.csv", "Moisture", 2012)
    tasks.append(("L2_CRAW_Wheat_Moist_Temp", "large", "shift_year", Xc_l2, yc_l2, Xt_l2, yt_l2))

    Xc_l3, yc_l3, Xt_l3, yt_l3 = _load_craw_intersect_inst(
        craw / "Protein" / "Wheat_sensAIfood_Protein_5046_NIRS5000_CRAW.csv",
        craw / "Protein" / "Wheat_sensAIfood_Protein_500_XDS_CRAW.csv",
        "Protein",
    )
    tasks.append(("L3_CRAW_Wheat_5000_to_XDS", "large", "shift_inst", Xc_l3, yc_l3, Xt_l3, yt_l3))

    mel = sio.loadmat(ct / "Melamine_Dataset.mat", squeeze_me=True, struct_as_record=False)["Melamine_Dataset"]
    tasks.append(("L4_Melamine_R562_to_R861", "large", "shift_concept",
                  np.asarray(mel.R562.X1, float), _p2d(mel.R562.Y),
                  np.asarray(mel.R861.X1, float), _p2d(mel.R861.Y)))

    mg = sio.loadmat(ct / "mango.mat")
    tasks.append(("L5_Mango_Cal_to_Test1", "large", "shift_year",
                  np.asarray(mg["SP_cal"], float), _p2d(mg["DM_cal"]),
                  np.asarray(mg["SP_test1"], float), _p2d(mg["DM_test1"])))

    t_l6 = dp["Deploy_OSSL_Holdout__Mg_ext"]
    tasks.append(("L6_OSSL_Mg_ext_iid", "large", "iid_ext", t_l6["X_cal"], _p2d(t_l6["y_cal"]), t_l6["X_test"], _p2d(t_l6["y_test"])))

    # Strict integrity assertions on all 16 tasks
    for name, tier, kind, Xc, yc, Xt, yt in tasks:
        assert np.isfinite(Xc).all() and np.isfinite(yc).all(), f"{name}: non-finite cal"
        assert np.isfinite(Xt).all() and np.isfinite(yt).all(), f"{name}: non-finite test"
        assert Xc.shape[1] == Xt.shape[1], f"{name}: L mismatch"
        assert len(Xt) >= 30, f"{name}: small test {len(Xt)}"
        ov = len(_row_hashes(Xc) & _row_hashes(Xt))
        assert ov == 0, f"{name}: cal/test hash overlap = {ov}"

    return tasks


def main() -> None:
    t0 = time.perf_counter()
    lg_grid = DEFAULT_LG_GRID
    tasks = _load_all_16_tasks()

    method_keys = [
        "grid8_cal", "mk5p_cal",
        "di_pls", "coral_ridge", "vopt_g8", "di_vopt_phys10",
        "ks_sbc_k5", "ks_augridge_k5", "rand_stage3_k5", "stage3_unified_k5",
        "ks_sbc_k10", "ks_augridge_k10", "rand_stage3_k10", "stage3_unified_k10",
    ]
    n_splits = 5
    out_tasks = {}

    print("=== ROUTE C STRICTLY FROZEN BLIND VERIFICATION (16 NEW S/M/L TASKS, ZERO LEAKAGE) ===", flush=True)
    hdr = (
        f"{'Task':26s} {'Tier':6s} {'Ncal->Ntst':12s} | {'G8':>6s} {'MK5P':>6s} | "
        f"{'diPLS':>6s} {'CORAL':>6s} {'DIVopt':>6s} | {'S3_K5':>6s} {'S3_K10':>6s} {'KS_SBC10':>8s} | {'t_S2':>5s}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    for ti, (name, tier, kind, Xc, yc, Xt, yt) in enumerate(tasks):
        mu = yc.mean(axis=0, keepdims=True)
        sd = np.clip(yc.std(axis=0, keepdims=True), 1e-9, None)
        ycn, ytn = (yc - mu) / sd, (yt - mu) / sd

        t_g8 = time.perf_counter()
        pg8, g8_chosen, _ = fit_prep_grid(Xc, ycn, grid="grid8", lg_grid=lg_grid)
        sec_grid8 = time.perf_counter() - t_g8

        t_mk = time.perf_counter()
        pmk, _ = fit_mk_phys5p_ridge(Xc, ycn, lg_grid=lg_grid, steps=45, seed=0)
        sec_mk5p = time.perf_counter() - t_mk

        g8_op_fn = _build_phys10_ops(Xc)[g8_chosen]

        scores = {k: [] for k in method_keys}
        s2_choices = []
        s3_branches_k5 = Counter()
        s3_branches_k10 = Counter()
        baseline_errors = []
        cal_cache: dict = {}
        sec_s2_list, sec_s3_k10_list = [], []

        n_t = len(Xt)
        for sp in range(n_splits):
            rng_split = np.random.default_rng(20261128 + ti * 100 + sp)
            rng_rand = np.random.default_rng(777000 + ti * 100 + sp)
            perm = rng_split.permutation(n_t)
            n_pool = max(20, n_t // 2)
            pool_idx, eval_idx = perm[:n_pool], perm[n_pool:]
            Xp, yp = Xt[pool_idx], ytn[pool_idx]
            Xe, ye = Xt[eval_idx], ytn[eval_idx]

            scores["grid8_cal"].append(float(rmsep(pg8(Xe), ye)))
            scores["mk5p_cal"].append(float(rmsep(pmk(Xe), ye)))

            try:
                p_dipls = fit_dipls(g8_op_fn(Xc), ycn, g8_op_fn(Xp), ncomp=8, gamma=1.0)
                v_dp = float(rmsep(p_dipls(g8_op_fn(Xe)), ye))
                scores["di_pls"].append(v_dp if np.isfinite(v_dp) else float("nan"))
            except Exception as exc:
                baseline_errors.append(f"di_pls_sp{sp}:{exc}")
                scores["di_pls"].append(float("nan"))

            try:
                p_coral, _ = fit_coral_ridge(Xc, ycn, Xp, lg_grid=lg_grid)
                v_co = float(rmsep(p_coral(Xe), ye))
                scores["coral_ridge"].append(v_co if np.isfinite(v_co) else float("nan"))
            except Exception as exc:
                baseline_errors.append(f"coral_sp{sp}:{exc}")
                scores["coral_ridge"].append(float("nan"))

            p_vg8, _ = fit_vopt_grid8_ridge(Xc, ycn, Xp, lg_grid=lg_grid)
            scores["vopt_g8"].append(float(rmsep(p_vg8(Xe), ye)))

            t_s2 = time.perf_counter()
            p_s2, inf_s2 = fit_di_vopt_ridge(
                Xc, ycn, Xp, lg_grid=lg_grid, return_artifacts=True, _cal_cache=cal_cache
            )
            sec_s2_list.append(time.perf_counter() - t_s2)
            scores["di_vopt_phys10"].append(float(rmsep(p_s2(Xe), ye)))
            s2_choices.append((inf_s2["chosen"], float(inf_s2["eta"])))

            art = inf_s2["artifacts"]
            Zp_prep = art["transform_fn"](Xp)
            Zc_prep = art["Z_cal_prep"]
            v_vec = art["v_tgt_per_sample"]
            yhp = p_s2(Xp)

            for K, tag in ((5, "k5"), (10, "k10")):
                sel_ks = select_kennard_stone(g8_op_fn(Xp), K)
                p_sbc = fit_sbc_baseline(pg8, Xp[sel_ks], yp[sel_ks])
                scores["ks_sbc_" + tag].append(float(rmsep(p_sbc(Xe), ye)))

                p_aug = fit_aug_ridge_baseline(Xc, ycn, Xp[sel_ks], yp[sel_ks], lg_grid=lg_grid)
                scores["ks_augridge_" + tag].append(float(rmsep(p_aug(Xe), ye)))

                sel_rand = rng_rand.choice(len(Xp), size=K, replace=False)
                p_r3, _ = fit_stage3_active_refiner(
                    Xc, ycn, Xp, sel_rand, yp[sel_rand], p_s2, inf_s2, grid8_pred=pg8
                )
                scores["rand_stage3_" + tag].append(float(rmsep(p_r3(Xe), ye)))

                t_s3 = time.perf_counter()
                sel_act, _ = select_vopt_active_samples(
                    Zc_prep, Zp_prep, v_vec, K,
                    yhat_pool=yhp, V_r=art.get("V_r"), mu_c=art.get("zm"),
                )
                p_s3, inf_s3 = fit_stage3_active_refiner(
                    Xc, ycn, Xp, sel_act, yp[sel_act], p_s2, inf_s2, grid8_pred=pg8
                )
                if tag == "k10":
                    sec_s3_k10_list.append(time.perf_counter() - t_s3)
                scores["stage3_unified_" + tag].append(float(rmsep(p_s3(Xe), ye)))
                if tag == "k5":
                    s3_branches_k5[inf_s3["chosen_branch"]] += 1
                else:
                    s3_branches_k10[inf_s3["chosen_branch"]] += 1

        means = {k: round(float(np.nanmean(scores[k])), 4) for k in method_keys}
        out_tasks[name] = {
            "tier": tier,
            "kind": kind,
            "n_cal": int(len(Xc)),
            "n_test": int(len(Xt)),
            "L": int(Xc.shape[1]),
            "M": int(yc.shape[1]),
            "cal_test_hash_overlap": 0,
            "means": means,
            "timings_sec": {
                "grid8": round(sec_grid8, 3),
                "mk5p": round(sec_mk5p, 3),
                "s2_first": round(sec_s2_list[0], 3),
                "s2_cached_mean": round(float(np.mean(sec_s2_list[1:])), 3),
                "s3_k10_mean": round(float(np.mean(sec_s3_k10_list)), 3),
            },
            "s2_chosen": dict(Counter(c[0] for c in s2_choices)),
            "s2_eta_nonzero": int(sum(1 for _, e in s2_choices if e > 0)),
            "s3_k5_branches": dict(s3_branches_k5),
            "s3_k10_branches": dict(s3_branches_k10),
            "baseline_errors": baseline_errors,
        }
        print(
            f"{name:26s} {tier:6s} {len(Xc):4d}->{len(Xt):4d}   | "
            f"{means['grid8_cal']:6.3f} {means['mk5p_cal']:6.3f} | "
            f"{means['di_pls']:6.3f} {means['coral_ridge']:6.3f} {means['di_vopt_phys10']:6.3f} | "
            f"{means['stage3_unified_k5']:6.3f} {means['stage3_unified_k10']:6.3f} {means['ks_sbc_k10']:8.3f} | "
            f"{sec_s2_list[0]:4.2f}s",
            flush=True,
        )

    shift_names = [k for k, v in out_tasks.items() if v["kind"] != "iid_ext"]
    iid_names = [k for k, v in out_tasks.items() if v["kind"] == "iid_ext"]

    def _collect(names: list[str], mk: str) -> list[float]:
        return [out_tasks[n]["means"][mk] for n in names]

    summary_shift12 = {
        "mk5p_vs_grid8": _summarize_pair(_collect(shift_names, "mk5p_cal"), _collect(shift_names, "grid8_cal")),
        "divopt_vs_grid8": _summarize_pair(_collect(shift_names, "di_vopt_phys10"), _collect(shift_names, "grid8_cal")),
        "divopt_vs_vopt_g8": _summarize_pair(_collect(shift_names, "di_vopt_phys10"), _collect(shift_names, "vopt_g8")),
        "divopt_vs_dipls": _summarize_pair(_collect(shift_names, "di_vopt_phys10"), _collect(shift_names, "di_pls")),
        "divopt_vs_coral": _summarize_pair(_collect(shift_names, "di_vopt_phys10"), _collect(shift_names, "coral_ridge")),
        "s3k5_vs_grid8": _summarize_pair(_collect(shift_names, "stage3_unified_k5"), _collect(shift_names, "grid8_cal")),
        "s3k5_vs_kssbc5": _summarize_pair(_collect(shift_names, "stage3_unified_k5"), _collect(shift_names, "ks_sbc_k5")),
        "s3k5_vs_ksaug5": _summarize_pair(_collect(shift_names, "stage3_unified_k5"), _collect(shift_names, "ks_augridge_k5")),
        "s3k5_vs_rand5": _summarize_pair(_collect(shift_names, "stage3_unified_k5"), _collect(shift_names, "rand_stage3_k5")),
        "s3k10_vs_grid8": _summarize_pair(_collect(shift_names, "stage3_unified_k10"), _collect(shift_names, "grid8_cal")),
        "s3k10_vs_divopt": _summarize_pair(_collect(shift_names, "stage3_unified_k10"), _collect(shift_names, "di_vopt_phys10")),
        "s3k10_vs_kssbc10": _summarize_pair(_collect(shift_names, "stage3_unified_k10"), _collect(shift_names, "ks_sbc_k10")),
        "s3k10_vs_ksaug10": _summarize_pair(_collect(shift_names, "stage3_unified_k10"), _collect(shift_names, "ks_augridge_k10")),
        "s3k10_vs_rand10": _summarize_pair(_collect(shift_names, "stage3_unified_k10"), _collect(shift_names, "rand_stage3_k10")),
    }

    summary_by_tier = {}
    for tr in ("small", "medium", "large"):
        tr_shift = [n for n in shift_names if out_tasks[n]["tier"] == tr]
        summary_by_tier[tr] = {
            "n_shift": len(tr_shift),
            "divopt_vs_grid8": _summarize_pair(_collect(tr_shift, "di_vopt_phys10"), _collect(tr_shift, "grid8_cal")),
            "s3k5_vs_grid8": _summarize_pair(_collect(tr_shift, "stage3_unified_k5"), _collect(tr_shift, "grid8_cal")),
            "s3k10_vs_grid8": _summarize_pair(_collect(tr_shift, "stage3_unified_k10"), _collect(tr_shift, "grid8_cal")),
        }

    summary_iid4 = {}
    for mk in ("mk5p_cal", "di_pls", "coral_ridge", "di_vopt_phys10", "ks_sbc_k5", "stage3_unified_k5", "ks_sbc_k10", "stage3_unified_k10"):
        pcts = [
            round((out_tasks[n]["means"][mk] / out_tasks[n]["means"]["grid8_cal"] - 1.0) * 100.0, 2)
            for n in iid_names
            if np.isfinite(out_tasks[n]["means"][mk])
        ]
        summary_iid4[mk] = {"per_task_pct": dict(zip(iid_names, pcts)), "worst_pct": max(pcts) if pcts else None}

    out = {
        "n_tasks": len(out_tasks),
        "n_shift": len(shift_names),
        "n_iid": len(iid_names),
        "n_splits": n_splits,
        "tasks": out_tasks,
        "summary_shift12": summary_shift12,
        "summary_by_tier": summary_by_tier,
        "summary_iid4": summary_iid4,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = ROOT / "_audit" / "res_routeC_blind_sml_2026_11_28.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== SUMMARY ACROSS 12 NEW SHIFT TASKS ===", flush=True)
    for k, v in summary_shift12.items():
        print(f"  {k:20s}: {v['W']}W/{v['T']}T/{v['L']}L | geom={v['geom_ratio']:.4f} ({v['median_pct']:+.2f}%) | p={v['wilcoxon_p']:.5f}")
    print("\n=== IID SAFETY (4 NEW IID CONTROLS, worst % vs Grid8) ===", flush=True)
    for k, v in summary_iid4.items():
        print(f"  {k:20s}: worst={v['worst_pct']}% | {v['per_task_pct']}")
    print(f"Elapsed: {out['elapsed_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
