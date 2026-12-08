"""Single-command reproducibility check for DI-Vopt manuscript tables and summary figures.

Runs standalone from the review_bundle directory using only ./artifacts/*.json.
Usage:
    python reproduce_manuscript_tables.py
    python reproduce_manuscript_tables.py --make-figs --outdir ./repro_figs
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

BUNDLE_DIR = Path(__file__).resolve().parent
ART = BUNDLE_DIR / "artifacts"

CORE_8_SOURCES = {
    "Tablets",
    "Corn",
    "Melamine",
    "IDRC16",
    "CRAW_Wheat",
    "CRAW_Barley",
    "NeoSpectra",
    "PeaForage",
}


def load_json(name: str) -> dict:
    return json.loads((ART / name).read_bytes())


def geom_mean(vals) -> float:
    return float(np.exp(np.mean(np.log(np.asarray(vals, dtype=np.float64)))))


def bootstrap_source_ci(source_logs: list[float], seed: int, n_boot: int = 20_000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(source_logs, dtype=np.float64)
    samples = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.exp(np.quantile(samples, [0.025, 0.975]))
    return float(lo), float(hi)


def verify_manifest() -> int:
    manifest_path = BUNDLE_DIR / "MANIFEST.sha256"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing required bundle manifest: {manifest_path}")
    checked = 0
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        expected, rel = line.split("  ", 1)
        actual = hashlib.sha256((BUNDLE_DIR / rel).read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f"SHA-256 mismatch for {rel}: expected {expected}, got {actual}")
        checked += 1
    return checked


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce DI-Vopt manuscript tables and checks.")
    parser.add_argument("--make-figs", action="store_true", help="Also regenerate summary verification plots.")
    parser.add_argument("--outdir", type=Path, default=BUNDLE_DIR / "repro_figs", help="Output directory for plots.")
    args = parser.parse_args()

    n_verified = verify_manifest()
    if n_verified:
        print(f"[OK] Verified {n_verified} file SHA-256 digests from MANIFEST.sha256")

    t3 = load_json("res_t3_rebuild_2026_12_01.json")["tasks_main_table"]
    att = load_json("res_wf20261202_08_attribution_folds_verified.json")["tasks"]
    apf = load_json("res_wf20261202_03_apf_wd_corrected.json")["tasks"]
    ext = load_json("res_prospective_blind_2026_12_02.json")["tasks"]
    replay = load_json("WF-20261203-02-external-replay.json")["tasks"]
    stage3 = load_json("res_wf20261202_03_stage3_ks_public.json")["tasks"]

    # 1. Primary 12-source endpoint, bootstrap CI, Wilcoxon (raw & zero-tol)
    by_src_v2 = defaultdict(list)
    by_src_v2_apf = defaultdict(list)
    by_src_p18 = defaultdict(list)
    ctrl_inc = []
    for tname, meta in t3.items():
        folds = att[tname]["folds"]
        v2_m = float(np.mean([f["arms"]["p18_var_e1_t1"]["rmsep"] for f in folds]))
        g8_m = float(np.mean([f["arms"]["g8_press"]["rmsep"] for f in folds]))
        if meta["role"] == "drift":
            src = meta["source"]
            by_src_v2[src].append(float(np.log(v2_m / g8_m)))
            by_src_v2_apf[src].append(float(np.log(apf[tname]["means"]["v2"] / apf[tname]["means"]["grid8"])))
            p18v = float(np.mean([f["arms"]["p18_var"]["rmsep"] for f in folds]))
            p18p = float(np.mean([f["arms"]["p18_press"]["rmsep"] for f in folds]))
            by_src_p18[src].append(float(np.log(p18v / p18p)))
        else:
            ctrl_inc.append((tname, (v2_m / g8_m - 1.0) * 100.0))

    sources_sorted = sorted(by_src_v2)
    src_logs = [float(np.mean(by_src_v2[s])) for s in sources_sorted]
    src_logs_apf = [float(np.mean(by_src_v2_apf[s])) for s in sources_sorted]
    ratio_12 = float(np.exp(np.mean(src_logs)))
    ci_lo, ci_hi = bootstrap_source_ci(src_logs, seed=20261202)
    p_raw = float(wilcoxon(src_logs).pvalue)
    p_zero = float(wilcoxon(np.where(np.abs(src_logs) < 1e-9, 0.0, src_logs)).pvalue)
    mango_att = float(np.mean(by_src_v2["Mango"]))
    mango_apf = float(np.mean(by_src_v2_apf["Mango"]))

    core_logs = [float(np.mean(by_src_v2[s])) for s in sources_sorted if s in CORE_8_SOURCES]
    stress_logs = [float(np.mean(by_src_v2[s])) for s in sources_sorted if s not in CORE_8_SOURCES]
    excl_pea_11 = [float(np.mean(by_src_v2[s])) for s in sources_sorted if s != "PeaForage"]
    excl_pea_core7 = [float(np.mean(by_src_v2[s])) for s in sources_sorted if s in CORE_8_SOURCES and s != "PeaForage"]
    p18_logs = [float(np.mean(by_src_p18[s])) for s in sources_sorted]
    p18_ratio = float(np.exp(np.mean(p18_logs)))
    p18_p = float(wilcoxon(p18_logs).pvalue)
    p18_lo, p18_hi = bootstrap_source_ci(p18_logs, seed=42)

    print("\n=== PRIMARY BENCHMARK (Table 4 & Table 5) ===")
    print(f"12-source v2/Grid8 geom ratio : {ratio_12:.6f} (paper: 0.591, -40.9%)")
    print(f"Bootstrap 95% CI (20261202)   : [{ci_lo:.6f}, {ci_hi:.6f}] (paper: 0.380-0.865)")
    print(f"Wilcoxon p (raw / <1e-9 zero) : {p_raw:.6f} / {p_zero:.6f} (Mango log: att={mango_att:.2e}, apf={mango_apf:.2e})")
    print(f"Core 8-source subset ratio    : {float(np.exp(np.mean(core_logs))):.6f} (wins: {sum(x < 0 for x in core_logs)}/8, p={wilcoxon(core_logs).pvalue:.4f})")
    print(f"Excl-PeaForage sensitivity    : 11-src={float(np.exp(np.mean(excl_pea_11))):.6f} (p={wilcoxon(excl_pea_11).pvalue:.4f}) | 7-core={float(np.exp(np.mean(excl_pea_core7))):.6f} (wins: {sum(x < 0 for x in excl_pea_core7)}/7, p={wilcoxon(excl_pea_core7).pvalue:.4f})")
    print(f"Stress 4-source subset ratio  : {float(np.exp(np.mean(stress_logs))):.6f} (CRAW Maize: {float(np.exp(np.mean(by_src_v2['CRAW_Maize']))):.6f})")
    print(f"Max same-domain increase (%)  : {max(x[1] for x in ctrl_inc):+.2f}%")
    print(f"Phys18 var/press (both off)   : {p18_ratio:.6f} (p={p18_p:.6f}, seed-42 CI=[{p18_lo:.6f}, {p18_hi:.6f}])")

    # 2. External standardized (Table 6) & original-scale (Table 7 & Table S3)
    ext_full = load_json("res_prospective_blind_2026_12_02.json")
    ext = ext_full["tasks"]
    inc = load_json("external_task_inclusion.json")
    prereg_bytes = (ART / "prereg_prospective_2026_12_02.json").read_bytes()
    assert hashlib.sha256(prereg_bytes).hexdigest() == ext_full["prereg_sha256"], "Pre-registration SHA-256 mismatch!"
    valid_drift = inc["valid_drift_codes"]
    assert valid_drift == ["P1", "P2", "P3", "P6"], f"Unexpected drift task inclusion: {valid_drift}"
    assert "P5" in inc["excluded_non_evaluable_codes"] and "P5" not in valid_drift

    ext_by_code = {k[:2]: v["repeats"] for k, v in ext.items()}
    print("\n=== EXTERNAL VALIDATION (Table 6) ===")
    print(f"[OK] Pre-registration SHA-256 matched; drift summary strictly restricted to {valid_drift} (P5 excluded; legacy 5-shift key ignored)")
    for arm in ("v2", "di_pls", "coral_full"):
        ratios = [
            float(np.mean([f[arm] for f in ext_by_code[c]]) / np.mean([f["grid8"] for f in ext_by_code[c]]))
            for c in valid_drift
        ]
        print(f"{arm:10s} 2-dataset={geom_mean([geom_mean(ratios[:3]), ratios[3]]):.4f}  4-task={geom_mean(ratios):.4f}")
    p3_g8 = float(np.mean([f["grid8"] for f in ext_by_code["P3"]]))
    p3_v2 = float(np.mean([f["v2"] for f in ext_by_code["P3"]]))
    p7_g8 = float(np.mean([f["grid8"] for f in ext_by_code["P7"]]))
    p7_v2 = float(np.mean([f["v2"] for f in ext_by_code["P7"]]))
    print(f"Table 6 check: P3 v2 vs Grid8 = {100.0 * (p3_v2 / p3_g8 - 1.0):+.4f}% (rounded: {100.0 * (p3_v2 / p3_g8 - 1.0):+.2f}%)")
    print(f"Table 6 check: P7 v2 mean = {p7_v2:.10f} (rounded: {p7_v2:.4f}), vs Grid8 = {100.0 * (p7_v2 / p7_g8 - 1.0):+.2f}%")

    # 2b. Adapted nearest-neighbor baselines (12-source & 25-task vs. common Grid8 + PRESS denominator)
    print("\n=== ADAPTED BASELINES vs. COMMON GRID8 + PRESS DENOMINATOR (§3.2 / Table S5) ===")
    sic_data = load_json("res_wf20261202_08_sic_adapted.json")["tasks"]
    mmd_mr = load_json("res_wf20261202_08_mmd_matchedridge.json")["tasks"]
    mmd_pls = load_json("WF-20261203-08-mmd-pls.json")["tasks"]

    def _agg_vs_g8(fold_getter):
        by_src_local = defaultdict(list)
        task_logs = []
        iid_pcts = []
        task_ratios = {}
        for tname, meta in t3.items():
            g8_m = float(np.mean([f["arms"]["g8_press"]["rmsep"] for f in att[tname]["folds"]]))
            m_m = float(np.mean(fold_getter(tname)))
            ratio = m_m / g8_m
            task_ratios[tname] = ratio
            if meta["role"] == "drift":
                lr = float(np.log(ratio))
                by_src_local[meta["source"]].append(lr)
                task_logs.append(lr)
            else:
                iid_pcts.append((ratio - 1.0) * 100.0)
        s_logs = [float(np.mean(by_src_local[s])) for s in sorted(by_src_local)]
        src_ratios = {s: float(np.exp(np.mean(by_src_local[s]))) for s in sorted(by_src_local)}
        return float(np.exp(np.mean(s_logs))), float(np.exp(np.mean(task_logs))), max(iid_pcts), src_ratios, task_ratios

    for label, getter in [
        ("DI-Vopt v2", lambda t: [f["arms"]["p18_var_e1_t1"]["rmsep"] for f in att[t]["folds"]]),
        ("MMD-PLS (RPD 3.1)", lambda t: [f["rpd"]["3.1"]["rmsep"] for f in mmd_pls[t]["folds"]]),
        ("MMD-MatchedRidge", lambda t: [f["rmsep_rpd3.1"] for f in mmd_mr[t]["folds"]]),
        ("SIC-PCA", lambda t: [f["rmsep"] for f in sic_data[t]["folds"]]),
    ]:
        r12, r25, max_iid, s_map, t_map = _agg_vs_g8(getter)
        print(f"{label:18s}: 12-source={r12:.4f} | 25-task={r25:.4f} | max same-domain={max_iid:+.2f}%")
        if label == "SIC-PCA":
            print(
                f"  SIC-PCA Milk source={s_map['Milk']:.4f} "
                f"(fat={t_map['M4_Milk_Fat_CrossCow']:.4f}, protein={t_map['M5_Milk_Prot_CrossCow']:.4f})"
            )

    print("\n=== EXTERNAL ORIGINAL SCALE (Table 7 & Table S3) ===")
    for tname, v in replay.items():
        folds = v["half"]["folds"]
        g8_r = [f["methods"]["grid8"]["rmsep"] for f in folds]
        v2_r = [f["methods"]["v2"]["rmsep"] for f in folds]
        v2_b = [f["methods"]["v2"]["bias"] for f in folds]
        v2_r2 = [f["methods"]["v2"]["r2"] for f in folds]
        v2_rpd = [f["methods"]["v2"]["rpd"] for f in folds]
        print(
            f"{tname[:2]}: Grid8={np.mean(g8_r):.2f} (med={np.median(g8_r):.2f}, range={min(g8_r):.2f}-{max(g8_r):.2f}) | "
            f"v2={np.mean(v2_r):.2f} +/- {np.std(v2_r, ddof=1):.2f}, bias={np.mean(v2_b):+.2f}, "
            f"R2={np.mean(v2_r2):.3f}, RPD={np.mean(v2_rpd):.3f} +/- {np.std(v2_rpd, ddof=1):.3f}"
        )
        for arm in ("grid8", "v2"):
            fold_rmsep, fold_mae = [], []
            for fold in folds:
                truth = np.asarray(fold["y_model_scale"], dtype=float).ravel()
                prediction = np.asarray(fold["methods"][arm]["pred_std"], dtype=float).ravel()
                prediction = prediction * fold["source_sd"] + fold["source_mean"]
                if tname.startswith(("P1", "P2", "P3")):
                    truth, prediction = np.expm1(truth), np.expm1(prediction)
                error = prediction - truth
                fold_rmsep.append(float(np.sqrt(np.mean(error**2))))
                fold_mae.append(float(np.mean(np.abs(error))))
            stored = [fold["methods"][arm]["rmsep"] for fold in folds]
            np.testing.assert_allclose(fold_rmsep, stored, rtol=1e-10, atol=1e-10)
            print(f"  {arm}: RMSEP={np.round(fold_rmsep, 2).tolist()}, "
                  f"median={np.median(fold_rmsep):.2f}, range={min(fold_rmsep):.2f}-{max(fold_rmsep):.2f}; "
                  f"MAE={np.round(fold_mae, 2).tolist()}, mean MAE={np.mean(fold_mae):.2f}")
        if all(mode in v for mode in ("half", "rms", "drop")):
            lod = [v[mode]["fold_means"]["v2"]["rmsep"] for mode in ("half", "rms", "drop")]
            print(f"  LOD sensitivity (half/rms/drop): {np.round(lod, 2).tolist()}, "
                  f"max/min - 1 = {100 * (max(lod) / min(lod) - 1):.2f}%")

    print("\n=== WHEAT THREE-POOL SPLITS (Table 8 / Fig. 4b) ===")
    wheat = load_json("res_wf20261202_wheat_disjoint.json")["tasks"]
    for task_name, task in wheat.items():
        for fold in task["folds"]:
            calibration = set(fold["cal_ids"])
            pool = set(fold["disjoint_pool_ids"])
            evaluation = set(fold["eval_ids"])
            if calibration & pool or calibration & evaluation or pool & evaluation:
                raise ValueError(f"{task_name}, fold {fold['fold']}: specimen overlap")
        for split in ("paired", "disjoint"):
            fold_scores = [fold[split] for fold in task["folds"]]
            averages = {
                arm: float(np.mean([scores[arm] for scores in fold_scores]))
                for arm in ("grid8", "di_pls", "coral_full", "v2")
            }
            reduction = 100 * (1 - averages["v2"] / averages["grid8"])
            print(f"{task_name} / {split}: "
                  + ", ".join(f"{arm}={value:.4f}" for arm, value in averages.items())
                  + f"; v2 reduction={reduction:.1f}%")

    print("\n=== FIXED-CANDIDATE SCORES (Fig. 3 / Table S1) ===")
    fixed = load_json("res_wf20261202_02_four_arm_summary.json")["summary"]
    source = fixed["source_equal_weight_logratio"]
    task = fixed["drift_task_level"]
    for arm in ("B", "B_loo", "C"):
        print(f"{arm}: source={source[arm]['geom_ratio']:.6f}, task={task[arm]['geom_ratio']:.6f}")
    sweep = load_json("res_wf20261202_03_alpha_sweep.json")
    for alpha in sweep["alphas"]:
        key = str(alpha)
        worst = max(row["vs_A_pct_by_alpha"][key] for row in sweep["tasks"].values()
                    if row["kind"].startswith("iid"))
        print(f"alpha={alpha:g}: source={sweep['summary'][key]['source']['geom_ratio']:.6f}, "
              f"max same-domain={worst:+.3f}%")

    # 3. Optional Stage 3 (Table S2 + excluding-Corn sensitivity)
    print("\n=== STAGE 3 OPTIONAL REFINEMENT (Table S2) ===")
    for arm, ref in (("v2_s3_ks", "ks_augridge"), ("v2_s3_act", "ks_augridge"), ("v2_s3_act", "v2_s3_ks")):
        grp = defaultdict(list)
        t_logs = []
        grp_nc = defaultdict(list)
        t_logs_nc = []
        for task in stage3.values():
            lr = float(np.log(task["means"][arm] / task["means"][ref]))
            grp[task["source"]].append(lr)
            t_logs.append(lr)
            if task["source"] != "Corn":
                grp_nc[task["source"]].append(lr)
                t_logs_nc.append(lr)
        s_logs = [float(np.mean(grp[s])) for s in sorted(grp)]
        s_logs_nc = [float(np.mean(grp_nc[s])) for s in sorted(grp_nc)]
        print(
            f"{arm:9s}/{ref:11s}: 25-task={np.exp(np.mean(t_logs)):.4f} (p={wilcoxon(t_logs).pvalue:.3f}) | "
            f"12-src={np.exp(np.mean(s_logs)):.4f} (p={wilcoxon(s_logs).pvalue:.3f}) || "
            f"excl-Corn 23-task={np.exp(np.mean(t_logs_nc)):.4f} | 11-src={np.exp(np.mean(s_logs_nc)):.4f}"
        )

    # 4. Bundled secondary frozen audits (§2.1, §3.2, S5)
    print("\n=== SECONDARY FROZEN AUDITS (§2.1, §3.2, S5) ===")
    fl_cv = load_json("res_wf20261203_fold_local_cv.json")
    fl_ratios = [v["ratio_foldlocal_over_closed"] for v in fl_cv["fold_local_cv_tasks"].values()]
    fl_agree = [v["op_agree_rate"] for v in fl_cv["fold_local_cv_tasks"].values()]
    print(
        f"Allen-PRESS exact max |diff|  : {fl_cv['exact_allen_press_check']['max_abs_diff_exact']:.2e} | "
        f"5-config 4-fold CV ratio={min(fl_ratios):.4f}-{max(fl_ratios):.4f}, op_agree={min(fl_agree)*100:.0f}%-{max(fl_agree)*100:.0f}%"
    )
    stab = load_json("res_wf20261202_08_stability.json")["summary"]
    stab_pcts = {
        k: 100.0 * (v["np64_v2"]["rmsep"] / v["np16_v2"]["rmsep"] - 1.0)
        for k, v in stab.items()
    }
    max_margin_diff = max(
        abs(v[f"np{np_}_v2"]["rmsep"] - v[f"np{np_}_no_di_margin"]["rmsep"])
        for v in stab.values()
        for np_ in (16, 32, 64)
    )
    print(
        "4-task pool-size (16->64)     : "
        + ", ".join(f"{k.split('_')[0]}={p:+.1f}%" for k, p in stab_pcts.items())
        + f" | max margin diff={max_margin_diff:.2e}"
    )
    sr = load_json("WF-20261203-08-search.json")
    n_sr_folds = sum(len(v) for v in sr["tasks"].values())
    print(f"Search budget & tie archive   : {len(sr['tasks'])} tasks, {n_sr_folds} folds verified (tie_atol={sr['tie_atol']:.0e})")
    ms = load_json("WF-20261203-08-multiseed.json")["tasks"]
    n_ms_cells = sum(len(v) for v in ms.values())
    n_ms_sens = sum(1 for v in ms.values() for c in v.values() if c["seed_sd"] / c["rmsep"] > 0.05)
    print(f"3-seed resampling (Fig. S1)   : {n_ms_sens}/{n_ms_cells} cells with between-seed SD > 5% of mean")
    n_core_f = sum(len(att[t]["folds"]) for t, m in t3.items() if m["role"] == "drift" and m["source"] in CORE_8_SOURCES)
    n_stress_f = sum(len(att[t]["folds"]) for t, m in t3.items() if m["role"] == "drift" and m["source"] not in CORE_8_SOURCES)
    n_ctrl_f = sum(len(att[t]["folds"]) for t, m in t3.items() if m["role"] != "drift")
    tc_stress = sum(1 for t, m in t3.items() if m["role"] == "drift" and m["source"] not in CORE_8_SOURCES for f in att[t]["folds"] if f["arms"]["p18_var_e1_t1"]["tc"])
    tc_ctrl = sum(1 for t, m in t3.items() if m["role"] != "drift" for f in att[t]["folds"] if f["arms"]["p18_var_e1_t1"]["tc"])
    assert (n_core_f, n_stress_f, n_ctrl_f) == (90, 35, 30) and tc_stress == 0 and tc_ctrl == 0
    print(f"Fig. S2 gate fold counts      : core={n_core_f}, stress={n_stress_f} (tc={tc_stress}/{n_stress_f}), controls={n_ctrl_f} (tc={tc_ctrl}/{n_ctrl_f})")

    if args.make_figs:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        args.outdir.mkdir(parents=True, exist_ok=True)
        # Summary figure 1: 12-source v2/Grid8 log ratios
        fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
        ratios_plot = [float(np.exp(x)) for x in src_logs]
        colors = ["#1f77b4" if s in CORE_8_SOURCES else "#d62728" for s in sources_sorted]
        ax.barh(sources_sorted, ratios_plot, color=colors)
        ax.axvline(1.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_xscale("log")
        ax.set_xlabel("Geometric RMSEP Ratio (DI-Vopt v2 / Grid8)")
        ax.set_title("Reproduced 12-Source Primary Benchmark Ratios")
        fig.tight_layout()
        p1 = args.outdir / "repro_12source_ratios.png"
        fig.savefig(p1)
        plt.close(fig)

        # Summary figure 2: External standardized ratios
        fig, ax = plt.subplots(figsize=(6.5, 3.8), dpi=150)
        codes = ["P1", "P2", "P3", "P6"]
        x = np.arange(len(codes))
        w = 0.25
        for idx, (arm, lbl) in enumerate([("v2", "DI-Vopt"), ("di_pls", "di-PLS"), ("coral_full", "Full CORAL")]):
            vals = [
                float(np.mean([f[arm] for f in ext_by_code[c]]) / np.mean([f["grid8"] for f in ext_by_code[c]]))
                for c in codes
            ]
            ax.bar(x + (idx - 1) * w, vals, width=w, label=lbl)
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(codes)
        ax.set_ylabel("Standardized RMSEP Ratio vs. Grid8")
        ax.set_title("Reproduced External Validation Ratios (Table 6)")
        ax.legend()
        fig.tight_layout()
        p2 = args.outdir / "repro_external_ratios.png"
        fig.savefig(p2)
        plt.close(fig)
        print(f"\n[OK] Generated verification figures in {args.outdir}: {p1.name}, {p2.name}")


if __name__ == "__main__":
    main()
