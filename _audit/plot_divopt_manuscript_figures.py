"""Generate 300-DPI publication figures for MANUSCRIPT_DI_VOPT_EN/ZH with unified academic palette."""

import argparse
import json
import pathlib
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper_assets" / "figures"
ARTIFACTS = ROOT / "paper_assets" / "review_bundle" / "artifacts"
WHEAT_DIR = ROOT / "data_ext" / "prospective_2026_12_02" / "z20931697_wheat_don"


def load_artifact(name):
    return json.loads((ARTIFACTS / name).read_bytes())

# Unified Chemometrics / Elsevier Academic Palette (Navy + Slate + Muted Terracotta/Ochre)
PAL = {
    "navy": "#1E3A5F",        # Primary: DI-Vopt v2 / proposed / key highlight
    "navy_soft": "#EBF1F8",   # Soft navy fill
    "steel": "#4A7BA7",       # Secondary: DI-Vopt v1 / weight-free B
    "steel_soft": "#F1F6FA",  # Soft steel fill
    "sky": "#8FB1CC",         # Light steel (secondary bars)
    "charcoal": "#1E293B",    # Baseline line / dark text
    "slate": "#475569",       # Neutral dark slate
    "slate_mid": "#64748B",   # di-PLS / neutral comparator
    "slate_lt": "#94A3B8",    # CORAL / light neutral
    "slate_pale": "#CBD5E1",  # Grid8 bars
    "slate_bg": "#F8FAFC",    # Soft neutral fill
    "terra": "#B84A39",       # Muted terracotta accent (warning / target / error spike)
    "terra_soft": "#FDF3F1",  # Soft terracotta fill
    "ochre": "#C28B4E",       # Muted ochre (APF-WD / protection variant)
    "ochre_soft": "#FBF7F0",  # Soft ochre fill
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.8,
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 10.0,
    "legend.fontsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _save_fig(fig, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png")
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)


def make_fig1_pipeline():
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top",
                fontsize=8.4, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h / 2 - 0.16, body, ha="center", va="center",
                fontsize=7.9, color="#1f2937", linespacing=1.35)

    def arrow(x1, y1, x2, y2, color):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=5,head_width=3.2",
            color=color, linewidth=1.35, mutation_scale=1.0,
        )
        ax.add_patch(arr)

    box(0.2, 2.35, 1.85, 1.45, "Source Calibration",
        "$(X_s, Y_s)$\n$n_s$ labeled spectra\nReference fitting &\nscalar RMS scaling",
        PAL["navy_soft"], PAL["steel"], PAL["navy"])
    box(0.2, 0.45, 1.85, 1.45, "Unlabeled Target Pool",
        "$X_p$ ($n_p$ spectra)\nZero target labels\n($K = 0$)\nNo test leakage",
        PAL["steel_soft"], PAL["steel"], PAL["steel"])

    box(2.55, 1.15, 2.05, 2.05, "Physical Operator Bank",
        "v1: Phys10 (10 ops)\nv2: Phys18 (18 ops)\n+ Isotropic ridge path\n30 $\\ln\\gamma \\in [-10, 2.5]$\nClosed-form Allen–PRESS",
        PAL["slate_bg"], PAL["slate"], PAL["charcoal"])

    box(5.10, 2.25, 2.45, 1.65, "DI-Vopt Risk Criterion",
        "$R(\\phi,\\gamma,\\eta) = L_s + \\widehat{\\sigma}_\\phi^2 [\\bar{v}_p - \\bar{v}_s]_+$\n"
        "$v(a) = \\frac{1}{n_s} + a^\\top M^{-1} A_s^\\top A_s M^{-1} a$\n"
        "Common standardized scale",
        PAL["ochre_soft"], PAL["ochre"], "#8B5E2A")

    box(5.10, 0.30, 2.45, 1.65, "Dual Negative-Transfer Gates",
        "1. Rank-truncated penalty $D$:\n   Accept iff $R < 0.98\\,R_{\\mathrm{iso}}$\n"
        "2. PCA-orth. centering (v2):\n   $\\mathrm{orth} \\geq 0.45$, $\\Delta R > 5\\%$",
        PAL["terra_soft"], PAL["terra"], "#8C3225")

    box(8.05, 1.15, 2.25, 2.05, "Frozen Deployment Model",
        "Selected $(\\phi^*, \\gamma^*, \\eta^*)$\nFixed source/target stats\nSingle-sample inference\n$x_{\\mathrm{eval}} \\mapsto \\hat{y}_{\\mathrm{eval}}$\n(zero test-time refit)",
        PAL["navy_soft"], PAL["navy"], PAL["navy"])

    # Arrows colored to match their target box border
    arrow(2.13, 3.05, 2.49, 2.55, PAL["slate"])
    arrow(2.13, 1.20, 2.49, 1.80, PAL["slate"])
    arrow(4.68, 2.55, 5.04, 2.90, PAL["ochre"])
    arrow(4.68, 1.75, 5.04, 1.30, PAL["terra"])
    arrow(6.32, 2.20, 6.32, 2.01, PAL["terra"])
    arrow(7.63, 2.85, 7.99, 2.45, PAL["navy"])
    arrow(7.63, 1.25, 7.99, 1.85, PAL["navy"])

    ax.set_title("DI-Vopt: Variance-Informed Unsupervised Preprocessing and Regularization Selection Pipeline",
                 pad=6, fontsize=11.5, fontweight="bold", color=PAL["charcoal"])
    _save_fig(fig, "fig1_divopt_architecture")


def make_fig2_benchmark():
    t3 = load_artifact("res_t3_rebuild_2026_12_01.json")
    apf = load_artifact("res_wf20261202_03_apf_wd_corrected.json")
    fa = load_artifact("res_wf20261202_02_four_arm_summary.json")

    src_map = fa["summary"]["source_members"]
    tasks = t3["tasks_main_table"]
    apf_tasks = apf["tasks"]

    sources = list(src_map.keys())
    methods = ["di_pls", "coral", "apf_wd", "v1", "v2"]
    labels = {"di_pls": "di-PLS", "coral": "CORAL", "apf_wd": "APF-WD", "v1": "DI-Vopt v1", "v2": "DI-Vopt v2"}
    colors = {
        "di_pls": PAL["slate_mid"],
        "coral": PAL["slate_lt"],
        "apf_wd": PAL["ochre"],
        "v1": PAL["steel"],
        "v2": PAL["navy"],
    }
    markers = {"di_pls": "s", "coral": "^", "apf_wd": "D", "v1": "o", "v2": "P"}

    src_ratios = {m: [] for m in methods}
    for s in sources:
        tl = src_map[s]
        for m in ["di_pls", "coral", "v1", "v2"]:
            src_ratios[m].append(float(np.exp(np.mean([np.log(tasks[t]["means"][m] / tasks[t]["means"]["grid8"]) for t in tl]))))
        src_ratios["apf_wd"].append(float(np.exp(np.mean([np.log(apf_tasks[t]["means"]["apf_wd"] / apf_tasks[t]["means"]["grid8"]) for t in tl]))))

    grp_a = ["Tablets", "Corn", "Melamine", "IDRC16", "CRAW_Wheat", "NeoSpectra", "PeaForage", "CRAW_Barley"]
    grp_b = ["AustrianSoil", "Mango", "Milk", "CRAW_Maize"]
    pretty = {
        "CRAW_Wheat": "CRAW Wheat",
        "CRAW_Barley": "CRAW Barley",
        "CRAW_Maize": "CRAW Maize",
        "AustrianSoil": "Austrian Soil",
        "PeaForage": "Pea Forage",
    }
    idx_map = {s: i for i, s in enumerate(sources)}
    sources_disp = (
        [pretty.get(s, s) for s in grp_a]
        + ["Core 8-Source Mean"]
        + [pretty.get(s, s) for s in grp_b]
        + ["All 12-Source Mean"]
    )
    src_ord_vals = {m: [] for m in methods}
    for m in methods:
        va = [src_ratios[m][idx_map[s]] for s in grp_a]
        vb = [src_ratios[m][idx_map[s]] for s in grp_b]
        src_ord_vals[m] = (
            va
            + [float(np.exp(np.mean(np.log(va))))]
            + vb
            + [float(np.exp(np.mean(np.log(va + vb))))]
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.6), gridspec_kw={"width_ratios": [1.36, 1.0], "wspace": 0.24})

    y_pos = np.arange(len(sources_disp))[::-1]
    # Subtle alternating row bands + highlighted summary rows
    for idx_r, yp in enumerate(y_pos):
        if idx_r in (8, 13):
            ax1.axhspan(yp - 0.44, yp + 0.44, color=PAL["navy_soft"], zorder=0)
        elif idx_r % 2 == 1:
            ax1.axhspan(yp - 0.44, yp + 0.44, color="#F8FAFC", zorder=0)

    ax1.axvline(1.0, color=PAL["charcoal"], linestyle="--", linewidth=1.0, alpha=0.8, zorder=1, label="Grid8 (1.00)")

    comp_styles = [
        ("coral", "CORAL", PAL["slate_lt"], "^", 46, 0.88, 3),
        ("di_pls", "di-PLS", PAL["slate_mid"], "s", 44, 0.90, 3),
        ("apf_wd", "APF-WD", PAL["ochre"], "D", 46, 0.92, 3),
        ("v1", "DI-Vopt v1", PAL["steel"], "v", 50, 0.95, 4),
        ("v2", "DI-Vopt v2", PAL["navy"], "o", 74, 1.00, 5),
    ]
    for m, lbl, col, mk, sz, alp, z in comp_styles:
        ax1.scatter(src_ord_vals[m], y_pos, label=lbl, color=col, marker=mk,
                    s=sz, alpha=alp, zorder=z, edgecolors="white", linewidth=0.55)

    # Clean tier watermarks in the right whitespace
    ax1.text(4.35, y_pos[5], "Core 8-source\nsubset (8/8 wins)", ha="right", va="center",
             fontsize=8.4, color=PAL["slate"], style="italic",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.8))
    ax1.text(4.35, y_pos[9], "Stress tests\n(4 sources)", ha="right", va="center",
             fontsize=8.4, color=PAL["terra"], style="italic",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.8))

    ax1.set_xscale("log")
    ax1.set_xlim(0.095, 4.7)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(sources_disp)
    ax1.get_yticklabels()[8].set_fontweight("bold")
    ax1.get_yticklabels()[-1].set_fontweight("bold")
    ax1.set_xlabel("Geometric RMSEP ratio vs. Grid8 (log scale, < 1 improves)")
    ax1.set_title("(a) Per-source drift transfer accuracy", pad=10)
    ax1.grid(axis="x", linestyle=":", alpha=0.4)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor=PAL["slate_pale"],
               ncol=1, fontsize=8.6, handletextpad=0.4, borderpad=0.45)

    iid_worst = {
        "grid8": 0.0,
        "v2": t3["iid_worst_per_method"]["v2"]["worst_pct"],
        "v1": t3["iid_worst_per_method"]["v1"]["worst_pct"],
        "apf_wd": max((apf_tasks[k]["means"]["apf_wd"] / apf_tasks[k]["means"]["grid8"] - 1) * 100 for k in t3["iid_controls"]),
        "di_pls": t3["iid_worst_per_method"]["di_pls"]["worst_pct"],
        "coral": t3["iid_worst_per_method"]["coral"]["worst_pct"],
    }
    drift_g = {
        "grid8": 1.0,
        "v2": src_ord_vals["v2"][-1],
        "v1": src_ord_vals["v1"][-1],
        "apf_wd": src_ord_vals["apf_wd"][-1],
        "di_pls": src_ord_vals["di_pls"][-1],
        "coral": src_ord_vals["coral"][-1],
    }

    # Soft semantic background zones (full-width safe band <= 5% vs upper regression band; no vertical crosshair)
    ax2.axhspan(-0.7, 5.0, color=PAL["navy_soft"], alpha=0.58, zorder=0)
    ax2.axhspan(5.0, 900.0, color=PAL["terra_soft"], alpha=0.36, zorder=0)
    ax2.axhline(5.0, color=PAL["steel"], linestyle=":", linewidth=1.15, zorder=1)

    # Exact 1:1 matched markers & colors with Panel (a)
    p_styles = {
        "grid8": ("Grid8 (ref.)", PAL["charcoal"], "X", (-8, 6), "right", "bottom", False),
        "v2": ("DI-Vopt v2\n(0.591, +1.6%)", PAL["navy"], "o", (0, 11), "center", "bottom", True),
        "v1": ("DI-Vopt v1\n(0.669, +1.6%)", PAL["steel"], "v", (10, -2), "left", "center", False),
        "apf_wd": ("APF-WD\n(0.947, +60.5%)", PAL["ochre"], "D", (-10, -2), "right", "center", False),
        "di_pls": ("di-PLS\n(0.798, +161.7%)", PAL["slate_mid"], "s", (10, -2), "left", "center", False),
        "coral": ("CORAL\n(0.781, +451.0%)", PAL["slate"], "^", (10, -2), "left", "center", False),
    }

    for k, (lbl, col, mk, (ox, oy), ha, va, bold) in p_styles.items():
        sz = 100 if k == "v2" else (78 if k in ("v1", "grid8") else 74)
        ax2.scatter(drift_g[k], iid_worst[k], color=col, marker=mk, s=sz,
                    zorder=6 if k == "v2" else 4, edgecolors="white", linewidth=0.75)
        ax2.annotate(lbl, (drift_g[k], iid_worst[k]), xytext=(ox, oy),
                     textcoords="offset points", ha=ha, va=va,
                     fontsize=8.8 if bold else 8.4,
                     fontweight="bold" if bold else "normal", color=col, zorder=7)

    ax2.set_yscale("symlog", linthresh=5.0)
    ax2.set_xlim(0.50, 1.03)
    ax2.set_ylim(-0.7, 900)
    ax2.text(0.52, 4.45, "Safe & improving zone (≤ +5%)", fontsize=8.3, color=PAL["navy"],
             fontweight="bold", va="top", ha="left")
    ax2.text(0.52, 720, "High same-domain regression (+60% to +451%)", fontsize=8.1,
             color=PAL["terra"], style="italic", va="top", ha="left")
    ax2.set_xlabel("12-source drift geometric RMSEP ratio vs. Grid8")
    ax2.set_ylabel("Max same-domain RMSEP increase (%) [symlog]")
    ax2.set_title("(b) Drift gain vs. same-domain safety", pad=10)
    ax2.grid(True, linestyle=":", alpha=0.38, zorder=1)

    fig.subplots_adjust(left=0.145, right=0.985, top=0.91, bottom=0.11, wspace=0.24)
    _save_fig(fig, "fig2_benchmark_12sources_pareto")


def make_fig3_external():
    ext = load_artifact("res_prospective_blind_2026_12_02.json")
    wd = load_artifact("res_wf20261202_wheat_disjoint.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))

    tkeys = [
        ("P1_WheatDON_Milled_to_Intact", "P1: Wheat\nMilled→Intact"),
        ("P2_WheatDON_Intact_to_Milled", "P2: Wheat\nIntact→Milled"),
        ("P3_WheatDON_Austria_to_France_Intact", "P3: Wheat\nAT→FR"),
        ("P6_Timber_Std_to_Mod_Density", "P6: Timber\nMicroNIR"),
    ]
    x = np.arange(len(tkeys) + 2)
    w = 0.24
    ms = [
        ("di_pls", "di-PLS", PAL["slate_mid"]),
        ("coral_full", "Full CORAL", PAL["slate_lt"]),
        ("v2", "DI-Vopt v1/v2", PAL["navy"]),
    ]

    for idx, (mk, lbl, col) in enumerate(ms):
        task_vals = [ext["tasks"][k]["means"][mk] / ext["tasks"][k]["means"]["grid8"] for k, _ in tkeys]
        wheat_geom = float(np.mean(np.log(task_vals[:3])))
        ds2_equal = float(np.exp(0.5 * (wheat_geom + np.log(task_vals[3]))))
        task4_equal = float(np.exp(np.mean(np.log(task_vals))))
        vals = task_vals + [ds2_equal, task4_equal]
        bars = ax1.bar(x + (idx - 1) * w, vals, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4)

    ax1.axvline(3.5, color=PAL["slate_lt"], linestyle=":", linewidth=1.0)
    ax1.axhline(1.0, color=PAL["charcoal"], linestyle="--", linewidth=1.0, label="Grid8 (1.00)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l in tkeys] + ["2-Dataset\nEqual (Post Hoc)", "4-Task\nGeom. Mean"], fontsize=8.0)
    ax1.get_xticklabels()[-2].set_fontweight("bold")
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("Standardized RMSEP ratio vs. Grid8 (< 1 improves)")
    ax1.set_title("(a) External validation on two additional NIR datasets")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=2)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    p1_f = wd["tasks"]["P1_milled_to_intact"]["folds"]
    p2_f = wd["tasks"]["P2_intact_to_milled"]["folds"]
    f0 = p1_f[0]
    pool_keys = [k for k in f0.keys() if isinstance(f0[k], dict)]
    paired_k = [k for k in pool_keys if "paired" in k or "overlap" in k or "same" in k][0]
    disj_k = [k for k in pool_keys if "disjoint" in k][0]

    def mean_arm(folds, pool_key, mkey):
        return float(np.mean([f[pool_key][mkey] for f in folds]))

    cats = ["Milled → Intact\n(Paired Pool)", "Milled → Intact\n(Disjoint IDs)",
            "Intact → Milled\n(Paired Pool)", "Intact → Milled\n(Disjoint IDs)"]
    x2 = np.arange(len(cats))
    w2 = 0.19
    m2 = [
        ("grid8", "Grid8", PAL["slate_pale"]),
        ("di_pls", "di-PLS", PAL["slate_mid"]),
        ("coral_full", "Full CORAL", PAL["slate_lt"]),
        ("v2", "DI-Vopt v1/v2", PAL["navy"]),
    ]

    for idx, (mk, lbl, col) in enumerate(m2):
        vals = [
            mean_arm(p1_f, paired_k, mk),
            mean_arm(p1_f, disj_k, mk),
            mean_arm(p2_f, paired_k, mk),
            mean_arm(p2_f, disj_k, mk),
        ]
        bars = ax2.bar(x2 + (idx - 1.5) * w2, vals, width=w2, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            if mk in ("grid8", "v2"):
                ax2.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom",
                         fontsize=7.1, fontweight="bold" if mk == "v2" else "normal",
                         color=PAL["navy"] if mk == "v2" else PAL["slate"])

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0, 4.05)
    ax2.set_ylabel("Mean source-standardized RMSEP (5 folds)")
    ax2.set_title("(b) Wheat presentation transfer: paired vs. disjoint pools")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, ncol=2)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    plt.tight_layout()
    _save_fig(fig, "fig4_external_and_disjoint")


def make_fig4_ablation():
    fa = load_artifact("res_wf20261202_02_four_arm_summary.json")
    sw = load_artifact("res_wf20261202_03_alpha_sweep.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    arms = ["Source PRESS\n(A)", "Excess Var.\n(B)", "LOO-Var.\n($\\mathrm{B}_{\\mathrm{loo}}$)", "Wasserstein\n(C, $\\alpha=0.10$)"]
    src_r = [
        1.0000,
        fa["summary"]["source_equal_weight_logratio"]["B"]["geom_ratio"],
        fa["summary"]["source_equal_weight_logratio"]["B_loo"]["geom_ratio"],
        fa["summary"]["source_equal_weight_logratio"]["C"]["geom_ratio"],
    ]
    tsk_r = [
        1.0000,
        fa["summary"]["drift_task_level"]["B"]["geom_ratio"],
        fa["summary"]["drift_task_level"]["B_loo"]["geom_ratio"],
        fa["summary"]["drift_task_level"]["C"]["geom_ratio"],
    ]
    x = np.arange(len(arms))
    w = 0.26
    b1 = ax1.bar(x - w / 2, src_r, width=w, color=PAL["navy"], label="12-Source Geom. Ratio", edgecolor="white", linewidth=0.6, zorder=3)
    b2 = ax1.bar(x + w / 2, tsk_r, width=w, color=PAL["sky"], label="25-Task Geom. Ratio", edgecolor="white", linewidth=0.6, zorder=3)
    for bars, col in ((b1, PAL["navy"]), (b2, PAL["slate"])):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.3f}", ha="center", va="bottom",
                     fontsize=7.3, fontweight="bold" if col == PAL["navy"] else "normal", color=col)
    ax1.axhline(1.0, color=PAL["charcoal"], linestyle="--", linewidth=1.0, label="Source PRESS baseline (1.00)", zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(arms)
    ax1.set_xlim(-0.55, 3.55)
    ax1.set_ylim(0.0, 1.34)
    ax1.set_ylabel("Geometric RMSEP ratio vs. Source PRESS (A)")
    ax1.set_title("(a) Fixed-candidate ablation (Phys10 $\\times$ 30 $\\ln\\gamma$)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=8.6, ncol=2)
    ax1.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    alphas = sw["alphas"]
    c_src = [sw["summary"][str(a)]["source"]["geom_ratio"] for a in alphas]
    c_iid = [max(t["vs_A_pct_by_alpha"][str(a)] for t in sw["tasks"].values() if t["kind"].startswith("iid")) for a in alphas]

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l1 = ax2.plot(alphas, c_src, "o-", color=PAL["navy"], linewidth=2.0, markersize=6, label="Wasserstein C: 12-source drift ratio")
    l2 = ax2.axhline(src_r[1], color=PAL["steel"], linestyle="--", linewidth=1.4, label=f"Weight-free B: drift ratio ({src_r[1]:.3f})")
    l3 = ax2_r.plot(alphas, c_iid, "s--", color=PAL["terra"], linewidth=1.8, markersize=5.5, label="Wasserstein C: max same-domain (%)")
    ax2_r.axhline(2.50, color=PAL["ochre"], linestyle=":", linewidth=1.2)
    ax2_r.text(0.022, 2.75, "Weight-free B max i.i.d. (+2.50%)", fontsize=8.6, color="#8B5E2A")

    ax2.set_xscale("log")
    ax2.set_xlim(0.016, 0.62)
    ax2.set_xticks(alphas)
    ax2.set_xticklabels([f"{a:g}" for a in alphas])
    ax2.xaxis.set_minor_formatter(plt.NullFormatter())
    ax2.tick_params(axis="x", which="minor", length=4.5, width=0.9, color=PAL["slate"])
    ax2.set_xlabel("Wasserstein scale weight $\\alpha$ (log scale)")
    ax2.set_ylabel("12-source drift geom. ratio vs. A", color=PAL["navy"])
    ax2_r.set_ylabel("Max same-domain increase (%)", color=PAL["terra"])
    ax2.set_ylim(0.65, 1.02)
    ax2_r.set_ylim(-0.5, 10.5)
    ax2.set_title("(b) Drift vs. same-domain trade-off across $\\alpha$")
    ax2.grid(True, which="major", linestyle=":", alpha=0.5)
    ax2.grid(True, which="minor", axis="x", linestyle=":", alpha=0.28)

    lines = l1 + [l2] + l3
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=True, framealpha=0.92, fontsize=8.5)

    plt.tight_layout()
    _save_fig(fig, "fig3_ablation_and_alpha_tradeoff")


def make_fig5_wheat_spectra(wdir=WHEAT_DIR):
    sys.path.insert(0, str(ROOT))
    from _audit.run_prospective_blind_2026_12_02 import _load_xlsx_wheat_don
    from chemdl.transfer import prep_sg1

    ids_i, _, X_i, _ = _load_xlsx_wheat_don(wdir / "nirs_intact.xlsx")
    ids_m, _, X_m, _ = _load_xlsx_wheat_don(wdir / "nirs_milled.xlsx")
    m_map = {k: idx for idx, k in enumerate(ids_m)}
    pair_i = [idx for idx, k in enumerate(ids_i) if k in m_map]
    pair_m = [m_map[ids_i[idx]] for idx in pair_i]
    X_intact, X_milled = X_i[pair_i], X_m[pair_m]
    wl = np.linspace(1100, 2498, X_intact.shape[1])

    X_int_sg1 = prep_sg1(X_intact)
    X_mil_sg1 = prep_sg1(X_milled)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.1))

    for ax, Xi, Xm, title, ylab in [
        (ax1, X_intact, X_milled, "(a) Raw wheat NIR spectra (mean $\\pm$ 1 SD)", "Absorbance"),
        (ax2, X_int_sg1, X_mil_sg1, "(b) Production prep_sg1 (SG 11,3; 9/15 wheat folds)", "First-derivative absorbance (per 2 nm step)"),
    ]:
        mi, si = Xi.mean(axis=0), Xi.std(axis=0)
        mm, sm = Xm.mean(axis=0), Xm.std(axis=0)
        ax.plot(wl, mm, color=PAL["navy"], linewidth=1.6, label="Milled wheat ($N = 408$)")
        ax.fill_between(wl, mm - sm, mm + sm, color=PAL["navy"], alpha=0.16)
        ax.plot(wl, mi, color=PAL["terra"], linewidth=1.6, label="Intact wheat ($N = 408$)")
        ax.fill_between(wl, mi - si, mi + si, color=PAL["terra"], alpha=0.16)
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.set_xlim(1100, 2498)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(loc="upper left" if ax is ax1 else "lower left", frameon=True, framealpha=0.92)

    plt.tight_layout()
    _save_fig(fig, "fig5_wheat_spectra_alignment")


def make_fig6_identifiability():
    cc = load_artifact("res_wf20261202_01_concentration_control.json")
    ptc = load_artifact("res_wf20261202_01_protected_tc.json")
    t3 = load_artifact("res_t3_rebuild_2026_12_01.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Panel A: slimmer bars (width=0.30) + unified Navy-Slate-Terracotta palette
    arms_k = ["off", "pca", "response"]
    arms_l = ["No Centering\n(TC Off)", "PCA-Gated TC\n(v2 Default)", "Response-Protected\nTC (NAS-like)"]
    rmses = [cc["arms"][k]["rmse"] for k in arms_k]
    orths = [cc["arms"][k]["orth_ratio"] for k in arms_k]
    cols = [PAL["slate_mid"], PAL["terra"], PAL["navy"]]

    bars = ax1.bar(np.arange(3), rmses, width=0.30, color=cols, edgecolor="white", linewidth=1.0, zorder=3)
    ax1.set_yscale("log")
    ax1.set_xlim(-0.55, 2.55)
    ax1.set_ylim(1e-4, 4.8)
    for idx, (b, v, o) in enumerate(zip(bars, rmses, orths)):
        o_txt = f"{o:.4f}" if o > 1e-4 else f"{o:.1e}"
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.32,
                 f"RMSE = {v:.5f}\north = {o_txt}",
                 ha="center", va="bottom", fontsize=7.8,
                 fontweight="bold" if idx == 1 else "normal",
                 color=cols[idx] if idx != 0 else PAL["slate"])

    ax1.annotate("2,109x error spike\n(analyte signal removed)",
                 xy=(1.05, 0.796), xytext=(1.75, 0.28),
                 arrowprops=dict(arrowstyle="->", color=PAL["terra"], lw=1.2, connectionstyle="arc3,rad=0.16"),
                 fontsize=7.5, color="#8C3225", fontweight="bold", ha="center",
                 bbox=dict(boxstyle="round,pad=0.25", fc=PAL["terra_soft"], ec="#E0A59B", lw=0.8))

    ax1.set_xticks(np.arange(3))
    ax1.set_xticklabels(arms_l)
    ax1.set_ylabel("Target RMSE (log scale)")
    ax1.set_title("(a) Low-variance concentration-shift counterexample", pad=8)
    ax1.grid(axis="y", which="major", linestyle=":", alpha=0.5, zorder=0)

    # Panel B: slimmer paired bars (width=0.22) + Navy vs Ochre
    v2_src = t3["source_equal_weight_logratio"]["v2_vs_grid8"]["geom_ratio"]
    resp_src_r = ptc["summary"]["source"]["geom_ratio"]
    v2_resp_src = v2_src * resp_src_r
    v2_tsk = 0.6298
    resp_tsk_r = ptc["summary"]["drift"]["geom_ratio"]
    v2_resp_tsk = v2_tsk * resp_tsk_r

    x = np.arange(2)
    w = 0.22
    b1 = ax2.bar(x - w / 2 - 0.015, [v2_src, v2_tsk], width=w, color=PAL["navy"],
                 label="DI-Vopt v2 (PCA-gated default)", edgecolor="white", linewidth=1.0, zorder=3)
    b2 = ax2.bar(x + w / 2 + 0.015, [v2_resp_src, v2_resp_tsk], width=w, color=PAL["ochre"],
                 label="Response-protected v2", edgecolor="white", linewidth=1.0, zorder=3)

    for b in b1:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=PAL["navy"])
    for b, pct in zip(b2, [(resp_src_r - 1) * 100, (resp_tsk_r - 1) * 100]):
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.3f}\n(+{pct:.1f}%)",
                 ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#8B5E2A")

    ax2.axhline(1.0, color=PAL["slate_mid"], linestyle="--", linewidth=0.9, label="Grid8 baseline (1.00)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["12-Source Geom. Ratio\n(source-equal)", "25-Task Drift Geom. Ratio\n(task-equal)"])
    ax2.set_xlim(-0.55, 1.55)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("Geometric RMSEP ratio vs. Grid8 (< 1 improves)")
    ax2.set_title("(b) Protection trade-off on real drift benchmark", pad=8)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.8)
    ax2.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)

    plt.tight_layout()
    _save_fig(fig, "fig6_centering_identifiability")


def make_figS1_pool_stability():
    stab = load_artifact("res_wf20261202_08_stability.json")["summary"]
    ms = load_artifact("WF-20261203-08-multiseed.json")["tasks"]

    specs = [
        ("Corn_phys_m5_to_mp5", "(a) Corn m5 → mp5\n(eff. max pool = 32)"),
        ("Tablets_X1_to_X2", "(b) Tablets X1 → X2"),
        ("S1_IDRC16_Wheat_A_to_B", "(c) IDRC16 Wheat A → B\n(eff. max pool = 62)"),
        ("L4_Melamine_R562_to_R861", "(d) Melamine R562 → R861"),
    ]
    pools = [16, 32, 64]

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.85))
    eb_ref, ln_ref = None, None
    for ax, (tkey, title) in zip(axes, specs):
        fixed_y = [stab[tkey][f"np{p}_v2"]["rmsep"] for p in pools]
        ms_mean = [ms[tkey][str(p)]["rmsep"] for p in pools]
        ms_sd = [ms[tkey][str(p)]["seed_sd"] for p in pools]

        x = np.arange(len(pools))
        ax.fill_between(
            x,
            np.array(ms_mean) - np.array(ms_sd),
            np.array(ms_mean) + np.array(ms_sd),
            color=PAL["navy_soft"],
            alpha=0.85,
            zorder=1,
        )
        eb = ax.errorbar(
            x,
            ms_mean,
            yerr=ms_sd,
            color=PAL["navy"],
            marker="o",
            markersize=6.2,
            linewidth=2.0,
            capsize=4,
            zorder=4,
        )
        (ln,) = ax.plot(
            x,
            fixed_y,
            color=PAL["ochre"],
            linestyle="--",
            marker="s",
            markersize=5.4,
            linewidth=1.6,
            zorder=3,
        )
        if eb_ref is None:
            eb_ref, ln_ref = eb, ln
        pct_drop = 100.0 * (fixed_y[-1] / fixed_y[0] - 1.0)
        y_hi = max(max(np.array(ms_mean) + np.array(ms_sd)), max(fixed_y))
        y_lo = min(min(np.array(ms_mean) - np.array(ms_sd)), min(fixed_y))
        span = max(y_hi - y_lo, 0.12)
        ax.set_ylim(max(0.0, y_lo - 0.18 * span), y_hi + 0.30 * span)
        ax.text(
            0.96,
            0.94,
            f"Fixed 16→64:\n{pct_drop:+.1f}%",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.3,
            fontweight="bold",
            color=PAL["navy"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=PAL["slate_pale"], alpha=0.92),
        )
        ax.set_xticks(x)
        ax.set_xticklabels(["16", "32", "64"])
        ax.set_xlabel("Nominal unlabeled pool size $n_p$")
        ax.set_title(title, pad=7, fontsize=10.3)
        ax.grid(True, linestyle=":", alpha=0.5, zorder=0)

    axes[0].set_ylabel("Standardized RMSEP (DI-Vopt v2)")
    fig.legend(
        [eb_ref, ln_ref],
        ["3-seed resampling mean ± 1 SD (shaded band)", "Fixed-split single seed (monotonic)"],
        loc="lower center",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.5, 0.01),
        fontsize=9.3,
    )
    plt.tight_layout(rect=[0, 0.10, 1, 1])
    _save_fig(fig, "figS1_pool_size_stability")


def make_figS2_gate_and_operator_mechanism():
    t3 = load_artifact("res_t3_rebuild_2026_12_01.json")["tasks_main_table"]
    att = load_artifact("res_wf20261202_08_attribution_folds_verified.json")["tasks"]

    def _op_family(op: str) -> str:
        if op == "raw":
            return "Raw (none)"
        if op in ("snv", "rnv"):
            return "SNV / RNV"
        if op in ("sg1", "sg2"):
            return "SG derivatives"
        if "emsc" in op or "msc" in op:
            return "MSC / EMSC (incl. cascades)"
        return "SNV + SG cascades"

    fams = ["Raw (none)", "SNV / RNV", "SG derivatives", "SNV + SG cascades", "MSC / EMSC (incl. cascades)"]
    fam_cols = [PAL["slate_pale"], PAL["sky"], PAL["steel"], PAL["ochre"], PAL["navy"]]

    order = [
        "Tablets", "Corn", "Melamine", "IDRC16", "CRAW_Wheat", "NeoSpectra", "PeaForage", "CRAW_Barley",
        "AustrianSoil", "Mango", "Milk", "CRAW_Maize",
        "Same-Domain (6 ctrls)",
    ]
    disp_names = [
        "Tablets (5)", "Corn (10)", "Melamine (10)", "IDRC16 (10)",
        "CRAW Wheat (20)", "NeoSpectra (10)", "PeaForage (15)", "CRAW Barley (10)",
        "AustrianSoil (15)", "Mango (5)", "Milk (10)", "CRAW Maize (5)",
        "Same-Domain Ctrls (30)",
    ]

    by_grp = {g: [] for g in order}
    for tname, meta in t3.items():
        grp = meta["source"] if meta["role"] == "drift" else "Same-Domain (6 ctrls)"
        for f in att[tname]["folds"]:
            a = f["arms"]["p18_var_e1_t1"]
            by_grp[grp].append((_op_family(a["op"]), float(a["eta"] > 0), float(bool(a["tc"]))))

    eta_pct = [100.0 * np.mean([x[1] for x in by_grp[g]]) for g in order]
    tc_pct = [100.0 * np.mean([x[2] for x in by_grp[g]]) for g in order]
    fam_pcts = {fm: [100.0 * np.mean([x[0] == fm for x in by_grp[g]]) for g in order] for fm in fams}

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 6.4), sharey=True,
        gridspec_kw={"width_ratios": [1.02, 1.15], "wspace": 0.14},
    )
    y = np.arange(len(order))[::-1]
    h = 0.36

    # Visual tier separators
    for ax in (ax1, ax2):
        ax.axhline(y[7] - 0.5, color=PAL["slate_lt"], linestyle="--", linewidth=0.9, zorder=1)
        ax.axhline(y[11] - 0.5, color=PAL["charcoal"], linestyle="-", linewidth=1.0, zorder=1)
        ax.axhspan(y[-1] - 0.48, y[-1] + 0.48, color=PAL["steel_soft"], zorder=0)

    b1 = ax1.barh(y + h / 2, eta_pct, height=h, color=PAL["steel"], label="Domain penalty gate ($\\eta > 0$)", zorder=3)
    b2 = ax1.barh(y - h / 2, tc_pct, height=h, color=PAL["terra"], label="PCA-orthogonal target centering", zorder=3)
    for bar, val in zip(b1, eta_pct):
        if val > 0:
            ax1.text(val + 1.8, bar.get_y() + bar.get_height() / 2, f"{val:.0f}%", va="center", ha="left", fontsize=8.0, color=PAL["steel"], fontweight="bold")
    for bar, val in zip(b2, tc_pct):
        if val > 0:
            ax1.text(val + 1.8, bar.get_y() + bar.get_height() / 2, f"{val:.0f}%", va="center", ha="left", fontsize=8.0, color=PAL["terra"], fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(disp_names)
    ax1.get_yticklabels()[-1].set_fontweight("bold")
    ax1.set_xlim(0, 120)
    ax1.set_xlabel("Gate activation rate across folds (%)")
    ax1.set_title("(a) Dual-gate selectivity (155 folds)", pad=10, fontsize=11.0)
    ax1.legend(loc="upper center", ncol=1, frameon=True, framealpha=0.95, bbox_to_anchor=(0.48, -0.14), fontsize=8.6)
    ax1.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    left = np.zeros(len(order))
    for fm, col in zip(fams, fam_cols):
        vals = np.array(fam_pcts[fm])
        ax2.barh(y, vals, left=left, height=0.66, color=col, edgecolor="white", linewidth=0.5, label=fm, zorder=3)
        left += vals
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Selected preprocessing operator family (%)")
    ax2.set_title("(b) Selected Phys18 operator families (v2)", pad=10, fontsize=11.0)
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, bbox_to_anchor=(0.48, -0.14), fontsize=8.5)
    ax2.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    # Right-side tier annotations
    ax2.text(102.0, np.mean(y[:8]), "Core 8\nsources", va="center", ha="left", fontsize=8.5, fontweight="bold", color=PAL["navy"])
    ax2.text(102.0, np.mean(y[8:12]), "Stress 4\nsources", va="center", ha="left", fontsize=8.5, fontweight="bold", color=PAL["terra"])
    ax2.text(102.0, y[-1], "Zero-drift\ncontrols", va="center", ha="left", fontsize=8.5, fontweight="bold", color=PAL["steel"])

    fig.subplots_adjust(left=0.19, right=0.91, top=0.92, bottom=0.22, wspace=0.14)
    _save_fig(fig, "figS2_gate_and_operator_mechanism")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=pathlib.Path, default=FIG_DIR)
    parser.add_argument("--wheat-dir", type=pathlib.Path, default=WHEAT_DIR)
    args = parser.parse_args()
    for name in ("nirs_intact.xlsx", "nirs_milled.xlsx"):
        if not (args.wheat_dir / name).is_file():
            parser.error(f"Missing {args.wheat_dir / name}; see the review bundle README.")
    FIG_DIR = args.outdir
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1_pipeline()
    make_fig2_benchmark()
    make_fig3_external()
    make_fig4_ablation()
    make_fig5_wheat_spectra(args.wheat_dir)
    make_fig6_identifiability()
    make_figS1_pool_stability()
    make_figS2_gate_and_operator_mechanism()
    print("Generated all 6 main + 2 supplementary unified-palette figures in", FIG_DIR)
