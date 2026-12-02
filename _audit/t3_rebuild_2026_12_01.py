"""T3 rebuild (WF-20261201-01): corrected 31-task main table + source-grouped summary.

Codex's four requirements:
  1) replace the two old Corn rows with the physical-sample-split rows (old kept for
     traceability) and verify the five folds are exclusive and cover all 80 samples
  2) register traceable data sources for all 25 drift tasks; abort if any is unmapped
  3) regenerate task-level AND source-equal-weight results from the SAME main table
     (v2 vs v1 / Grid8 / di-PLS, plus the sig2 ablation vs v1), report error ratios,
     W/T/L and tolerance, plus the six i.i.d. controls item by item
  4) emit corrected JSON, the command used, and verification output

No benchmark is re-run: every per-repeat record already lives in
res_t3_unified_31tasks_2026_12_01.json. The Corn physical rows come from the same
file (they were produced with the frozen folds).

Output: _audit/res_t3_rebuild_2026_12_01.json
"""
from __future__ import annotations

import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]

SRC = ROOT / "_audit" / "res_t3_unified_31tasks_2026_12_01.json"
FROZEN = ROOT / "_audit" / "corn_physical_split_2026_11_30.json"
OUT = ROOT / "_audit" / "res_t3_rebuild_2026_12_01.json"

METHODS = ("grid8", "di_pls", "coral", "v1", "v1_m100", "v1_srcmse", "v2")
TOL = 0.005          # a task counts as a tie when |ratio-1| <= 0.5%

# ---------------------------------------------------------------- source map
# Every key below was traced to the loader in bench_routeC_blind_sml_2026_11_28.py
# or bench_head2head_2026_11_30.py; see the "evidence" column in the report.
SOURCE_GROUPS = {
    # -- 15 unified (head2head) --
    "Corn_m5_to_mp5": "Corn", "Corn_m5_to_mp6": "Corn",          # old rows (traceability)
    "Corn_phys_m5_to_mp5": "Corn", "Corn_phys_m5_to_mp6": "Corn",  # main table
    "Tablets_X1_to_X2": "Tablets",
    "CRAW_Wheat_Moist": "CRAW_Wheat", "CRAW_Wheat_Prot": "CRAW_Wheat",
    "PeaForage_CP": "PeaForage", "PeaForage_ADF": "PeaForage", "PeaForage_NDF": "PeaForage",
    "AustrianSoil_SOC": "AustrianSoil", "AustrianSoil_TN": "AustrianSoil",
    "Melamine_R568_R862": "Melamine",
    "S1_IDRC16_Wheat_A_to_B": "IDRC16", "S2_IDRC16_Wheat_A_to_C": "IDRC16",
    "M1_NeoSpectra_NEO1_to_NEO4": "NeoSpectra",
    "L4_Melamine_R562_to_R861": "Melamine",
    # -- added 2026-12-01: the 10 tasks that were missing from the old dict --
    # CRAW Barley  (craw/Protein|Moisture/Barley_*_CRAW.csv)
    "CRAW_Barley_Moist": "CRAW_Barley", "CRAW_Barley_Prot": "CRAW_Barley",
    # NeoSpectra   (neospectra_blind_holdout_parsed.npz, NEO5->NEO6)
    "M2_NeoSpectra_NEO5_to_NEO6": "NeoSpectra",
    # CRAW Maize   (Maize_sensAIfood_Protein_549_NIRS5000_CRAW.csv)
    "M3_CRAW_Maize_Prot_Temp": "CRAW_Maize",
    # Milk         (Trans_Tot_*, grouped by Cow_ID)
    "M4_Milk_Fat_CrossCow": "Milk", "M5_Milk_Prot_CrossCow": "Milk",
    # AustrianSoil (R3_AustrianSoil_Pre21toPost21__pH_CaCl2)
    "L1_AustrianSoil_pH_Temp": "AustrianSoil",
    # CRAW Wheat   (Moisture_3305 / Protein_5046 + Protein_500_XDS)
    "L2_CRAW_Wheat_Moist_Temp": "CRAW_Wheat",
    "L3_CRAW_Wheat_5000_to_XDS": "CRAW_Wheat",
    # Mango        (Mango Cal -> Test1)
    "L5_Mango_Cal_to_Test1": "Mango",
}

# task name -> (physical-sample-split row that replaces it)
CORN_REPLACEMENT = {
    "Corn_m5_to_mp5": "Corn_phys_m5_to_mp5",
    "Corn_m5_to_mp6": "Corn_phys_m5_to_mp6",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ratio_stats(cand: list[float], ref: list[float]) -> dict:
    """Per-task paired comparison on the same folds."""
    c, r = np.asarray(cand, float), np.asarray(ref, float)
    assert c.shape == r.shape
    rat = c / np.clip(r, 1e-12, None)
    w = int(np.sum(rat < 1 - TOL))
    l = int(np.sum(rat > 1 + TOL))
    t = int(len(rat) - w - l)
    out = {"n": int(len(rat)), "wins": w, "ties": t, "losses": l,
           "geom_ratio": float(np.exp(np.mean(np.log(np.clip(rat, 1e-12, None))))),
           "median_pct": float((np.median(rat) - 1) * 100)}
    if len(rat) >= 6 and np.any(rat != 1.0):
        try:
            out["wilcoxon_p"] = float(wilcoxon(rat, np.ones_like(rat)).pvalue)
        except Exception:
            out["wilcoxon_p"] = None
    else:
        out["wilcoxon_p"] = None
    return out


def main() -> None:
    src = json.loads(SRC.read_text(encoding="utf-8"))
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))["frozen_folds"]

    # ---- 1. split tasks, swap in the physical Corn rows ----
    tasks = src["tasks_31"]
    phys = src["corn_physical_split"]

    iid_names = [n for n, v in tasks.items() if "iid" in str(v.get("kind", "")).lower()]
    shift_names = [n for n in tasks if n not in iid_names]
    assert len(iid_names) == 6, iid_names
    assert len(shift_names) == 25, len(shift_names)

    rebuilt: dict[str, dict] = {}
    replaced: list[dict] = []
    for name in shift_names:
        if name in CORN_REPLACEMENT:
            new_name = CORN_REPLACEMENT[name]
            row = phys[new_name]
            rebuilt[new_name] = {"kind": "corn_phys_split", "means": row["means"],
                                 "repeats": row["repeats"], "replaces": name}
            replaced.append({"old": name, "new": new_name,
                             "old_means": tasks[name]["means"],
                             "new_means": row["means"]})
        else:
            rebuilt[name] = tasks[name]
    assert len(rebuilt) == 25, len(rebuilt)

    # ---- 2. source mapping must cover every drift task ----
    unmapped = [n for n in rebuilt if n not in SOURCE_GROUPS]
    if unmapped:
        raise SystemExit(f"UNMAPPED DRIFT TASKS (aborting): {unmapped}")
    stale = [k for k in SOURCE_GROUPS if k not in rebuilt]

    # ---- fold exclusivity (Corn physical) ----
    folds = [set(map(int, f)) for f in frozen]
    cover = set().union(*folds)
    overlap_pairs = sum(1 for a, b in itertools.combinations(range(len(folds)), 2)
                        if folds[a] & folds[b])

    # ---- 3. task-level and source-grouped comparisons ----
    def per_task_series(d: dict[str, dict], method: str) -> dict[str, np.ndarray]:
        return {n: np.asarray([rep[method] for rep in d[n]["repeats"]], float)
                for n in d}

    def task_level(d, cand, ref):
        cs, rs = per_task_series(d, cand), per_task_series(d, ref)
        names = [n for n in d if cand in d[n]["means"] and ref in d[n]["means"]]
        c = [float(np.mean(cs[n])) for n in names]
        r = [float(np.mean(rs[n])) for n in names]
        return ratio_stats(c, r), names

    def source_level(d, cand, ref):
        cs, rs = per_task_series(d, cand), per_task_series(d, ref)
        groups: dict[str, list[str]] = {}
        for n in d:
            groups.setdefault(SOURCE_GROUPS[n], []).append(n)
        gc, gr, used = [], [], []
        for g, names in sorted(groups.items()):
            names = [n for n in names if cand in d[n]["means"]]
            if not names:
                continue
            gc.append(float(np.mean([np.mean(cs[n]) for n in names])))
            gr.append(float(np.mean([np.mean(rs[n]) for n in names])))
            used.append(g)
        st = ratio_stats(gc, gr)
        st["n_groups"] = len(used)
        st["groups"] = used
        return st

    def source_level_logratio(d, cand, ref):
        """Codex's convention: per-task ratio of fold-averaged RMSEP -> mean log
        ratio inside each source -> equal weight across sources."""
        groups: dict[str, list[str]] = {}
        for n in d:
            groups.setdefault(SOURCE_GROUPS[n], []).append(n)
        lr, used = [], []
        for g, names in sorted(groups.items()):
            names = [n for n in names if cand in d[n]["means"] and ref in d[n]["means"]]
            if not names:
                continue
            per_task = [float(np.mean([r[cand] for r in d[n]["repeats"]])) /
                        max(float(np.mean([r[ref] for r in d[n]["repeats"]])), 1e-12)
                        for n in names]
            lr.append(float(np.mean(np.log(np.clip(per_task, 1e-12, None)))))
            used.append(g)
        lr = np.asarray(lr, float)
        geom = float(np.exp(lr.mean())) if len(lr) else float("nan")
        w = int(np.sum(lr < np.log(1 - TOL)))
        l = int(np.sum(lr > np.log(1 + TOL)))
        out = {"n_groups": len(used), "groups": used,
               "wins": w, "ties": len(lr) - w - l, "losses": l,
               "geom_ratio": geom,
               "median_pct": float((np.exp(np.median(lr)) - 1) * 100)}
        if len(lr) >= 6 and np.any(lr != 0.0):
            try:
                out["wilcoxon_p"] = float(wilcoxon(lr, np.zeros_like(lr)).pvalue)
            except Exception:
                out["wilcoxon_p"] = None
        else:
            out["wilcoxon_p"] = None
        return out

    pairs = [("v2", "v1"), ("v2", "grid8"), ("v2", "di_pls"),
             ("v1_srcmse", "v1"), ("v1_m100", "v1")]
    task_cmp, src_cmp, src_log = {}, {}, {}
    for cand, ref in pairs:
        st, names = task_level(rebuilt, cand, ref)
        st["tasks"] = names
        task_cmp[f"{cand}_vs_{ref}"] = st
        src_cmp[f"{cand}_vs_{ref}"] = source_level(rebuilt, cand, ref)
        src_log[f"{cand}_vs_{ref}"] = source_level_logratio(rebuilt, cand, ref)

    # ---- i.i.d. controls, item by item ----
    iid_rows = {}
    for n in iid_names:
        row = tasks[n]
        base = row["means"]["grid8"]
        iid_rows[n] = {
            "kind": row.get("kind"),
            "grid8": row["means"]["grid8"],
            "per_method_pct_vs_grid8": {
                m: round((row["means"][m] / base - 1) * 100, 3)
                for m in METHODS if m in row["means"]
            },
        }
    worst = {}
    for m in METHODS:
        vals = [iid_rows[n]["per_method_pct_vs_grid8"].get(m) for n in iid_names]
        vals = [v for v in vals if v is not None]
        if vals:
            worst[m] = {"worst_pct": max(vals),
                        "worst_task": iid_names[int(np.argmax(vals))]}

    # ---- APF / UCT / Stage3 protocol compatibility ----
    protocol_notes = {
        "APF_Gu2026": "not re-run here: its GA selects 384 pipelines over a 3-dataset "
                      "split; adoptable only after porting its split indices",
        "UCT_LMIR": "reproduced separately (Python port + author duplex.m); its corn "
                    "numbers match Table 1 (0.224 vs 0.22) but it is a different task set",
        "Stage3": "K>0 arm; cannot share the K=0 protocol by construction",
        "matched_vs_unmatched": "all self-built configs and Grid8/di-PLS/CORAL share the "
                                "same frozen splits; APF/UCT/Stage3 need their own rows",
    }

    out = {
        "built_from": {"source": str(SRC), "source_sha256": sha256(SRC),
                       "frozen_folds": str(FROZEN), "frozen_sha256": sha256(FROZEN)},
        "command": "python _audit/t3_rebuild_2026_12_01.py",
        "protocol": {"tolerance": TOL, "tie_rule": "|ratio-1| <= tolerance",
                     "task_level": "mean over repeats per task, then paired across tasks",
                     "source_level": "mean over tasks within source, then paired across sources"},
        "verification": {
            "n_tasks_total": len(rebuilt) + len(iid_names),
            "n_drift": len(rebuilt),
            "n_iid": len(iid_names),
            "unique_names": len(set(list(rebuilt) + iid_names)),
            "unmapped": unmapped,
            "stale_source_keys": stale,
            "n_source_groups": len({SOURCE_GROUPS[n] for n in rebuilt}),
            "corn_fold_sizes": [len(f) for f in folds],
            "corn_fold_union": len(cover),
            "corn_fold_overlap_pairs": overlap_pairs,
            "corn_replaced": replaced,
        },
        "task_level_25_drift": task_cmp,
        "source_equal_weight": src_cmp,
        "source_equal_weight_logratio": src_log,
        "iid_controls": iid_rows,
        "iid_worst_per_method": worst,
        "protocol_notes": protocol_notes,
        "tasks_main_table": {
            **{n: {"kind": rebuilt[n]["kind"], "means": rebuilt[n]["means"],
                   "source": SOURCE_GROUPS[n], "role": "drift"} for n in rebuilt},
            **{n: {"kind": tasks[n].get("kind"), "means": tasks[n]["means"],
                   "source": None, "role": "iid_control"} for n in iid_names},
        },
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- console verification ----
    v = out["verification"]
    print("=== verification ===")
    print(f"  tasks: {v['n_drift']} drift + {v['n_iid']} iid = {v['n_tasks_total']} "
          f"(unique {v['unique_names']})")
    print(f"  unmapped drift tasks: {v['unmapped']} (must be empty)")
    print(f"  stale source keys:    {v['stale_source_keys']}")
    print(f"  source groups:        {v['n_source_groups']}")
    print(f"  corn folds: sizes={v['corn_fold_sizes']} union={v['corn_fold_union']} "
          f"overlap_pairs={v['corn_fold_overlap_pairs']}")
    print("\n=== task level (25 drift) ===")
    for k, st in task_cmp.items():
        print(f"  {k:22s} W{st['wins']}/T{st['ties']}/L{st['losses']} "
              f"geom={st['geom_ratio']:.4f} med={st['median_pct']:+.2f}% p={st['wilcoxon_p']}")
    print("\n=== source equal weight ===")
    for k, st in src_cmp.items():
        print(f"  {k:22s} n_grp={st['n_groups']:2d} W{st['wins']}/T{st['ties']}/L{st['losses']} "
              f"geom={st['geom_ratio']:.4f} p={st['wilcoxon_p']}")
    print("\n=== iid controls (worst over 6) ===")
    for m, w in worst.items():
        print(f"  {m:10s} worst {w['worst_pct']:+.2f}% on {w['worst_task']}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
