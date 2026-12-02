"""Prospective Unseen External Validation (2026-12-02).

Strictly pre-registered, zero-tuning, physical-sample-disjoint evaluation on two
brand-new CC-BY 4.0 Zenodo NIR datasets NEVER touched during algorithm design:
  1. Z-20931697: Wheat DON Intact & Milled NIR (Austria & France, LC-MS/MS Total DON)
     - NIR band 1100-2498 nm downsampled 4x (700 channels, step 2 nm), target = log1p(Total DON)
     - P1_WheatDON_Milled_to_Intact (5-fold physical Sample_ID-disjoint)
     - P2_WheatDON_Intact_to_Milled (5-fold physical Sample_ID-disjoint)
     - P3_WheatDON_Austria_to_France_Intact (cross-country, 5x 50/50 target split)
     - P4_WheatDON_Austria_iid_Intact (i.i.d. negative control, 5x 50/50 target split)
  2. Z-4736103: Glue-Laminated Timber MicroNIR (108 beech boards x 6 surface conditions, 125 ch)
     - Board-averaged spectra per physical lamella (specimen_key) for clean physical-unit independence
     - P5_Timber_Std_to_Mod_Moisture (groups I-III -> IV,V,XI, 5x 50/50 board split)
     - P6_Timber_Std_to_Mod_Density (groups I-III -> IV,V,XI, 5x 50/50 board split)
     - P7_Timber_Std_iid_Density (i.i.d. negative control on groups I-III, 5x board split)

Frozen methods:
  grid8, di_pls, coral_full, v1 (default), v2 (paper main), v2_resp (M-A experimental)

Outputs:
  _audit/prereg_prospective_2026_12_02.json (locked BEFORE fitting)
  _audit/res_prospective_blind_2026_12_02.json (final unblinded results)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chemdl.diffprep_phys import DEFAULT_LG_GRID
from chemdl.prep_grid import fit_prep_grid
from chemdl.transfer import fit_dipls, rmsep
from chemdl.unified_pipeline import _build_phys10_ops, fit_coral_ridge, fit_di_vopt_ridge


def _load_xlsx_wheat_don(path: Path):
    """Read Z-20931697 xlsx using stdlib only; return metadata list and NIR 1100-2498nm (700 ch)."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as zf:
        ss = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.findall("m:si", ns):
                ss.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))
        sheet = sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet"))[0]
        header = None
        nir_idx = None
        meta_rows = []
        spec_rows = []
        with zf.open(sheet) as sf:
            for _, elem in ET.iterparse(sf, events=("end",)):
                if elem.tag.endswith("}row"):
                    vals = []
                    for c in elem:
                        t = c.attrib.get("t")
                        v = c.find("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v")
                        if v is None:
                            vals.append(None)
                        elif t == "s":
                            vals.append(ss[int(v.text)])
                        else:
                            vals.append(v.text)
                    if header is None:
                        header = vals
                        wls = [float(x) for x in header[5:]]
                        # Standard NIR 1100.0 - 2498.0 nm, step 2.0 nm (700 channels)
                        nir_idx = [5 + i for i, w in enumerate(wls) if w >= 1100.0 - 1e-6 and abs((w - 1100.0) % 2.0) < 1e-6][:700]
                    else:
                        if vals[4] is not None and vals[0] is not None:
                            raw_y = str(vals[4]).strip()
                            if raw_y.startswith("<"):
                                y_val = 0.5 * float(raw_y[1:].strip())
                            else:
                                try:
                                    y_val = float(raw_y)
                                except ValueError:
                                    continue
                            meta_rows.append((str(vals[0]), str(vals[1]), str(vals[2]), y_val))
                            spec_rows.append([float(vals[i]) for i in nir_idx])
                    elem.clear()
    X = np.asarray(spec_rows, dtype=np.float64)
    y = np.log1p(np.maximum(np.asarray([m[3] for m in meta_rows], dtype=np.float64), 0.0))[:, None]
    ids = np.asarray([m[0] for m in meta_rows])
    countries = np.asarray([m[2] for m in meta_rows])
    return ids, countries, X, y


def _load_timber_micronir():
    d1 = ROOT / "data_ext" / "prospective_2026_12_02" / "z4736103_timber_micronir"
    spec = pd.read_csv(d1 / "raw microNIR spectra.txt", sep="\t", decimal=",", encoding="latin1")
    ref = pd.read_csv(d1 / "reference data.txt", sep="\t", decimal=",", encoding="latin1")
    spec = spec.dropna(subset=["code", "board"]).copy()
    spec["specimen_key"] = spec["code"].astype(str).str.strip() + spec["board"].astype(int).astype(str)
    ref["specimen_key"] = ref["spiecimen code"].astype(str).str.strip()
    wl_cols = list(spec.columns[7:-1])
    # Average replicate scans per physical board so each row is 1 independent physical board
    board_spec = spec.groupby(["specimen_key", "group"], as_index=False)[wl_cols].mean()
    merged = board_spec.merge(ref, on="specimen_key", how="inner")
    X = merged[wl_cols].to_numpy(dtype=np.float64)
    groups = merged["group"].astype(str).to_numpy()
    y_moist = merged["moisture content (%)"].to_numpy(dtype=np.float64)[:, None]
    y_dens = merged["density (kg/m³)"].to_numpy(dtype=np.float64)[:, None]
    return groups, X, y_moist, y_dens


def _eval_fold(Xc, Yc, Xp, Xe, Ye) -> dict:
    mu = Yc.mean(axis=0, keepdims=True)
    sd = np.maximum(Yc.std(axis=0, keepdims=True), 1e-9)
    Ycn, Yen = (Yc - mu) / sd, (Ye - mu) / sd

    grid_pred, g_name, _ = fit_prep_grid(Xc, Ycn, grid="grid8", lg_grid=DEFAULT_LG_GRID)
    grid_fn = _build_phys10_ops(Xc)[g_name]
    rec = {"grid8": float(rmsep(grid_pred(Xe), Yen))}

    p_dp = fit_dipls(grid_fn(Xc), Ycn, grid_fn(Xp), ncomp=8, gamma=1.0)
    rec["di_pls"] = float(rmsep(p_dp(grid_fn(Xe)), Yen))

    p_cor, _ = fit_coral_ridge(Xc, Ycn, Xp, lg_grid=DEFAULT_LG_GRID, full_rank=True)
    rec["coral_full"] = float(rmsep(p_cor(Xe), Yen))

    c_v1, c_v2 = {}, {}
    for tag, bank, tc, prot, cache in (
        ("v1", "phys10", False, "pca", c_v1),
        ("v2", "phys18", True, "pca", c_v2),
        ("v2_resp", "phys18", True, "response", c_v2),
    ):
        pred, inf = fit_di_vopt_ridge(
            Xc, Ycn, Xp, lg_grid=DEFAULT_LG_GRID, ops_bank=bank,
            allow_target_center=tc, target_center_protection=prot,
            di_margin=0.98, sig2_mode="loo_norm", return_artifacts=False,
            _cal_cache=cache,
        )
        rec[tag] = float(rmsep(pred(Xe), Yen))
        rec[tag + "_op"] = inf["chosen"]
        rec[tag + "_eta"] = float(inf["eta"])
        rec[tag + "_tc"] = bool(inf["target_centered"])
    return rec


def main():
    t0 = time.time()
    # 1. Lock pre-registration BEFORE touching any predictions
    prereg = {
        "date": "2026-12-02",
        "purpose": "Prospective unseen external validation on 2 brand-new CC-BY 4.0 Zenodo NIR datasets",
        "code_sha256": {
            "chemdl/unified_pipeline.py": hashlib.sha256((ROOT / "chemdl/unified_pipeline.py").read_bytes()).hexdigest(),
            "chemdl/diffprep_phys.py": hashlib.sha256((ROOT / "chemdl/diffprep_phys.py").read_bytes()).hexdigest(),
        },
        "datasets": {
            "Z-20931697": "https://doi.org/10.5281/zenodo.20931697 (CC-BY 4.0, Wheat DON Intact & Milled NIR, 1100-2498nm step 2nm = 700 ch, target=log1p(Total DON))",
            "Z-4736103": "https://doi.org/10.5281/zenodo.4736103 (CC-BY 4.0, Glue-Laminated Timber MicroNIR, 108 board-averaged spectra, 125 ch, targets=moisture/density)",
        },
        "methods": ["grid8", "di_pls", "coral_full", "v1", "v2", "v2_resp"],
        "tasks": [
            {"name": "P1_WheatDON_Milled_to_Intact", "kind": "shift_form", "seed": 20261202},
            {"name": "P2_WheatDON_Intact_to_Milled", "kind": "shift_form", "seed": 20261202},
            {"name": "P3_WheatDON_Austria_to_France_Intact", "kind": "shift_geo", "seed": 20261210},
            {"name": "P4_WheatDON_Austria_iid_Intact", "kind": "iid_prospective", "seed": 20261220},
            {"name": "P5_Timber_Std_to_Mod_Moisture", "kind": "shift_surface", "seed": 20261230},
            {"name": "P6_Timber_Std_to_Mod_Density", "kind": "shift_surface", "seed": 20261240},
            {"name": "P7_Timber_Std_iid_Density", "kind": "iid_prospective", "seed": 20261250},
        ],
    }
    prereg_path = ROOT / "_audit" / "prereg_prospective_2026_12_02.json"
    prereg_path.write_text(json.dumps(prereg, indent=2, ensure_ascii=False), encoding="utf-8")
    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    print(f"Locked pre-registration -> {prereg_path} (sha256={prereg_sha[:16]}...)", flush=True)

    # 2. Load data
    don_dir = ROOT / "data_ext" / "prospective_2026_12_02" / "z20931697_wheat_don"
    ids_i, ctry_i, X_int, y_int = _load_xlsx_wheat_don(don_dir / "nirs_intact.xlsx")
    ids_m, ctry_m, X_mil, y_mil = _load_xlsx_wheat_don(don_dir / "nirs_milled.xlsx")
    # Align by Sample_ID
    idx_m = {sid: i for i, sid in enumerate(ids_m)}
    common_i = [i for i, sid in enumerate(ids_i) if sid in idx_m]
    common_m = [idx_m[ids_i[i]] for i in common_i]
    X_int_a, X_mil_a, y_don_a, ctry_a = X_int[common_i], X_mil[common_m], y_int[common_i], ctry_i[common_i]

    t_groups, X_tim, y_moist, y_dens = _load_timber_micronir()
    std_mask = np.isin(t_groups, ["I", "II", "III"])
    mod_mask = ~std_mask

    methods = ("grid8", "di_pls", "coral_full", "v1", "v2", "v2_resp")
    results = {}

    def _run_paired_5fold(name, kind, X_src_all, X_tgt_all, y_all, seed):
        perm = np.random.default_rng(seed).permutation(len(y_all))
        folds = np.array_split(perm, 5)
        reps = []
        for k in range(5):
            ev = folds[k]
            cal = np.setdiff1d(perm, ev)
            pool = np.random.default_rng(seed + k).permutation(cal)[: max(20, len(cal) // 2)]
            r = _eval_fold(X_src_all[cal], y_all[cal], X_tgt_all[pool], X_tgt_all[ev], y_all[ev])
            r.update({"fold": k, "n_cal": len(cal), "n_pool": len(pool), "n_eval": len(ev)})
            reps.append(r)
        means = {m: round(float(np.mean([r[m] for r in reps])), 5) for m in methods}
        print(f"  {name:38s} [{kind:15s}] grid8={means['grid8']:.4f} di_pls={means['di_pls']:.4f} v1={means['v1']:.4f} v2={means['v2']:.4f} v2_resp={means['v2_resp']:.4f}", flush=True)
        results[name] = {"kind": kind, "means": means, "repeats": reps}

    def _run_disjoint_5rep(name, kind, Xc, Yc, Xt, Yt, seed):
        reps = []
        for s in range(5):
            perm = np.random.default_rng(seed + s).permutation(len(Yt))
            cut = len(Yt) // 2
            pool, ev = perm[:cut], perm[cut:]
            r = _eval_fold(Xc, Yc, Xt[pool], Xt[ev], Yt[ev])
            r.update({"seed": seed + s, "n_cal": len(Yc), "n_pool": len(pool), "n_eval": len(ev)})
            reps.append(r)
        means = {m: round(float(np.mean([r[m] for r in reps])), 5) for m in methods}
        print(f"  {name:38s} [{kind:15s}] grid8={means['grid8']:.4f} di_pls={means['di_pls']:.4f} v1={means['v1']:.4f} v2={means['v2']:.4f} v2_resp={means['v2_resp']:.4f}", flush=True)
        results[name] = {"kind": kind, "means": means, "repeats": reps}

    # Execute all 7 pre-registered tasks
    _run_paired_5fold("P1_WheatDON_Milled_to_Intact", "shift_form", X_mil_a, X_int_a, y_don_a, 20261202)
    _run_paired_5fold("P2_WheatDON_Intact_to_Milled", "shift_form", X_int_a, X_mil_a, y_don_a, 20261202)

    aus = ctry_a == "Austria"
    fra = ctry_a == "France"
    _run_disjoint_5rep("P3_WheatDON_Austria_to_France_Intact", "shift_geo", X_int_a[aus], y_don_a[aus], X_int_a[fra], y_don_a[fra], 20261210)

    aus_idx = np.where(aus)[0]
    aus_perm = np.random.default_rng(20261220).permutation(aus_idx)
    c_cut = int(0.6 * len(aus_perm))
    _run_disjoint_5rep("P4_WheatDON_Austria_iid_Intact", "iid_prospective", X_int_a[aus_perm[:c_cut]], y_don_a[aus_perm[:c_cut]], X_int_a[aus_perm[c_cut:]], y_don_a[aus_perm[c_cut:]], 20261220)

    _run_disjoint_5rep("P5_Timber_Std_to_Mod_Moisture", "shift_surface", X_tim[std_mask], y_moist[std_mask], X_tim[mod_mask], y_moist[mod_mask], 20261230)
    _run_disjoint_5rep("P6_Timber_Std_to_Mod_Density", "shift_surface", X_tim[std_mask], y_dens[std_mask], X_tim[mod_mask], y_dens[mod_mask], 20261240)

    std_idx = np.where(std_mask)[0]
    std_perm = np.random.default_rng(20261250).permutation(std_idx)
    s_cut = int(0.6 * len(std_perm))
    _run_disjoint_5rep("P7_Timber_Std_iid_Density", "iid_prospective", X_tim[std_perm[:s_cut]], y_dens[std_perm[:s_cut]], X_tim[std_perm[s_cut:]], y_dens[std_perm[s_cut:]], 20261250)

    # Summary
    shift_tasks = [v for v in results.values() if v["kind"] != "iid_prospective"]
    iid_tasks = {k: v for k, v in results.items() if v["kind"] == "iid_prospective"}
    summary = {
        "prospective_5_shift_geom_vs_grid8": {
            m: round(float(np.exp(np.mean([np.log(r["means"][m] / r["means"]["grid8"]) for r in shift_tasks]))), 4)
            for m in methods if m != "grid8"
        },
        "prospective_2_iid_pct_vs_grid8": {
            k: {m: round((v["means"][m] / v["means"]["grid8"] - 1.0) * 100.0, 2) for m in methods if m != "grid8"}
            for k, v in iid_tasks.items()
        },
    }
    summary["prospective_iid_worst_deg_pct"] = {
        m: max(v[m] for v in summary["prospective_2_iid_pct_vs_grid8"].values())
        for m in methods if m != "grid8"
    }

    out = {
        "prereg_sha256": prereg_sha,
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "tasks": results,
    }
    out_path = ROOT / "_audit" / "res_prospective_blind_2026_12_02.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== PROSPECTIVE BLIND SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved -> {out_path} ({out['elapsed_s']}s)")


if __name__ == "__main__":
    main()
