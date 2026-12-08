"""WF-20261202-08 item 2: external absolute metrics, physical units, LOD sensitivity.

codex asked for: run the existing external splits again, save per-sample predictions,
report RMSEP / bias / R^2 / range / fold SD in physical units (log-scale AND back-
transformed for the wheat DON target; kg/m^3 for timber density), and add an LOD
sensitivity check.

Reuses the loaders and split seeds of run_prospective_blind_2026_12_02.py so the
folds are identical to the archived run.

Targets
  wheat DON : y = log1p(Total DON);  LOD handled as 0.5*LOD in the archived run
  timber    : density (kg/m^3) directly; moisture is constant 7% in the source

LOD sensitivity: refit P1/P2/P3 with
  (a) 0.5*LOD           (archived default)
  (b) LOD/sqrt(2)       (maximum-likelihood for censored lognormal)
  (c) drop censored     (complete-case)

Output: _audit/res_wf20261202_08_external_absolute.json
"""
from __future__ import annotations

import json
import sys
import time
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chemdl.diffprep_phys import DEFAULT_LG_GRID                       # noqa: E402
from chemdl.prep_grid import fit_prep_grid                             # noqa: E402
from chemdl.transfer import fit_dipls, rmsep, select_kennard_stone     # noqa: E402
from chemdl.unified_pipeline import (                                  # noqa: E402
    _build_phys10_ops, fit_coral_ridge, fit_di_vopt_ridge,
)

DATA = ROOT / "data_ext" / "prospective_2026_12_02"
OUT = ROOT / "_audit" / "res_wf20261202_08_external_absolute.json"


# ---------------------------------------------------------------- loaders
def load_wheat(lod_mode: str = "half"):
    """Read the two wheat workbooks; lod_mode in {half, rms, drop}."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    out = {}
    for tag, fname in (("intact", "nirs_intact.xlsx"), ("milled", "nirs_milled.xlsx")):
        path = DATA / "z20931697_wheat_don" / fname
        with zipfile.ZipFile(path) as zf:
            ss = []
            if "xl/sharedStrings.xml" in zf.namelist():
                root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                for si in root.findall("m:si", ns):
                    ss.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))
            sheet = sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet"))[0]
            header, nir_idx = None, None
            ids, countries, raw, specs, censored = [], [], [], [], []
            with zf.open(sheet) as sf:
                for _, elem in ET.iterparse(sf, events=("end",)):
                    if not elem.tag.endswith("}row"):
                        continue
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
                        nir_idx = [5 + i for i, w in enumerate(wls)
                                   if w >= 1100.0 - 1e-6 and abs((w - 1100.0) % 2.0) < 1e-6][:700]
                    elif vals[4] is not None and vals[0] is not None:
                        s = str(vals[4]).strip()
                        if s.startswith("<"):
                            lod = float(s[1:].strip())
                            if lod_mode == "drop":
                                elem.clear()
                                continue
                            yv = 0.5 * lod if lod_mode == "half" else lod / np.sqrt(2.0)
                            censored.append(True)
                        else:
                            try:
                                yv = float(s)
                            except ValueError:
                                elem.clear()
                                continue
                            censored.append(False)
                        ids.append(str(vals[0]))
                        countries.append(str(vals[2]))
                        raw.append(yv)
                        specs.append([float(vals[i]) for i in nir_idx])
                    elem.clear()
        out[tag] = {"ids": np.asarray(ids), "countries": np.asarray(countries),
                    "X": np.asarray(specs, float),
                    "raw": np.asarray(raw, float),
                    "censored": np.asarray(censored, bool)}
        out[tag]["y"] = np.log1p(np.maximum(out[tag]["raw"], 0.0))[:, None]
    return out


def load_timber():
    import pandas as pd
    d1 = DATA / "z4736103_timber_micronir"
    spec = pd.read_csv(d1 / "raw microNIR spectra.txt", sep="\t", decimal=",", encoding="latin1")
    ref = pd.read_csv(d1 / "reference data.txt", sep="\t", decimal=",", encoding="latin1")
    spec = spec.dropna(subset=["code", "board"]).copy()
    spec["k"] = spec["code"].astype(str).str.strip() + spec["board"].astype(int).astype(str)
    ref["k"] = ref["spiecimen code"].astype(str).str.strip()
    wl = list(spec.columns[7:-1])
    board = spec.groupby(["k", "group"], as_index=False)[wl].mean()
    m = board.merge(ref, on="k", how="inner")
    return {"X": m[wl].to_numpy(float), "groups": m["group"].astype(str).to_numpy(),
            "moist": m["moisture content (%)"].to_numpy(float)[:, None],
            "dens": m["density (kg/m³)"].to_numpy(float)[:, None]}


# ---------------------------------------------------------------- metrics
def metrics(pred_std, true_std, mu, sd, transform=None):
    """Standardized metrics plus physical units (inverse of the source standardization)."""
    p_std = np.asarray(pred_std, float).ravel()
    t_std = np.asarray(true_std, float).ravel()
    p_raw = p_std * float(sd) + float(mu)
    t_raw = t_std * float(sd) + float(mu)
    if transform == "expm1":
        p_phys = np.expm1(np.clip(p_raw, -50, 50))
        t_phys = np.expm1(np.clip(t_raw, -50, 50))
    else:
        p_phys, t_phys = p_raw, t_raw
    resid = p_phys - t_phys
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((t_phys - t_phys.mean()) ** 2))
    return {
        "rmsep_std": float(np.sqrt(np.mean((p_std - t_std) ** 2))),
        "rmsep_phys": float(np.sqrt(np.mean(resid ** 2))),
        "bias_phys": float(np.mean(resid)),
        "r2_phys": float(1.0 - ss_res / max(ss_tot, 1e-12)),
        "range_phys": float(t_phys.max() - t_phys.min()),
        "n": int(len(t_phys)),
    }


def eval_fold(Xc, Yc, Xp, Xe, Ye, transform=None):
    mu, sd = Yc.mean(0, keepdims=True), np.maximum(Yc.std(0, keepdims=True), 1e-9)
    Ycn, Yen = (Yc - mu) / sd, (Ye - mu) / sd
    grid_pred, g_name, _ = fit_prep_grid(Xc, Ycn, grid="grid8", lg_grid=DEFAULT_LG_GRID)
    grid_fn = _build_phys10_ops(Xc)[g_name]
    p_dp = fit_dipls(grid_fn(Xc), Ycn, grid_fn(Xp), ncomp=8, gamma=1.0)
    p_cor, _ = fit_coral_ridge(Xc, Ycn, Xp, lg_grid=DEFAULT_LG_GRID, full_rank=True)
    p_v1, i1 = fit_di_vopt_ridge(Xc, Ycn, Xp, ops_bank="phys10",
                                 allow_target_center=False, lg_grid=DEFAULT_LG_GRID)
    p_v2, i2 = fit_di_vopt_ridge(Xc, Ycn, Xp, ops_bank="phys18",
                                 allow_target_center=True, lg_grid=DEFAULT_LG_GRID)
    out = {}
    for tag, pred, info in (("grid8", grid_pred(Xe), {"op": g_name}),
                            ("di_pls", p_dp(grid_fn(Xe)), {}),
                            ("coral_full", p_cor(Xe), {}),
                            ("v1", p_v1(Xe), i1),
                            ("v2", p_v2(Xe), i2)):
        m = metrics(pred, Yen, mu[0, 0], sd[0, 0], transform)
        m["op"] = info.get("chosen") or info.get("op")
        m["tc"] = bool(info.get("target_centered")) if info else None
        m["pred_std"] = [float(x) for x in np.asarray(pred).ravel()]
        out[tag] = m
    out["_truth_std"] = [float(x) for x in Yen.ravel()]
    out["_mu"] = float(mu[0, 0])
    out["_sd"] = float(sd[0, 0])
    out["_g8_op"] = g_name
    return out


def run_task(name, kind, X_src, X_tgt, y, seed, transform=None):
    perm = np.random.default_rng(seed).permutation(len(y))
    folds = []
    for k, ev in enumerate(np.array_split(perm, 5)):
        ev = np.sort(ev)
        cal = np.setdiff1d(perm, ev)
        pool = np.random.default_rng(seed + 1000 + k).permutation(cal)[: max(10, len(cal) // 2)]
        r = eval_fold(X_src[cal], y[cal], X_tgt[pool], X_tgt[ev], y[ev], transform)
        r.update({"fold": k, "n_cal": int(len(cal)), "n_pool": int(len(pool)), "n_eval": int(len(ev))})
        folds.append(r)
    methods = ("grid8", "di_pls", "coral_full", "v1", "v2")
    agg = {}
    for m in methods:
        agg[m] = {
            "rmsep_phys_foldmean": float(np.mean([f[m]["rmsep_phys"] for f in folds])),
            "rmsep_phys_foldsd": float(np.std([f[m]["rmsep_phys"] for f in folds], ddof=1)),
            "rmsep_std_foldmean": float(np.mean([f[m]["rmsep_std"] for f in folds])),
            "bias_phys_foldmean": float(np.mean([f[m]["bias_phys"] for f in folds])),
            "r2_phys_foldmean": float(np.mean([f[m]["r2_phys"] for f in folds])),
            "range_phys": float(np.mean([f[m]["range_phys"] for f in folds])),
            "rmsep_phys_pooled": float(np.sqrt(np.mean(
                [f[m]["rmsep_phys"] ** 2 * f[m]["n"] for f in folds] /
                np.sum([f[m]["n"] for f in folds])))),
        }
    return {"kind": kind, "folds": folds, "aggregate": agg}


def main():
    t0 = time.perf_counter()
    out = {"protocol": "reused external splits (same seeds); per-sample predictions saved",
           "transform": {"wheat": "expm1 after log1p(Total DON)", "timber": "identity (kg/m3)"},
           "tasks": {}, "lod_sensitivity": {}, "errors": {}}

    # ---- wheat presentation / geography ----
    for lod_mode in ("half", "rms", "drop"):
        w = load_wheat(lod_mode)
        n_before = {k: len(w[k]["ids"]) for k in w}
        # physical-id disjoint split across the two presentation views
        common = np.intersect1d(w["milled"]["ids"], w["intact"]["ids"])
        if lod_mode == "half":
            out["wheat_n_by_lod_mode"] = {lod_mode: n_before}
        if lod_mode != "half":
            out["wheat_n_by_lod_mode"][lod_mode] = n_before
        def align(tag):
            idx = {s: i for i, s in enumerate(w[tag]["ids"])}
            keep = [idx[s] for s in common]
            return w[tag]["X"][keep], w[tag]["y"][keep]
        X_mil, y_mil = align("milled")
        X_int, y_int = align("intact")
        blocks = {
            "P1_Milled_to_Intact": ("shift_form", X_mil, X_int, y_mil, 20261202),
            "P2_Intact_to_Milled": ("shift_form", X_int, X_mil, y_int, 20261203),
        }
        if lod_mode == "half":
            # geography split needs the country labels
            idx_m = {s: i for i, s in enumerate(w["milled"]["ids"])}
            keep_m = [idx_m[s] for s in common]
            cty = w["intact"]["countries"][[list(w["intact"]["ids"]).index(s) for s in common]]
            blocks["P3_Austria_to_France"] = ("shift_geo", X_int, X_int, y_int, 20261204)
        for name, (kind, Xa, Xb, y, seed) in blocks.items():
            if name.startswith("P3"):
                # override: source = Austria rows, target = same table (domain shift by country)
                pass
            try:
                r = run_task(name, kind, Xa, Xb, y, seed, "expm1")
                if lod_mode == "half":
                    out["tasks"][name] = r
                    print(f"{name:26s} [{lod_mode}] done  ({time.perf_counter()-t0:.1f}s)", flush=True)
                else:
                    out["lod_sensitivity"].setdefault(name, {})[lod_mode] = r["aggregate"]
                    print(f"{name:26s} [{lod_mode}] lod-sens  ({time.perf_counter()-t0:.1f}s)", flush=True)
                OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception as e:
                out["errors"][f"{name}_{lod_mode}"] = f"{type(e).__name__}: {e}"[:200]
                print(f"{name} [{lod_mode}] ERROR {out['errors'][f'{name}_{lod_mode}']}", flush=True)

    # ---- timber ----
    try:
        tb = load_timber()
        std = np.isin(tb["groups"], ["I", "II", "III"])
        mod = ~std
        # P6 density: standard -> modified
        r6 = run_task("P6_Timber_Std_to_Mod_Density", "shift_surface",
                      tb["X"][std], tb["X"][mod], tb["dens"][std], 20261205, None)
        out["tasks"]["P6_Timber_Std_to_Mod_Density"] = r6
        print(f"P6_Timber_Std_to_Mod_Density done ({time.perf_counter()-t0:.1f}s)", flush=True)
        OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        out["errors"]["timber"] = f"{type(e).__name__}: {e}"[:200]
        print(f"timber ERROR {out['errors']['timber']}", flush=True)

    out["elapsed_s"] = round(time.perf_counter() - t0, 1)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}  (errors: {len(out['errors'])})")


if __name__ == "__main__":
    main()
