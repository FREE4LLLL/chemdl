"""WF-20261202-08 arm 1: same-pool attribution across Grid8 / Phys10 / Phys18.

Ten arms on identical frozen splits, identical gamma path, identical tie-break:

  pure PRESS (eta=0, TC off):
    g8_press     Grid8   bank, source Allen-PRESS only
    p10_press    Phys10  bank, source Allen-PRESS only
    p18_press    Phys18  bank, source Allen-PRESS only

  PRESS + Eq.(2) variance term (eta=0, TC off):
    g8_var       Grid8   bank, L_s + sig2*[v_p - v_s]+
    p10_var      Phys10  bank
    p18_var      Phys18  bank

  Phys18 + Eq.(2), full 2x2 of the two gates:
    p18_var_e0_t0   eta=0            TC off
    p18_var_e1_t0   eta searched     TC off
    p18_var_e0_t1   eta=0            TC on (gated)
    p18_var_e1_t1   eta searched     TC on (gated)   == explicit v2

`--check` runs only Corn + two representative tasks to reproduce the archived
endpoints before the 155-fold expansion.

Output: _audit/res_wf20261202_08_attribution[_check].json
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chemdl.diffprep_phys import DEFAULT_LG_GRID                      # noqa: E402
from chemdl.unified_pipeline import (                                 # noqa: E402
    _build_phys10_ops, _build_phys18_ops, _fit_isotropic_calibration,
    _isotropic_loo_path, _isotropic_projected_coefficients,
    _isotropic_target_variance, fit_di_vopt_ridge,
)
from _audit.wf20261201_03_risk_ablation_full import (                 # noqa: E402
    IID_KINDS, SOURCE_GROUPS, load_tasks, read_accepted,
)

T3 = ROOT / "_audit" / "res_t3_unified_31tasks_2026_12_01.json"
FROZEN = ROOT / "_audit" / "corn_physical_split_2026_11_30.json"
# archived endpoints to reproduce before expanding
ARCH_T3 = ROOT / "_audit" / "res_t3_unified_31tasks_2026_12_01.json"
ARCH_4ARM = ROOT / "_audit" / "res_wf20261202_02_four_arm.json"

BANK_BUILDERS = {
    "grid8": lambda Xc: {k: v for k, v in _build_phys10_ops(Xc).items()
                         if k not in ("emsc_reg", "rnv")},
    "phys10": _build_phys10_ops,
    "phys18": _build_phys18_ops,
}


def w1(a, b):
    a, b = np.sort(np.ravel(a)), np.sort(np.ravel(b))
    g = np.unique(np.concatenate([a, b]))
    if len(g) < 2:
        return 0.0
    ca = np.searchsorted(a, g, side="right") / len(a)
    cb = np.searchsorted(b, g, side="right") / len(b)
    return float(np.trapezoid(np.abs(ca - cb), g))


def score_pool(Xc, Yc, Xp, bank, grid, use_variance):
    """Enumerate the bank x grid; return the winner under the requested score."""
    ymu, ysd = Yc.mean(0, keepdims=True), np.clip(Yc.std(0, keepdims=True), 1e-9, None)
    Yn = (Yc - ymu) / ysd
    n = len(Yn)
    cands = []
    states = {}
    for op_name, op_fn in BANK_BUILDERS[bank](Xc).items():
        cal = _fit_isotropic_calibration(op_fn(Xc), Yn)
        S2, S, UtY = cal["S2"], cal["S"], cal["UtY"]
        Zp = ((op_fn(Xp) - cal["zm"]) / cal["zs"]) @ cal["Vh"].T
        pool_sq = np.mean(Zp * Zp, axis=0)
        rows = []
        for mse_loo, vc, lg, _fit in _isotropic_loo_path(cal, grid):
            rec = {"op": op_name, "lg": float(lg), "mse_loo": mse_loo, "vc": vc}
            if use_variance:
                rec["vt"] = float(_isotropic_target_variance(pool_sq, S2, n, lg).mean())
            rows.append(rec)
        # sig2 is per-operator (each operator's own PRESS minimum), matching
        # res_wf20261202_02_four_arm.json's select_candidates.
        best_loo = min(rows, key=lambda r: r["mse_loo"])
        sig2 = best_loo["mse_loo"] / (1.0 + best_loo["vc"])
        for r in rows:
            r["score"] = (r["mse_loo"] + sig2 * max(0.0, r["vt"] - r["vc"])
                          if use_variance else r["mse_loo"])
        cands.extend(rows)
        states[op_name] = cal
    win = min(cands, key=lambda c: (c["score"], c["mse_loo"], c["op"], c["lg"]))
    return win, states[win["op"]], (ymu, ysd), len(cands)


def predict_from(cal, lg, X_eval, op_fn, ymu, ysd):
    """Return the STANDARDIZED prediction (same scale as the archived arms).

    fit_di_vopt_ridge is given already-standardized responses and returns
    predictions on that same scale, so the comparison here must not rescale
    back to original units.
    """
    coef = 1.0 / (cal["S2"] + math.exp(lg))
    W = cal["Vh"].T @ _isotropic_projected_coefficients(cal["S"], coef, cal["UtY"])
    Ze = (op_fn(X_eval) - cal["zm"]) / cal["zs"]
    return Ze @ W


def main():
    check = "--check" in sys.argv
    archive = read_accepted(T3)
    frozen = read_accepted(FROZEN)
    plans = load_tasks(archive, frozen, False)

    if check:
        keep = ("Corn_phys_m5_to_mp5", "PeakForage_CP", "S1_IDRC16_Wheat_A_to_B")
        plans = {k: v for k, v in plans.items()
                 if k in ("Corn_phys_m5_to_mp5", "PeaForage_CP", "S1_IDRC16_Wheat_A_to_B")}
        print(f"[check mode] tasks: {list(plans)}")

    tag = "_check" if check else ""
    outp = ROOT / "_audit" / f"res_wf20261202_08_attribution{tag}.json"
    prior = {}
    if outp.exists():
        try:
            prior = json.loads(outp.read_text(encoding="utf-8")).get("tasks", {})
            print(f"[resume] {len(prior)} tasks already done", flush=True)
        except Exception:
            prior = {}

    arms = ("g8_press", "p10_press", "p18_press",
            "g8_var", "p10_var", "p18_var",
            "p18_var_e0_t0", "p18_var_e1_t0", "p18_var_e0_t1", "p18_var_e1_t1")
    out = {"protocol": "frozen T3 splits; identical gamma path and tie-break",
           "gamma_grid": [float(x) for x in DEFAULT_LG_GRID],
           "arms": {
               "g8_press": "Grid8 + source PRESS", "p10_press": "Phys10 + source PRESS",
               "p18_press": "Phys18 + source PRESS",
               "g8_var": "Grid8 + Eq.(2) variance term", "p10_var": "Phys10 + Eq.(2)",
               "p18_var": "Phys18 + Eq.(2)",
               "p18_var_e0_t0": "Phys18 + Eq.(2), eta=0, TC off",
               "p18_var_e1_t0": "Phys18 + Eq.(2), eta searched, TC off",
               "p18_var_e0_t1": "Phys18 + Eq.(2), eta=0, TC on (gated)",
               "p18_var_e1_t1": "Phys18 + Eq.(2), eta searched, TC on (gated) = explicit v2"},
           "tasks": {}, "errors": {}}

    for name, task in plans.items():
        if name in prior:
            out["tasks"][name] = prior[name]
            print(f"{name:28s} [cached]", flush=True)
            continue
        t0 = time.perf_counter()
        try:
            archived, Xc, Yc, Xt, Yt, splits = task
            kind = archived["kind"]
            rows = {a: [] for a in arms}
            picks = {a: [] for a in arms}
            for fold, (cal_i, pool, ev, _p) in enumerate(splits):
                Xcal, Ycal = Xc[cal_i], Yc[cal_i]
                Xp, Xe = Xt[pool], Xt[ev]
                ymu = Ycal.mean(0, keepdims=True)
                ysd = np.clip(Ycal.std(0, keepdims=True), 1e-9, None)
                Yen = (Yt[ev] - ymu) / ysd

                for bank, tag in (("grid8", "g8"), ("phys10", "p10"), ("phys18", "p18")):
                    ops = BANK_BUILDERS[bank](Xcal)
                    for use_var, suffix in ((False, "press"), (True, "var")):
                        win, cal_state, (m0, s0), n_c = score_pool(
                            Xcal, Ycal, Xp, bank, DEFAULT_LG_GRID, use_var)
                        pred = predict_from(cal_state, win["lg"], Xe, ops[win["op"]], m0, s0)
                        arm = f"{tag}_{suffix}"
                        rows[arm].append(float(np.sqrt(np.mean((pred - Yen) ** 2))))
                        picks[arm].append({"op": win["op"], "lg": win["lg"], "n_cand": n_c})

                # the 2x2 gate grid on Phys18 + Eq.(2).
                # e0_t0 is identical to the p18_var arm already computed above
                # (same bank, same Eq.(2) score, eta=0, TC off) -> reuse, do not refit.
                rows["p18_var_e0_t0"].append(rows["p18_var"][-1])
                picks["p18_var_e0_t0"].append(dict(picks["p18_var"][-1]))
                cal_cache = {}          # one SVD per operator per fold, shared by the gate grid
                for eta_mode, e_tag in (("on", "e1"), ("off", "e0")):
                    for tc, t_tag in ((False, "t0"), (True, "t1")):
                        if e_tag == "e0" and t_tag == "t0":
                            continue
                        etas = (0.0,) if eta_mode == "off" else (0.25, 1.0, 4.0, 16.0, 64.0)
                        p, inf = fit_di_vopt_ridge(
                            Xcal, (Ycal - ymu) / ysd, Xp, ops_bank="phys18",
                            allow_target_center=tc, etas=etas,
                            lg_grid=DEFAULT_LG_GRID, return_artifacts=True,
                            _cal_cache=cal_cache)
                        arm = f"p18_var_{e_tag}_{t_tag}"
                        rows[arm].append(float(np.sqrt(np.mean((p(Xe) - Yen) ** 2))))
                        picks[arm].append({"op": inf.get("chosen"), "eta": inf.get("eta"),
                                           "tc": bool(inf.get("target_centered"))})

            means = {a: float(np.mean(v)) for a, v in rows.items()}
            base = means["g8_press"]
            out["tasks"][name] = {
                "kind": kind,
                "source": SOURCE_GROUPS.get(name) if kind not in IID_KINDS else None,
                "means": {a: round(v, 6) for a, v in means.items()},
                "vs_g8_press_pct": {a: round((v / base - 1) * 100, 3) for a, v in means.items()},
                "picks": picks,
                "sec": round(time.perf_counter() - t0, 1),
            }
            _tag = "_check" if check else ""
            _p = ROOT / "_audit" / f"res_wf20261202_08_attribution{_tag}.json"
            _p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"{name:28s} " + " ".join(
                f"{a.replace('p18_var_','')}:{out['tasks'][name]['vs_g8_press_pct'][a]:+.1f}%"
                for a in arms if a.startswith("p18_var_")), flush=True)
        except Exception as e:
            out["errors"][name] = f"{type(e).__name__}: {e}"[:200]
            print(f"{name}: ERROR {out['errors'][name]}", flush=True)

    tag = "_check" if check else ""
    p = ROOT / "_audit" / f"res_wf20261202_08_attribution{tag}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {p}  (errors: {len(out['errors'])})")

    # ---- endpoint reproduction check ----
    if check:
        print("\n=== endpoint check ===")
        t3 = json.loads(ARCH_T3.read_text(encoding="utf-8"))
        four = json.loads(ARCH_4ARM.read_text(encoding="utf-8"))
        for name in out["tasks"]:
            m = out["tasks"][name]["means"]
            t3r = (t3.get("corn_physical_split") or {}).get(name) or (t3.get("tasks_31") or {}).get(name)
            f4 = (four.get("tasks") or {}).get(name)
            print(f"  {name}")
            if t3r:
                print(f"    grid8: mine={m['g8_press']:.4f}  archived={t3r['means'].get('grid8'):.4f}")
                print(f"    v2   : mine={m['p18_var_e1_t1']:.4f}  archived={t3r['means'].get('v2'):.4f}")
            if f4:
                print(f"    P10 A: mine={m['p10_press']:.4f}  archived={f4['mean_rmsep'].get('A'):.4f}")
                print(f"    P10 B: mine={m['p10_var']:.4f}  archived={f4['mean_rmsep'].get('B'):.4f}")


if __name__ == "__main__":
    main()
