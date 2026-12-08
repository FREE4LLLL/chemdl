"""WF-20261202-08 item 4a: native SIC coverage diagnostics on the 155 frozen folds.

codex / antigravity protocol (WF-20261202-08-method-protocol.md §1.2):
report, per fold and per operator,
  (i)   full-column-rank fraction  rank(A_s) == L
  (ii)  condition number kappa(A_s)
  (iii) residual-dof fraction  df_resid = n_s - r - 1 >= 5

Native SIC uses the ordinary inverse (A_s^T A_s)^{-1}, which requires rank(A_s) = L.
In NIR, L (hundreds of channels) almost always exceeds n_s, so this diagnostic is
expected to show the native form is unusable and that a PCA-truncated adapted form
is needed.

Output: _audit/res_wf20261202_08_sic_coverage.json
"""
from __future__ import annotations

import json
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
)
from _audit.wf20261201_03_risk_ablation_full import (                 # noqa: E402
    IID_KINDS, SOURCE_GROUPS, load_tasks, read_accepted,
)

T3 = ROOT / "_audit" / "res_t3_unified_31tasks_2026_12_01.json"
FROZEN = ROOT / "_audit" / "corn_physical_split_2026_11_30.json"
OUT = ROOT / "_audit" / "res_wf20261202_08_sic_coverage.json"
DF_MIN = 5


def diagnose(Ac):
    """Rank / condition / dof diagnostics for one standardized design matrix."""
    n, L = Ac.shape
    S = np.linalg.svd(Ac, compute_uv=False)
    tol = max(n, L) * np.finfo(float).eps * (S[0] if S.size else 1.0)
    rank = int((S > tol).sum())
    kappa = float(S[0] / S[-1]) if S.size and S[-1] > 0 else float("inf")
    return {"n": int(n), "L": int(L), "rank": rank,
            "full_rank": bool(rank == L),
            "rank_deficit": int(L - rank),
            "kappa": kappa,
            "df_resid": int(n - rank - 1),
            "df_ok": bool(n - rank - 1 >= DF_MIN)}


def main():
    archive = read_accepted(T3)
    frozen = read_accepted(FROZEN)
    plans = load_tasks(archive, frozen, False)

    out = {"protocol": "native SIC preconditions on the 155 frozen folds",
           "df_min": DF_MIN,
           "definition": {"full_rank": "rank(A_s) == L with tol = max(n,L)*eps*S[0]",
                          "kappa": "S[0] / S[-1] (inf when the smallest is 0)",
                          "df_resid": "n - rank - 1, threshold >= 5"},
           "tasks": {}, "errors": {}}
    t0 = time.perf_counter()

    for name, task in plans.items():
        try:
            archived, Xc, Yc, Xt, Yt, splits = task
            per_fold = []
            for fold, (cal_i, pool, ev, _p) in enumerate(splits):
                Xcal = Xc[cal_i]
                Ycal = Yc[cal_i]
                ymu = Ycal.mean(0, keepdims=True)
                ysd = np.clip(Ycal.std(0, keepdims=True), 1e-9, None)
                Yn = (Ycal - ymu) / ysd
                # diagnose on the raw design and on a representative operator
                raw = diagnose((Xcal - Xcal.mean(0, keepdims=True)) /
                               max(float(np.sqrt(((Xcal - Xcal.mean(0, keepdims=True)) ** 2)
                                                 .sum(1).mean())), 1e-12))
                ops = {}
                for op_name, op_fn in _build_phys10_ops(Xcal).items():
                    cal = _fit_isotropic_calibration(op_fn(Xcal), Yn)
                    d = diagnose(cal["Ac"])
                    # PCA-truncation rank that the adapted form would use
                    s2 = cal["S"] ** 2
                    cum = np.cumsum(s2) / max(float(s2.sum()), 1e-12)
                    r99 = int(np.searchsorted(cum, 0.99) + 1)
                    r_cap = min(int(0.5 * len(Ycal)), r99)
                    d["r99"] = int(r99)
                    d["r_adapted"] = int(max(1, r_cap))
                    d["df_adapted_ok"] = bool(len(Ycal) - d["r_adapted"] - 1 >= DF_MIN)
                    ops[op_name] = d
                per_fold.append({"fold": fold, "n_cal": int(len(cal_i)),
                                 "raw": raw, "ops": ops})
            nf = len(per_fold)
            out["tasks"][name] = {
                "kind": archived["kind"],
                "source": SOURCE_GROUPS.get(name) if archived["kind"] not in IID_KINDS else None,
                "n_folds": nf,
                "raw_full_rank": int(sum(f["raw"]["full_rank"] for f in per_fold)),
                "raw_df_ok": int(sum(f["raw"]["df_ok"] for f in per_fold)),
                "raw_kappa_median": float(np.median([f["raw"]["kappa"] for f in per_fold])),
                "adapted_df_ok": int(sum(
                    1 for f in per_fold if all(o["df_adapted_ok"] for o in f["ops"].values()))),
                "folds": per_fold,
            }
            print(f"{name:30s} raw_full_rank={out['tasks'][name]['raw_full_rank']}/{nf} "
                  f"raw_df_ok={out['tasks'][name]['raw_df_ok']}/{nf} "
                  f"adapted_df_ok={out['tasks'][name]['adapted_df_ok']}/{nf}", flush=True)
            OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            out["errors"][name] = f"{type(e).__name__}: {e}"[:200]
            print(f"{name}: ERROR {out['errors'][name]}", flush=True)

    # aggregate
    nf_tot = sum(v["n_folds"] for v in out["tasks"].values())
    out["summary"] = {
        "n_tasks": len(out["tasks"]), "n_folds": nf_tot,
        "raw_full_rank_folds": int(sum(v["raw_full_rank"] for v in out["tasks"].values())),
        "raw_df_ok_folds": int(sum(v["raw_df_ok"] for v in out["tasks"].values())),
        "adapted_df_ok_folds": int(sum(v["adapted_df_ok"] for v in out["tasks"].values())),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    s = out["summary"]
    print(f"\n=== summary ===")
    print(f"folds            : {s['n_folds']}")
    print(f"raw full-rank    : {s['raw_full_rank_folds']}/{s['n_folds']}")
    print(f"raw df_resid>=5  : {s['raw_df_ok_folds']}/{s['n_folds']}")
    print(f"adapted df ok    : {s['adapted_df_ok_folds']}/{s['n_folds']}")
    print(f"wrote {OUT}  ({s['elapsed_s']}s, errors: {len(out['errors'])})")


if __name__ == "__main__":
    main()
