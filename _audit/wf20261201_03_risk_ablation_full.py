"""WF-20261201-03 matched-candidate ablation on the accepted T3 splits."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy.io
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from _audit.t3_rebuild_2026_12_01 import CORN_REPLACEMENT, FROZEN, SOURCE_GROUPS, SRC
from _audit.t3_unified_31tasks_2026_12_01 import (
    _p2d,
    corn_physical_split,
    perm_sha256,
    target_split,
)
from _audit.wf20261201_03_risk_ablation_pilot import evaluate_winners, select_candidates
from chemdl.diffprep_phys import DEFAULT_LG_GRID
from chemdl.unified_pipeline import _build_phys10_ops

ARMS = ("A", "B", "B_loo", "C")
IID_KINDS = ("iid_ctrl", "iid_ext")
PILOT_TASKS = ("Corn_phys_m5_to_mp5", "S3_TreeNSC_Sugars")
N_FOLDS = 5
TOLERANCE = 0.005
ACCEPTED_SHA256 = {
    SRC: "7a59b19c858518c9587086166621732f10eb414cf8b384151e0762619e1e24a9",
    FROZEN: "88e5536eb10c760f9e8add51d56dd3e67cafa7ebcd23b283380a267c858c9825",
}


def read_accepted(path):
    content = path.read_bytes()
    actual = hashlib.sha256(content).hexdigest()
    if actual != ACCEPTED_SHA256[path]:
        raise ValueError(f"Archived SHA-256 mismatch for {path}: {actual}")
    return json.loads(content)


def validated_target_folds(n_cal, n_target, base_seed, original, repeats):
    if len(repeats) != N_FOLDS:
        raise ValueError("Incomplete archived target repeats")
    cal = np.arange(n_cal)
    for fold, repeat in enumerate(repeats):
        seed = base_seed + fold
        pool, ev, digest = target_split(n_target, seed, original)
        expected = (repeat["seed"], repeat["n_pool"], repeat["n_eval"], repeat["perm_sha256"])
        if (seed, len(pool), len(ev), digest) != expected or not len(pool) or not len(ev):
            raise ValueError(f"Archived target split mismatch for seed {seed}")
        yield cal, pool, ev, {"seed": seed, "perm_sha256": digest}


def validated_physical_folds(n_samples, frozen, repeats):
    indices = frozen["frozen_folds"]
    if (len(repeats) != N_FOLDS or frozen["n_splits"] != N_FOLDS
            or frozen["n_samples"] != n_samples or len(indices) != N_FOLDS
            or sorted(i for fold in indices for i in fold) != list(range(n_samples))):
        raise ValueError("Frozen Corn folds must be disjoint and cover all physical samples")
    for fold, (physical_ids, repeat) in enumerate(zip(indices, repeats)):
        cal, pool, ev = corn_physical_split(n_samples, physical_ids, fold)
        expected = (repeat["fold"], repeat["n_cal"], repeat["n_pool"], repeat["n_eval"])
        if (fold, len(cal), len(pool), len(ev)) != expected or not len(ev):
            raise ValueError(f"Archived Corn split mismatch for fold {fold}")
        yield cal, pool, ev, {"seed": 7000 + fold, "eval_sha256": perm_sha256(ev)}


def load_tasks(archive, frozen, pilot):
    from _audit.bench_routeC_blind_sml_2026_11_28 import _load_all_16_tasks

    tasks = {}
    corn_path = ROOT / "_external" / "uctlmir" / "uctlmir" / "corn.mat"
    corn = scipy.io.loadmat(corn_path)
    source = np.asarray(corn["m5spec"][0, 0]["data"], float)
    y = _p2d(corn["propvals"][0, 0]["data"])
    for instrument in ("mp5", "mp6"):
        name = f"Corn_phys_m5_to_{instrument}"
        if pilot and name not in PILOT_TASKS:
            continue
        archived = archive["corn_physical_split"][name]
        target = np.asarray(corn[f"{instrument}spec"][0, 0]["data"], float)
        folds = list(validated_physical_folds(len(y), frozen, archived["repeats"]))
        tasks[name] = (archived, source, y, target, y, folds)

    original_tasks = []
    if not pilot:
        from _audit.bench_head2head_2026_11_30 import _load_15_unified_tasks

        original_tasks = _load_15_unified_tasks()
    blind_tasks = _load_all_16_tasks()
    targets = [
        (name, kind, c, y, t, yt, 2026, True)
        for name, kind, c, y, t, yt in original_tasks
        if name not in CORN_REPLACEMENT
    ]
    targets.extend(
        (name, kind, c, y, t, yt, 20261128 + 100 * i, False)
        for i, (name, _tier, kind, c, y, t, yt) in enumerate(blind_tasks)
        if not pilot or name in PILOT_TASKS
    )
    for name, kind, c, y, t, yt, base_seed, original in targets:
        archived = archive["tasks_31"][name]
        if name in tasks or kind != archived["kind"]:
            raise ValueError(f"Archived task identity mismatch for {name}")
        try:
            folds = list(validated_target_folds(len(c), len(t), base_seed, original,
                                                archived["repeats"]))
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        tasks[name] = (archived, np.asarray(c, float), _p2d(y), np.asarray(t, float), _p2d(yt), folds)
    expected = (set(archive["tasks_31"]) - CORN_REPLACEMENT.keys()
                | set(archive["corn_physical_split"]))
    if set(tasks) != (set(PILOT_TASKS) if pilot else expected):
        raise ValueError("Incomplete task selection")
    return tasks


def run_task(name, task, args):
    archived, Xc, Yc, Xt, Yt, splits = task
    kind = archived["kind"]
    source = SOURCE_GROUPS[name] if kind not in IID_KINDS else None
    folds = []
    for fold, (cal, pool, ev, provenance) in enumerate(splits):
        Xcal, Ycal = Xc[cal], Yc[cal]
        ops = _build_phys10_ops(Xcal)
        selection = select_candidates(Xcal, Ycal, Xt[pool], ops, DEFAULT_LG_GRID,
                                      lam=args.lam, lam_mode=args.lam_mode, alpha=args.alpha)
        pick = evaluate_winners(selection, Xt[ev], Yt[ev])
        if set(pick) != set(ARMS):
            raise ValueError(f"{name} fold {fold}: incomplete winners")
        candidates = selection["candidates"]
        expected_grid = {(op, lg) for op in ops for lg in DEFAULT_LG_GRID}
        if (len(ops) != 10 or len(candidates) != len(expected_grid)
                or {(row["op"], row["lg"]) for row in candidates} != expected_grid):
            raise ValueError(f"{name} fold {fold}: incomplete candidate grid")
        if not np.isfinite([[row[a] for a in ARMS] for row in candidates]).all():
            raise ValueError(f"{name} fold {fold}: nonfinite candidate score")
        for arm in ARMS:
            for key in ("predictions", "predictions_standardized"):
                values = np.asarray(pick[arm][key])
                if values.shape != Yt[ev].shape or not np.isfinite(values).all():
                    raise ValueError(f"{name} fold {fold}: invalid {arm} {key}")
                pick[arm][key] = values.tolist()
        # Keep evaluation truth and calibration scaling with the prediction rows.
        y_mu = Ycal.mean(axis=0)
        y_sd = np.maximum(Ycal.std(axis=0), 1e-9)
        folds.append({
            "fold": fold, **provenance,
            "cal_indices": cal.tolist(), "pool_indices": pool.tolist(), "eval_indices": ev.tolist(),
            "eval_targets": Yt[ev].tolist(), "cal_target_mean": y_mu.tolist(),
            "cal_target_scale": y_sd.tolist(), "n_candidates": len(candidates),
            "candidates": candidates, "pick": pick,
            "lambda": selection["lambda"], "normalization": selection["normalization"],
            "v2_reference": {"rmsep": archived["repeats"][fold]["v2"],
                             **archived["repeats"][fold]["vopt_details"]["v2"]},
        })
    mean = {a: positive_mean([f["pick"][a]["rmsep"] for f in folds]) for a in ARMS}
    mean_raw = {a: positive_mean([f["pick"][a]["rmsep_raw"] for f in folds]) for a in ARMS}
    return {
        "kind": kind, "source": source, "n_calibration_rows": len(Xc), "n_target_rows": len(Xt),
        "n_wavelengths": Xc.shape[1], "n_responses": Yc.shape[1],
        "folds": folds, "mean_rmsep": mean, "mean_rmsep_raw": mean_raw,
        "mean_rmsep_v2_reference": positive_mean([f["v2_reference"]["rmsep"] for f in folds]),
        "vs_A_pct": {a: (mean[a] / mean["A"] - 1) * 100 for a in ARMS},
    }


def positive_mean(values):
    values = np.asarray(values, dtype=float)
    if values.size != N_FOLDS or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected five finite, nonnegative folds")
    mean = float(values.mean())
    if mean <= 0:
        raise ValueError("Positive mean RMSEP required for log ratios")
    return mean


def ratio_stats(ratios):
    ratios = np.asarray(ratios, dtype=float)
    if not ratios.size or not np.isfinite(ratios).all() or (ratios <= 0).any():
        raise ValueError("Expected positive, finite ratios")
    wins = int(np.sum(ratios < 1 - TOLERANCE))
    losses = int(np.sum(ratios > 1 + TOLERANCE))
    logs = np.log(ratios)
    return {
        "n": len(ratios), "geom_ratio": float(np.exp(logs.mean())),
        "median_pct": float((np.median(ratios) - 1) * 100),
        "wins": wins, "ties": len(ratios) - wins - losses, "losses": losses,
        "wilcoxon_p": float(wilcoxon(logs).pvalue) if np.any(logs != 0.0) else 1.0,
    }


def summarize(tasks, pilot=False):
    drift = [name for name, task in tasks.items() if task["kind"] not in IID_KINDS]
    iid = [name for name in tasks if name not in drift]
    groups = {}
    for name in drift:
        source = SOURCE_GROUPS[name]
        if tasks[name]["source"] != source:
            raise ValueError(f"Invalid source mapping for {name}")
        groups.setdefault(source, []).append(name)
    expected = (1, 1, 1) if pilot else (25, 6, 12)
    if (len(drift), len(iid), len(groups)) != expected:
        raise ValueError(f"Incomplete task or source coverage: expected {expected}")
    has_loo = ["B_loo" in task["mean_rmsep"] for task in tasks.values()]
    if any(has_loo) and not all(has_loo):
        raise ValueError("Inconsistent B_loo coverage across tasks")
    arms = ARMS if all(has_loo) else ("A", "B", "C")
    summary = {"n_drift": len(drift), "n_iid": len(iid), "source_members": groups,
               "drift_task_level": {}, "iid_task_level": {}, "source_equal_weight_logratio": {},
               "iid_worst": {}, "iid_task_ratios": {}, "selection_disagreements": []}
    for name, task in tasks.items():
        for fold in task["folds"]:
            picks = fold["pick"]
            if len({(picks[a]["op"], picks[a]["lg"]) for a in arms}) > 1:
                summary["selection_disagreements"].append({
                    "task": name, "fold": fold["fold"],
                    "pick": {a: {k: picks[a][k] for k in ("op", "lg", "score", "rmsep")}
                             for a in arms},
                })
    for arm in (*arms[1:], "v2_reference"):
        ratios = {
            n: (t["mean_rmsep_v2_reference"] if arm == "v2_reference" else t["mean_rmsep"][arm])
            / t["mean_rmsep"]["A"] for n, t in tasks.items()
        }
        summary["drift_task_level"][arm] = ratio_stats([ratios[n] for n in drift])
        summary["iid_task_level"][arm] = ratio_stats([ratios[n] for n in iid])
        summary["iid_task_ratios"][arm] = {n: ratios[n] for n in iid}
        by_source = {g: float(np.exp(np.mean(np.log([ratios[n] for n in names]))))
                     for g, names in groups.items()}
        summary["source_equal_weight_logratio"][arm] = {
            **ratio_stats(list(by_source.values())), "ratios": by_source, "n_groups": len(by_source),
        }
        worst = max(iid, key=ratios.__getitem__)
        summary["iid_worst"][arm] = {"task": worst, "degradation_pct": (ratios[worst] - 1) * 100}
    return summary


def publish(path, result):
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False) as temporary:
        pending = Path(temporary.name)
        try:
            json.dump(result, temporary, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary.close()
            # Windows rename rejects an existing destination. POSIX rename would
            # replace it, so use a same-directory hard link on POSIX instead.
            if os.name == "nt":
                os.rename(pending, path)
            else:
                os.link(pending, path)
        finally:
            temporary.close()
            pending.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--output", type=Path, help="Path for a new results file")
    parser.add_argument("--lam-mode", choices=("normalized", "fixed"),
                        default=os.environ.get("WF_LAM_MODE", "normalized"))
    parser.add_argument("--alpha", type=float, default=float(os.environ.get("WF_ALPHA", "0.1")))
    parser.add_argument("--lam", type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.output is None:
        scope = "pilot" if args.pilot else "full"
        args.output = ROOT / "_audit" / f"res_wf20261201_03_corrected_{scope}.json"
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if not np.isfinite([args.alpha, args.lam]).all() or min(args.alpha, args.lam) < 0:
        parser.error("alpha and lambda must be finite and nonnegative")
    started = time.perf_counter()
    archive, frozen = read_accepted(SRC), read_accepted(FROZEN)
    plans = load_tasks(archive, frozen, args.pilot)
    results = {}
    for name, task in plans.items():
        result = run_task(name, task, args)
        results[name] = result
        print(f"{name}: {result['mean_rmsep']}", flush=True)
    result = {
        "protocol": "accepted T3 splits; reused-task validation",
        "mode": "pilot" if args.pilot else "full",
        "metric": "RMSEP after calibration-fold response standardization, pooled over samples and responses",
        "pool": {"ops_bank": "phys10", "n_ops": 10, "log_gamma_grid": list(DEFAULT_LG_GRID),
                 "eta": 0, "target_center": False},
        "criteria": {"A": "source PRESS", "B": "PRESS + sig2*[vt-vc]+ (in-sample vc)",
                     "B_loo": "PRESS + sig2*[vt-vc_loo]+, vc_loo=(v-h^2)/(1-h)^2",
                     "C": "PRESS + lambda*W1", "lam_mode": args.lam_mode,
                     "alpha": args.alpha, "fixed_lambda": args.lam},
        "comparison_tolerance": TOLERANCE,
        "v2_reference": {"ops_bank": "phys18", "allow_target_centering": True, "di_margin": 0.98,
                         "sig2_mode": "loo_norm", "provenance": str(SRC.relative_to(ROOT))},
        "inputs_sha256": {str(p.relative_to(ROOT)): h for p, h in ACCEPTED_SHA256.items()},
        "tasks": results,
        "summary": summarize(results, args.pilot),
        "elapsed_s": time.perf_counter() - started,
    }
    publish(args.output, result)
    print(f"Wrote {args.output} ({result['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
