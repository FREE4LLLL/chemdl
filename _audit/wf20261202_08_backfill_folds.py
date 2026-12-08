"""WF-20261202-08 backfill: fold-level records for the 10-arm attribution.

codex's checkpoint review found that res_wf20261202_08_attribution.json stores only
6-decimal task means and per-fold winner *identities*, not per-fold RMSEP. This
script rebuilds the missing fold-level evidence WITHOUT re-enumerating candidate
pools for the six ridge arms:

  * g8_press / p10_press / p18_press / g8_var / p10_var / p18_var
        the stored pick already has (op, log_gamma) -> just refit that one
        (operator, gamma) per fold and record the unrounded RMSEP
  * p18_var_e0_t0
        identical to p18_var by construction -> copy
  * p18_var_e1_t0 / p18_var_e0_t1 / p18_var_e1_t1
        the stored pick lacks log_gamma, so these three are re-selected with the
        public entry point (identical arguments, _cal_cache reused across the
        three so each fold does ONE operator-table build)

Results are validated against independent archives before each task is saved.
Run with --help for subset and recovery options. The legacy result is read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chemdl.diffprep_phys import DEFAULT_LG_GRID                      # noqa: E402
from chemdl.unified_pipeline import (                                 # noqa: E402
    _build_phys18_ops, _fit_isotropic_calibration,
    _isotropic_projected_coefficients, fit_di_vopt_ridge,
)
from _audit.wf20261201_03_risk_ablation_full import load_tasks, read_accepted  # noqa: E402
from _audit.wf20261202_08_verify_folds import (                       # noqa: E402
    ENDPOINT_TOLERANCE, load_reference, validate_document, validate_task,
)

T3 = ROOT / "_audit" / "res_t3_unified_31tasks_2026_12_01.json"
FROZEN = ROOT / "_audit" / "corn_physical_split_2026_11_30.json"
SRC = ROOT / "_audit" / "res_wf20261202_08_attribution.frozen-20261203.json"
LEGACY = ROOT / "_audit" / "res_wf20261202_08_attribution_folds.json"
OUT = ROOT / "_audit" / "res_wf20261202_08_attribution_folds_verified.json"
FORMAT = "wf08-validated-backfill-v1"

RIDGE_ARMS = ("g8_press", "p10_press", "p18_press", "g8_var", "p10_var", "p18_var")
GATE_ARMS = (("p18_var_e1_t0", (0.25, 1.0, 4.0, 16.0, 64.0), False),
             ("p18_var_e0_t1", (0.0,), True),
             ("p18_var_e1_t1", (0.25, 1.0, 4.0, 16.0, 64.0), True))


def fingerprint(arrs) -> str:
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.asarray(a, dtype="<i8").tobytes(order="C"))
    return h.hexdigest()[:32]


def ridge_records(Xcal, Yn, Xe, Yen, picks, fold):
    # Phys18 extends Phys10 and Grid8 with the same calibration-referenced operators.
    # Group only already-selected winners, within this fold. Keep one decomposition in memory.
    ops = _build_phys18_ops(Xcal)
    by_op = {}
    for arm in RIDGE_ARMS:
        pick = picks[arm][fold]
        by_op.setdefault(pick["op"], {}).setdefault(pick["lg"], []).append(arm)
    records = {}
    for op, penalties in by_op.items():
        cal = _fit_isotropic_calibration(ops[op](Xcal), Yn)
        Ze = (ops[op](Xe) - cal["zm"]) / cal["zs"]
        for lg, arms in penalties.items():
            coef = 1.0 / (cal["S2"] + math.exp(lg))
            W = cal["Vh"].T @ _isotropic_projected_coefficients(cal["S"], coef, cal["UtY"])
            rmsep = float(np.sqrt(np.mean((Ze @ W - Yen) ** 2)))
            for arm in arms:
                records[arm] = {"op": op, "log_gamma": lg, "eta": 0.0, "tc": False,
                                "n_candidates": picks[arm][fold]["n_cand"], "rmsep": rmsep}
    records["p18_var_e0_t0"] = dict(records["p18_var"])
    return records


def standardize_targets(Ycal, Yeval):
    mean = Ycal.mean(axis=0, keepdims=True)
    scale = np.clip(Ycal.std(axis=0, keepdims=True), 1e-9, None)
    return (Ycal - mean) / scale, (Yeval - mean) / scale


def evaluate_task(task, rec):
    t0 = time.perf_counter()
    _, Xc, Yc, Xt, Yt, splits = task
    folds = []
    for fold, (cal_i, pool, ev, _prov) in enumerate(splits):
        Xcal, Ycal = Xc[cal_i], Yc[cal_i]
        Xp, Xe = Xt[pool], Xt[ev]
        Yn, Yen = standardize_targets(Ycal, Yt[ev])
        fprec = {"split": fingerprint([cal_i, pool, ev]),
                 "n_cal": int(len(cal_i)), "n_pool": int(len(pool)),
                 "n_eval": int(len(ev))}

        per_arm = ridge_records(Xcal, Yn, Xe, Yen, rec["picks"], fold)
        cal_cache = {}
        for arm, etas, tc in GATE_ARMS:
            p, inf = fit_di_vopt_ridge(
                Xcal, Yn, Xp, ops_bank="phys18",
                allow_target_center=tc, etas=etas,
                lg_grid=DEFAULT_LG_GRID, return_artifacts=False,
                _cal_cache=cal_cache)
            per_arm[arm] = {
                "op": inf.get("chosen"),
                "log_gamma": float(inf["log_gamma"]) if inf.get("log_gamma") is not None else None,
                "eta": float(inf.get("eta", 0.0)),
                "tc": bool(inf.get("target_centered")),
                "base_grid_candidates": rec["picks"]["p18_var"][fold]["n_cand"],
                "n_candidates": None,
                "rmsep": float(np.sqrt(np.mean((p(Xe) - Yen) ** 2))),
            }
        folds.append({**fprec, "fold": fold, "arms": per_arm})

    means = {a: float(np.mean([f["arms"][a]["rmsep"] for f in folds])) for a in rec["means"]}
    prev = rec["means"]
    drift = {a: round(means[a] - prev[a], 6) for a in means if a in prev}
    return {
        "kind": rec["kind"], "source": rec.get("source"),
        "means_recomputed": {a: round(v, 6) for a, v in means.items()},
        "delta_vs_frozen": drift,
        "max_abs_delta": max(abs(v) for v in drift.values()) if drift else 0.0,
        "folds": folds,
        "sec": round(time.perf_counter() - t0, 1),
    }


@contextmanager
def output_lock(output):
    """Hold one OS-managed advisory lock across the entire read/modify/write cycle."""
    output.parent.mkdir(parents=True, exist_ok=True)
    # Keep the lock file at a stable path. The OS releases ownership on exit/crash.
    with output.with_suffix(output.suffix + ".lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"Cannot lock output {output}: {exc}") from exc
        yield


def write_checkpoint(output, document):
    # Same directory keeps os.replace on one volume. Failed writes leave the old JSON intact.
    handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False)
    pending = Path(handle.name)
    try:
        with handle:
            json.dump(document, handle, ensure_ascii=False, allow_nan=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(pending, output)
    finally:
        pending.unlink(missing_ok=True)


def ensure_valid(issues):
    if issues:
        raise ValueError("\n".join(issues))


def verify_ridge_refits(path, reference):
    """Reconstruct all six unique ridge arms from raw data, checking an existing full artifact."""
    doc = json.loads(path.read_bytes())
    ensure_valid(validate_document(doc, reference))
    plans = load_tasks(read_accepted(T3), read_accepted(FROZEN), False)
    max_error = 0.0
    comparisons = 0
    for name, row in doc["tasks"].items():
        _, Xc, Yc, Xt, Yt, splits = plans[name]
        for fold, (cal, pool, ev, _) in enumerate(splits):
            cached = row["folds"][fold]
            if fingerprint([cal, pool, ev]) != cached["split"]:
                raise ValueError(f"{name} fold {fold}: raw split differs from checkpoint")
            Yn, Yen = standardize_targets(Yc[cal], Yt[ev])
            fresh = ridge_records(Xc[cal], Yn, Xt[ev], Yen, reference.tasks[name]["picks"], fold)
            for arm in RIDGE_ARMS:
                error = abs(fresh[arm]["rmsep"] - cached["arms"][arm]["rmsep"])
                if not math.isfinite(error) or error > ENDPOINT_TOLERANCE:
                    raise ValueError(f"{name} fold {fold} {arm}: raw refit RMSEP differs by {error}")
                max_error = max(max_error, error)
                comparisons += 1
    print(f"Raw ridge verification: {comparisons} arm records, max absolute RMSEP difference {max_error:.12g}")
    return 0


def run_backfill(reference, names, output, resume_from, *, import_only=False):
    if len(names) != len(set(names)) or not names or not set(names) <= reference.tasks.keys():
        raise ValueError(f"Requested tasks must be distinct frozen task names: {names}")
    names = sorted(names)
    output = output.resolve()
    protected = {p.resolve() for p in (LEGACY, SRC, FROZEN, T3)}
    if resume_from is not None:
        protected.add(resume_from.resolve())
    if output in protected or (output == OUT.resolve() and set(names) != reference.tasks.keys()):
        raise ValueError("Use a separate output for a subset; archive and import paths are read-only")

    with output_lock(output):
        if output.exists():
            doc = json.loads(output.read_bytes())
            if (not isinstance(doc, dict) or doc.get("format") != FORMAT
                    or doc.get("source_sha256") != reference.sha256 or doc.get("requested_tasks") != names
                    or not isinstance(doc.get("tasks"), dict) or not isinstance(doc.get("errors"), dict)
                    or not isinstance(doc.get("imports"), list)
                    or not (doc["tasks"].keys() | doc["errors"].keys()) <= set(names)
                    or doc["tasks"].keys() & doc["errors"].keys()):
                raise ValueError("Existing output belongs to a different run or has invalid metadata")
            for name, row in doc["tasks"].items():
                ensure_valid(validate_task(name, row, reference))
        else:
            doc = {"format": FORMAT, "source": SRC.name, "source_sha256": reference.sha256,
                   "requested_tasks": names, "tasks": {}, "errors": {},
                   "protocol": "Frozen ridge winners refitted and gate arms reselected; "
                               "gate base_grid_candidates excludes the unmeasured local/centering search.",
                   "imports": []}

        if resume_from is not None:
            data = resume_from.read_bytes()
            seed = json.loads(data)
            ensure_valid(validate_document(seed, reference, partial=True))
            for name in doc["tasks"].keys() & seed["tasks"].keys():
                for current, incoming in zip(doc["tasks"][name]["folds"], seed["tasks"][name]["folds"]):
                    for arm, old in current["arms"].items():
                        new = incoming["arms"][arm]
                        if (old["log_gamma"] != new["log_gamma"]
                                or abs(old["rmsep"] - new["rmsep"]) > ENDPOINT_TOLERANCE):
                            raise ValueError(f"Conflicting checkpoints for {name}, fold {current['fold']}, {arm}")
            imported = sorted(set(names).intersection(seed["tasks"]) - doc["tasks"].keys())
            for name in imported:
                row = seed["tasks"][name]
                for fold in row["folds"]:
                    base_grid = reference.tasks[name]["picks"]["p18_var"][fold["fold"]]["n_cand"]
                    for arm, _, _ in GATE_ARMS:
                        record = fold["arms"][arm]
                        record["base_grid_candidates"] = base_grid
                        record["n_candidates"] = None
                doc["tasks"][name] = row
                doc["errors"].pop(name, None)
            if imported:
                doc["imports"].append({"file": resume_from.name,
                                       "sha256": hashlib.sha256(data).hexdigest(), "tasks": imported})
                write_checkpoint(output, doc)
                print(f"Imported {len(imported)} validated tasks from {resume_from.name}", flush=True)

        pending = [name for name in names if name not in doc["tasks"]]
        if pending and import_only:
            print(f"Partial import: verified {len(doc['tasks'])}/{len(names)} requested tasks; "
                  f"{len(pending)} pending. No training requested.", flush=True)
            return 3
        if pending:
            plans = load_tasks(read_accepted(T3), read_accepted(FROZEN), False)
            for name in pending:
                try:
                    row = evaluate_task(plans[name], reference.tasks[name])
                    ensure_valid(validate_task(name, row, reference))
                except Exception as exc:
                    doc["errors"][name] = f"{type(exc).__name__}: {exc}"
                    print(f"{name}: ERROR {exc}", file=sys.stderr, flush=True)
                else:
                    doc["tasks"][name] = row
                    doc["errors"].pop(name, None)
                    print(f"{name}: verified ({row['sec']}s)", flush=True)
                write_checkpoint(output, doc)
        print(f"Verified {len(doc['tasks'])}/{len(names)} requested tasks; "
              f"{len(doc['errors'])} errors. Output: {output}", flush=True)
        return int(set(doc["tasks"]) != set(names) or bool(doc["errors"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", help="Comma-separated frozen task names; requires a separate --output")
    parser.add_argument("--output", type=Path, help=f"Resumable checkpoint (default: {OUT.name})")
    parser.add_argument("--resume-from", type=Path, help="Import verified tasks from a read-only snapshot")
    parser.add_argument("--import-only", action="store_true",
                        help="Copy validated rows without training. Exit 3 if requested tasks are pending")
    parser.add_argument("--verify-ridge", type=Path, metavar="COMPLETE_JSON",
                        help="Check all six ridge arms against fresh raw-data refits and exit")
    args = parser.parse_args(argv)
    if args.verify_ridge and (args.tasks is not None or args.output or args.resume_from or args.import_only):
        parser.error("--verify-ridge is a standalone read-only check")
    if args.tasks is not None and args.output is None:
        parser.error("--tasks requires a separate --output")
    if args.import_only and args.resume_from is None:
        parser.error("--import-only requires --resume-from")
    try:
        reference = load_reference()
        if args.verify_ridge:
            return verify_ridge_refits(args.verify_ridge, reference)
        names = list(reference.tasks) if args.tasks is None else [n.strip() for n in args.tasks.split(",")]
        return run_backfill(reference, names, args.output or OUT, args.resume_from,
                            import_only=args.import_only)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
