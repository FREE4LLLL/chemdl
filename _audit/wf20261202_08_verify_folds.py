"""Verify WF08 backfill using only frozen JSON and archived indices/endpoints."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct


AUDIT = Path(__file__).resolve().parent
FROZEN = AUDIT / "res_wf20261202_08_attribution.frozen-20261203.json"
DEFAULT_RESULT = AUDIT / "res_wf20261202_08_attribution_folds.json"
FROZEN_SHA256 = "38250a22a4259a98b4a666765aa98734ea11c9bb2ff1ef234d3c7ff190e5309b"
T3_SHA256 = "7a59b19c858518c9587086166621732f10eb414cf8b384151e0762619e1e24a9"
FOUR_ARM_SHA256 = "09e09c720aa35d68dd0f873180ca49a2b1ae45384043f2820a3ae63cc07ad223"
N_FOLDS = 5
DECIMALS = 6
MEAN_TOLERANCE = 1e-5
ENDPOINT_TOLERANCE = 1e-8
LEGACY_GATE_BASE_GRID = 540
GATE_LOG_GAMMA_OFFSETS = (-3.0, -1.5, 0.0, 1.5, 3.0)


@dataclass(frozen=True)
class ArchiveFold:
    fingerprint: str
    sizes: tuple[int, int, int]
    endpoints: tuple[tuple[str, str, float], ...]
    v2_log_gamma: float


@dataclass(frozen=True)
class Reference:
    sha256: str
    tasks: dict
    gamma_grid: tuple[float, ...]
    archive_folds: dict[str, tuple[ArchiveFold, ...]]


def _read_archive(path, expected_sha256):
    payload = path.read_bytes()
    actual_sha256 = hashlib.sha256(payload).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(f"{path.name}: SHA-256 mismatch ({actual_sha256})")
    return json.loads(payload)


def _archive_fold(four, t3):
    indices = [four[key] for key in ("cal_indices", "pool_indices", "eval_indices")]
    # WF08 hashes the concatenation of three native int64 arrays on the frozen host.
    digest = hashlib.sha256()
    for split in indices:
        digest.update(struct.pack(f"<{len(split)}q", *split))
    return ArchiveFold(
        digest.hexdigest()[:32],
        tuple(len(split) for split in indices),
        (
            ("g8_press", "T3 Grid8", t3["grid8"]),
            ("p10_press", "WF02 Phys10 A", four["pick"]["A"]["rmsep"]),
            ("p10_var", "WF02 Phys10 B", four["pick"]["B"]["rmsep"]),
            ("p18_var_e1_t1", "T3 v2", t3["v2"]),
            ("p18_var_e1_t1", "WF02 v2", four["v2_reference"]["rmsep"]),
        ),
        t3["vopt_details"]["v2"]["log_gamma"],
    )


def load_reference() -> Reference:
    recorded = FROZEN.with_suffix(".sha256").read_text(encoding="ascii").strip()
    if recorded != FROZEN_SHA256:
        raise ValueError("WF08 frozen checksum marker differs from the accepted SHA-256")
    frozen = _read_archive(FROZEN, FROZEN_SHA256)
    t3 = _read_archive(AUDIT / "res_t3_unified_31tasks_2026_12_01.json", T3_SHA256)
    four = _read_archive(AUDIT / "res_wf20261202_02_four_arm.json", FOUR_ARM_SHA256)
    t3_tasks = t3["tasks_31"] | t3["corn_physical_split"]
    tasks = frozen["tasks"]
    if frozen["errors"] or tasks.keys() != four["tasks"].keys() or not tasks.keys() <= t3_tasks.keys():
        raise ValueError("Frozen WF08, T3 and WF02 task sets disagree")
    archive_folds = {}
    for name in tasks:
        four_folds = four["tasks"][name]["folds"]
        t3_folds = t3_tasks[name]["repeats"]
        if len(four_folds) != N_FOLDS or len(t3_folds) != N_FOLDS:
            raise ValueError(f"{name}: incomplete archived folds")
        archive_folds[name] = tuple(_archive_fold(wf02, t3_fold)
                                    for wf02, t3_fold in zip(four_folds, t3_folds))
    return Reference(FROZEN_SHA256, tasks, tuple(frozen["gamma_grid"]), archive_folds)


def _finite(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _matches(value, expected):
    if expected is None or type(expected) in (str, bool, int):
        return type(value) is type(expected) and value == expected
    return _finite(value) and value == expected


def _validate_pick(record, pick, base_grid, gamma_grid):
    if not isinstance(record, dict):
        return ["missing arm record"]
    errors = []
    expected = {"op": pick["op"]}
    if "lg" in pick:
        expected.update(log_gamma=pick["lg"], eta=0.0, tc=False,
                        n_candidates=pick["n_cand"])
    else:
        expected.update(eta=pick["eta"], tc=pick["tc"])
        if "base_grid_candidates" in record:
            expected.update(n_candidates=None, base_grid_candidates=base_grid)
        else:
            # The historical writer stored the base gamma grid here.
            expected["n_candidates"] = LEGACY_GATE_BASE_GRID
        gamma = record.get("log_gamma")
        offsets = GATE_LOG_GAMMA_OFFSETS if pick["eta"] else (0.0,)
        allowed = {min(gamma_grid[-1], max(gamma_grid[0], base + offset))
                   for base in gamma_grid for offset in offsets}
        if not _finite(gamma) or gamma not in allowed:
            errors.append("log_gamma is outside the gate's search grid")
    for key, value in expected.items():
        if key not in record or not _matches(record[key], value):
            errors.append(f"{key} differs from expected {value!r}")
    rmsep = record.get("rmsep")
    if not _finite(rmsep) or rmsep < 0:
        errors.append("rmsep must be finite and nonnegative")
    return errors


def validate_task(name: str, row, reference: Reference) -> list[str]:
    if name not in reference.tasks:
        return [f"{name}: unknown task"]
    frozen = reference.tasks[name]
    arms = frozen["means"]
    errors = []
    if not isinstance(row, dict):
        return [f"{name}: task must be an object"]
    for key in ("kind", "source"):
        if key not in row or row[key] != frozen[key]:
            errors.append(f"{key} differs from frozen task")
    folds = row.get("folds")
    if not isinstance(folds, list) or len(folds) != N_FOLDS:
        return [f"{name}: expected {N_FOLDS} folds"]

    values = {arm: [] for arm in arms}
    for index, (fold, archived) in enumerate(zip(folds, reference.archive_folds[name])):
        label = f"fold {index}"
        if not isinstance(fold, dict):
            errors.append(f"{label}: expected an object")
            continue
        if not _matches(fold.get("fold"), index):
            errors.append(f"{label}: incorrect fold identifier")
        if fold.get("split") != archived.fingerprint:
            errors.append(f"{label}: archived split fingerprint mismatch")
        for key, size in zip(("n_cal", "n_pool", "n_eval"), archived.sizes):
            if not _matches(fold.get(key), size):
                errors.append(f"{label}: archived {key} mismatch")
        records = fold.get("arms")
        if not isinstance(records, dict) or records.keys() != arms.keys():
            errors.append(f"{label}: incorrect arm set")
            continue
        for arm, record in records.items():
            pick = frozen["picks"][arm][index]
            base_grid = frozen["picks"]["p18_var"][index]["n_cand"]
            issues = _validate_pick(record, pick, base_grid, reference.gamma_grid)
            errors.extend(f"{label} {arm}: {issue}" for issue in issues)
            if not issues:
                values[arm].append(record["rmsep"])
        if records["p18_var_e0_t0"] != records["p18_var"]:
            errors.append(f"{label}: p18_var_e0_t0 differs from p18_var")
        v2 = records["p18_var_e1_t1"]
        if isinstance(v2, dict) and not _matches(v2.get("log_gamma"), archived.v2_log_gamma):
            errors.append(f"{label} p18_var_e1_t1: log_gamma differs from T3 v2")
        for arm, archive_label, endpoint in archived.endpoints:
            record = records[arm]
            rmsep = record.get("rmsep") if isinstance(record, dict) else None
            if _finite(rmsep) and abs(rmsep - endpoint) > ENDPOINT_TOLERANCE:
                errors.append(f"{label} {arm}: RMSEP differs from {archive_label}")

    if all(len(scores) == N_FOLDS for scores in values.values()):
        means = {arm: math.fsum(score / N_FOLDS for score in scores)
                 for arm, scores in values.items()}
        deltas = {arm: means[arm] - arms[arm] for arm in arms}
        for arm, delta in deltas.items():
            if abs(delta) > MEAN_TOLERANCE:
                errors.append(f"{arm}: frozen mean differs by {delta:.8g}")
        summaries = {
            "means_recomputed": {arm: round(means[arm], DECIMALS) for arm in arms},
            "delta_vs_frozen": {arm: round(deltas[arm], DECIMALS) for arm in arms},
        }
        for field, expected in summaries.items():
            reported = row.get(field)
            if not isinstance(reported, dict) or reported.keys() != expected.keys():
                errors.append(f"{field}: incorrect arm set")
            else:
                for arm, value in expected.items():
                    if not _matches(reported[arm], value):
                        errors.append(f"{field} {arm}: differs from fold recomputation")
        if not _matches(row.get("max_abs_delta"), max(map(abs, summaries["delta_vs_frozen"].values()))):
            errors.append("max_abs_delta differs from fold recomputation")
    return [f"{name}: {error}" for error in errors]


def validate_document(document, reference: Reference, *, partial: bool = False) -> list[str]:
    if not isinstance(document, dict):
        return ["backfill must be an object"]
    errors = []
    if document.get("source_sha256") != reference.sha256:
        errors.append("backfill source_sha256 differs from the frozen SHA-256")
    if document.get("errors") != {}:
        errors.append(f"backfill errors must be an empty object: {document.get('errors')!r}")
    tasks = document.get("tasks")
    if not isinstance(tasks, dict) or not tasks:
        return errors + ["backfill must contain at least one task"]
    missing = reference.tasks.keys() - tasks.keys()
    if missing and not partial:
        errors.append(f"incomplete backfill ({len(missing)} missing): {', '.join(sorted(missing))}")
    for name, row in tasks.items():
        errors.extend(validate_task(name, row, reference))
    return errors


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--partial", action="store_true", help="allow absent whole tasks")
    args = parser.parse_args(argv)
    try:
        reference = load_reference()
        document = json.loads(args.path.read_text(encoding="utf-8"))
        errors = validate_document(document, reference, partial=args.partial)
    except (OSError, ValueError) as exc:
        print(f"WF08 verification failed: {exc}")
        return 1
    for error in errors:
        print(f"ERROR: {error}")
    if errors:
        return 1
    completed = len(document["tasks"])
    expected = len(reference.tasks)
    coverage = "COMPLETE" if completed == expected else "PARTIAL"
    print(f"WF08 {coverage}: verified {completed}/{expected} tasks and {completed * N_FOLDS} folds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
