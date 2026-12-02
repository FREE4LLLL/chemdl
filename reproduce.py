"""Validate released inputs, rebuild the primary table or rerun a wheat experiment."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs(full, source):
    rows = json.loads((ROOT / "data/INPUTS.json").read_bytes())
    failures = []
    selected = [r for r in rows if full or source or r["bundled"]]
    for row in selected:
        path = ROOT / row["path"]
        if source and not path.exists():
            original = source / row["path"]
            if original.is_file() and digest(original) == row["sha256"]:
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, path)
        if not path.is_file() or digest(path) != row["sha256"]:
            failures.append(row["path"])
    if failures:
        raise SystemExit("Missing or different inputs:\n" + "\n".join(failures))
    print(f"Verified {len(selected)} input files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "check-full", "primary", "wheat", "folds"))
    parser.add_argument("--import-from", type=Path, help="Existing authorized data cache with the listed paths")
    args = parser.parse_args()
    if args.action in ("check", "check-full", "folds"):
        inputs(args.action != "check", args.import_from)
    if args.action == "folds":
        from _audit.wf20261201_03_risk_ablation_full import FROZEN, SRC, load_tasks, read_accepted
        tasks = load_tasks(read_accepted(SRC), read_accepted(FROZEN), False)
        print(f"{len(tasks)} tasks, {sum(len(task[-1]) for task in tasks.values())} validated folds.")
    elif args.action == "primary":
        from _audit import t3_rebuild_2026_12_01 as benchmark
        RUNS.mkdir(exist_ok=True)
        benchmark.OUT = RUNS / "primary.json"
        benchmark.main()
        actual = json.loads(benchmark.OUT.read_bytes())
        reference = json.loads((ROOT / "_audit/res_t3_rebuild_2026_12_01.json").read_bytes())
        for key in ("verification", "task_level_25_drift", "source_equal_weight_logratio", "iid_worst_per_method"):
            if actual[key] != reference[key]:
                raise SystemExit(f"Rebuilt field differs: {key}")
        print("Primary table verified against the archived results.")
    elif args.action == "wheat":
        from _audit import wf20261202_wheat_disjoint as wheat
        import numpy as np
        inputs(False, None)
        RUNS.mkdir(exist_ok=True)
        from tempfile import mkdtemp
        wheat.OUTPUT = Path(mkdtemp(prefix="wheat-", dir=RUNS)) / "result.json"
        wheat.main()
        actual = json.loads(wheat.OUTPUT.read_bytes())["tasks"]
        reference = json.loads((ROOT / "_audit/res_wf20261202_wheat_disjoint.json").read_bytes())["tasks"]
        for name, task in reference.items():
            for pool, methods in task["means"].items():
                for method, value in methods.items():
                    np.testing.assert_allclose(actual[name]["means"][pool][method], value, rtol=1e-5, atol=1e-7)
        print(f"Wheat fold means verified. Results in {wheat.OUTPUT}")


if __name__ == "__main__":
    main()
