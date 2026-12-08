"""Replay the two frozen Milk tasks and print the SIC rank and pool diagnostics."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _audit.bench_routeC_blind_sml_2026_11_28 import _load_milk_crosscow_tasks
from _audit.wf20261201_03_risk_ablation_full import target_split
from _audit.wf20261202_08_sic_adapted import GAMMA_U, VAR_KEEP, standardize_op
from chemdl.diffprep_phys import DEFAULT_LG_GRID
from chemdl.unified_pipeline import _build_phys10_ops


def read_tasks(filename, key):
    return json.loads((ROOT / "paper_assets" / "review_bundle" / "artifacts" / filename).read_text(encoding="utf-8-sig"))[key]


def press_candidate(u, s, projected_y):
    coef = s[:, None] / (s[:, None] ** 2 + np.exp(DEFAULT_LG_GRID))
    shrinkage = s[:, None] * coef
    fitted = u @ (shrinkage * (u.T @ projected_y)[:, None])
    leverage = (u * u) @ shrinkage + 1 / len(u)
    score = np.mean(((projected_y[:, None] - fitted) / (1 - leverage)) ** 2, axis=0)
    j = int(np.argmin(score))
    return float(score[j]), j, coef[:, j] * (u.T @ projected_y)


def sic_scores(pool, weights, anchor, coef, anchor_coef, sigma2):
    # Combine the two trace terms before multiplying by the target moments.
    diff = pool @ (weights - anchor[:, None])
    trace = np.mean(pool ** 2, axis=0) @ (
        2 * coef * anchor_coef[:, None] - anchor_coef[:, None] ** 2
    )
    return np.mean(diff ** 2, axis=0) + sigma2 * trace


def main():
    archived = read_tasks("res_t3_unified_31tasks_2026_12_01.json", "tasks_31")
    sic = read_tasks("res_wf20261202_08_sic_adapted.json", "tasks")
    gamma = np.exp(DEFAULT_LG_GRID)
    for (name, _, _, xc, yc, xt, yt), _ in _load_milk_crosscow_tasks(ROOT):
        mu, sd = yc.mean(), yc.std()
        y = (yc.ravel() - mu) / sd
        models = {}
        for op, transform in _build_phys10_ops(xc).items():
            cal, target = standardize_op(transform(xc), transform(xt))
            u, s, vh = np.linalg.svd(cal, full_matrices=False)
            energy = np.cumsum(s ** 2)
            rank = int(min(len(y) // 2, np.searchsorted(energy / energy[-1], VAR_KEEP) + 1))
            if op == "raw":
                full_press = press_candidate(u, s, y)
                truncated_press = press_candidate(u[:, :rank], s[:rank], y)
            cal_scores, target_scores = cal @ vh.T, target @ vh.T
            sr = s[:rank]
            uty = u[:, :rank].T @ y
            anchor_coef = sr / (sr ** 2 + GAMMA_U)
            anchor = anchor_coef * uty
            sigma2 = np.mean((y - (u[:, :rank] * sr) @ anchor) ** 2)
            sigma2 *= len(y) / (len(y) - rank - 1)
            coef = sr[:, None] / (sr[:, None] ** 2 + gamma)
            weights = coef * uty[:, None]
            models[op] = rank, cal_scores, target_scores, anchor, sigma2, coef, anchor_coef, weights

        results = []
        for fold, repeat in enumerate(archived[name]["repeats"]):
            pool, ev, digest = target_split(len(xt), repeat["seed"], False)
            assert (len(pool), len(ev), digest) == (
                repeat["n_pool"], repeat["n_eval"], repeat["perm_sha256"],
            )
            ye = (yt.ravel()[ev] - mu) / sd

            def rmsep(predictions):
                return float(np.sqrt(np.mean((predictions - ye) ** 2)))

            target_candidates, source_candidates = [], []
            for op, (rank, cal, target, anchor, sigma2, coef, ac, w) in models.items():
                for design, candidates in (
                    (target[pool, :rank], target_candidates),
                    (cal[:, :rank], source_candidates),
                ):
                    scores = sic_scores(design, w, anchor, coef, ac, sigma2)
                    j = int(np.argmin(scores))
                    candidates.append((
                        scores[j], op, rank, DEFAULT_LG_GRID[j], rmsep(target[ev, :rank] @ w[:, j]),
                    ))
            target_pick, source_pick = min(target_candidates), min(source_candidates)
            saved = sic[name]["folds"][fold]
            assert target_pick[1:4] == (saved["op"], saved["r"], saved["lg"])
            np.testing.assert_allclose(target_pick[4], saved["rmsep"], atol=1e-10, rtol=0)
            rank, _, target, anchor, _, _, _, _ = models["raw"]
            results.append((
                target_pick[4], source_pick[4], rmsep(target[ev, :rank] @ anchor),
                rmsep(target[ev, :rank] @ truncated_press[2]), rmsep(target[ev] @ full_press[2]),
            ))
            print(name, fold, digest, "target SIC", target_pick[1:], "source SIC", source_pick[1:])

        print(name, "means [SIC, source SIC, raw anchor, raw PCA PRESS, raw full PRESS]",
              np.mean(results, axis=0))


if __name__ == "__main__":
    main()
