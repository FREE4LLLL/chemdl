import numpy as np
import pytest

from _audit.wf20261201_03_risk_ablation_pilot import (
    evaluate_task,
    evaluate_winners,
    select_candidates,
    w1,
)
from chemdl import unified_pipeline
from chemdl.unified_pipeline import _score_di_vopt_operator


def test_exact_empirical_wasserstein_for_unequal_samples():
    assert w1([0], [2]) == 2
    assert w1([0, 2], [1]) == 1
    assert w1([0, 0, 2], [1, 3]) == pytest.approx(4 / 3)


def test_stage2_selection_with_eta_search_is_independent_of_eval(monkeypatch):
    rng = np.random.default_rng(53)
    source, pool, evaluation = (rng.normal(size=(n, 27)) for n in (30, 17, 9))
    response = source[:, 2] + source[:, 10]
    records = []

    def traced_score(*args, **kwargs):
        result = _score_di_vopt_operator(*args, **kwargs)
        records.append(tuple(result[k] for k in ("log_gamma", "eta", "risk", "iso_risk")))
        return result

    monkeypatch.setattr(unified_pipeline, "_score_di_vopt_operator", traced_score)
    runs = []
    for features in (evaluation, 100 * evaluation, evaluation[::-1]):
        records.clear()
        predict, info = unified_pipeline.fit_di_vopt_ridge(
            source, response, pool, lg_grid=[-5., -2.], etas=(0., 1., 16.),
            allow_target_center=True, target_center_protection="response", return_artifacts=False,
        )
        fit_record = records.copy()
        predict(features)
        assert records == fit_record
        runs.append((info, fit_record))
    assert len(runs[0][1]) > 1
    assert runs[0] == runs[1] == runs[2]


def test_ablation_matches_production_isotropic_path_and_never_scores_eval():
    rng = np.random.default_rng(7)
    Xc = rng.normal(size=(24, 18)) + 3
    Yc = np.column_stack([Xc[:, 1], 90 * Xc[:, 8]]) + rng.normal(size=(24, 2))
    pool = rng.normal(size=(14, 18)) + 5
    grid = np.array([-6.0, -3.0, 0.0, 3.0])
    sizes = []

    def raw(features):
        sizes.append(len(features))
        return features

    ops = {"raw": raw, "compress": lambda X: X[:, :6]}
    selection = select_candidates(Xc, Yc, pool, ops, grid, lam_mode="normalized")
    assert sizes == [len(Xc), len(pool)]
    Yn = (Yc - Yc.mean(0)) / Yc.std(0)
    for name, op in ops.items():
        Zc, Zp = op(Xc), op(pool)
        full_path = _score_di_vopt_operator(Zc, Zp, Yn, grid, (0.0,), 16, 0.98)
        rows = [row for row in selection["candidates"] if row["op"] == name]
        assert all(row["sig2"] == full_path["sig2"] for row in rows)
        for row in rows:
            reference = _score_di_vopt_operator(Zc, Zp, Yn, np.array([row["lg"]]), (0.0,), 16, 0.98)
            assert row["mse_loo"] == reference["mse_loo"]
            assert row["vc"] == reference["var_cal"]
            assert row["vt"] == pytest.approx(reference["var_tgt"])
        assert min(row["B"] for row in rows) == pytest.approx(full_path["risk"])

    base_eval = rng.normal(size=(9, 18))
    base_labels = rng.normal(size=(9, 2))
    for Xe, Ye in ((base_eval, base_labels), (100 * base_eval, base_labels),
                   (base_eval[::-1], base_labels[::-1])):
        scores = evaluate_task(Xc, Yc, pool, Xe, Ye, ops, grid, return_cands=True,
                               lam_mode="normalized")
        assert scores == selection["candidates"]
        picks, count = evaluate_task(Xc, Yc, pool, Xe, Ye, ops, grid, lam_mode="normalized")
        assert count == len(ops) * len(grid)
        full_picks = evaluate_winners(selection, Xe, Ye)
        for arm, row in selection["winners"].items():
            assert picks[arm]["op"] == row["op"]
            assert picks[arm]["lg"] == row["lg"]
            assert picks[arm]["score"] == row[arm]
            expected_rmsep = np.sqrt(np.mean(((full_picks[arm]["predictions"] - Ye) / Yc.std(0)) ** 2))
            assert picks[arm]["rmsep"] == pytest.approx(expected_rmsep)

    class Unreadable:
        def __array__(self):
            raise AssertionError("selection attempted to read evaluation data")

    scores = evaluate_task(
        Xc, Yc, pool, Unreadable(), Unreadable(), ops, grid,
        return_cands=True, lam_mode="normalized",
    )
    assert scores == selection["candidates"]


def test_per_response_distribution_distance_is_invariant_to_response_units():
    rng = np.random.default_rng(9)
    Xc = rng.normal(size=(12, 5))
    pool = rng.normal(size=(15, 5)) + 0.2
    Yc = Xc[:, :2]
    ops = {"raw": lambda X: X}
    grid = np.array([-4.0, -1.0])
    s1 = select_candidates(Xc, Yc, pool, ops, grid, lam=2.0)
    s2 = select_candidates(Xc, Yc * [10, 1000] + [50, 0], pool, ops, grid, lam=2.0)
    for c1, c2 in zip(s1["candidates"], s2["candidates"]):
        assert c1["w1"] == pytest.approx(c2["w1"])
        assert c1["C"] == pytest.approx(c2["C"])

    row = s1["candidates"][0]
    Zc = Xc - Xc.mean(0)
    zs = np.sqrt(np.mean(np.sum(Zc * Zc, axis=1)) + 1e-12)
    Ac, At = Zc / zs, (pool - Xc.mean(0)) / zs
    Yn = (Yc - Yc.mean(0)) / Yc.std(0)
    W = np.linalg.solve(Ac.T @ Ac + np.exp(row["lg"]) * np.eye(Ac.shape[1]), Ac.T @ Yn)
    expected_w1 = np.mean([w1(a, b) for a, b in zip((Ac @ W).T, (At @ W).T)])
    assert row["w1"] == pytest.approx(expected_w1)
    assert row["C"] == pytest.approx(row["A"] + 2 * expected_w1)
