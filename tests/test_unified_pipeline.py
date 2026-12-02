"""Unit tests for chemdl.unified_pipeline (Stages 1-3, Woodbury exactness, zero leakage)."""
from __future__ import annotations

import math
import numpy as np
import pytest

from chemdl.unified_pipeline import (
    _fit_ridge_sbc,
    _fit_woodbury_tikhonov_update,
    _score_di_vopt_operator,
    fit_di_vopt_ridge,
    fit_unified_spectral_pipeline,
    select_vopt_active_samples,
)


def _make_synth_spectra(n: int = 48, L: int = 80, seed: int = 0):
    rng = np.random.default_rng(seed)
    lam = np.linspace(0.0, 1.0, L)
    p1 = np.exp(-((lam - 0.30) / 0.06) ** 2)
    p2 = np.exp(-((lam - 0.68) / 0.08) ** 2)
    c1 = rng.normal(size=n)
    c2 = rng.normal(size=n)
    X = c1[:, None] * p1[None, :] + c2[:, None] * p2[None, :] + 0.01 * rng.normal(size=(n, L))
    y = 2.0 * c1 - 1.2 * c2 + 0.05 * rng.normal(size=n)
    return X, y, p1, p2, lam


def test_active_entry_requires_target_label_identity_and_respects_budget():
    X, y, *_ = _make_synth_spectra(n=20)
    with pytest.raises(ValueError, match="requires matching sel_idx"):
        fit_unified_spectral_pipeline(X, y, X_tgt_unlab=X, Y_tgt_sel=y[:3])

    def oracle(_):
        pytest.fail("Budget and sample identity must be validated before requesting labels")

    for indices, message in (([0, 1, 2], "exceeds"), ([0, 0], "unique"), ([-1], "within")):
        with pytest.raises(ValueError, match=message):
            fit_unified_spectral_pipeline(X, y, X_tgt_unlab=X, active_budget_k=2,
                                          sel_idx=indices, oracle_label_fn=oracle)


def test_single_target_label_retains_stage2_predictions():
    X, y, *_ = _make_synth_spectra(n=20)
    grid = np.array([-1., 0.])
    base, _ = fit_unified_spectral_pipeline(X, y, X_tgt_unlab=X, lg_grid=grid)
    active, info = fit_unified_spectral_pipeline(
        X, y, X_tgt_unlab=X, active_budget_k=1, sel_idx=[0], Y_tgt_sel=[100.], lg_grid=grid,
    )
    assert info["chosen_branch"] == "stage2_identity"
    np.testing.assert_array_equal(active(X), base(X))


def test_sbc_loo_refits_feature_scale():
    x = np.arange(5., dtype=float)[:, None]
    _, score = _fit_ridge_sbc(x, 2 * x + 1, alphas=(1.,))
    np.testing.assert_allclose(score, [0.125])


def test_di_vopt_woodbury_matches_naive_dense_matrix():
    """Verify low-rank Woodbury DI-Vopt matches naive dense (Ac^T Ac + g I + eta n D_+)^{-1}."""
    rng = np.random.default_rng(11)
    n, nt, L = 32, 24, 40
    Zc = rng.normal(size=(n, L))
    # Inject strong target mean + rank-2 covariance shift
    shift_dir = np.sin(np.linspace(0, 3.0, L))
    Zt = rng.normal(size=(nt, L)) + 2.5 * rng.normal(size=(nt, 1)) * shift_dir[None, :] + 0.8 * shift_dir[None, :]
    Yn = rng.normal(size=(n, 2))
    grid = np.array([-3.0, -1.5, 0.0, 1.5, 3.0])

    res = _score_di_vopt_operator(Zc, Zt, Yn, grid, etas=(0.0, 1.0, 4.0), shift_rank=16, di_margin=0.999)
    assert abs(float(res["v_tgt_per_sample"].mean()) - res["var_tgt"]) < 1e-12

    # Check exact match against dense linear solve at the chosen (log_gamma, eta)
    zm = res["zm"]
    zs = res["zs"]
    Ac = (Zc - zm) / zs
    At = (Zt - zm) / zs
    Yc = Yn - Yn.mean(axis=0, keepdims=True)
    g = math.exp(res["log_gamma"])
    eta = res["eta"]
    P_s, lam_s = res["P_s"], res["lam_s"]
    D_mat = (P_s * lam_s[None, :]) @ P_s.T if len(lam_s) > 0 else np.zeros((L, L))
    M = Ac.T @ Ac + g * np.eye(L) + eta * D_mat
    W_dense = np.linalg.solve(M, Ac.T @ Yc)
    assert np.max(np.abs(W_dense - res["W"])) < 1e-10

    hc_dense = (1.0 / n) + np.sum(Ac.T * np.linalg.solve(M, Ac.T), axis=0)
    mse_dense = float((((Yc - Ac @ W_dense) / (1.0 - hc_dense)[:, None]) ** 2).mean())
    assert abs(mse_dense - res["mse_loo"]) < 1e-10

    Ac_M_inv_AtT = Ac @ np.linalg.solve(M, At.T)
    vt_vec_dense = (1.0 / n) + np.sum(Ac_M_inv_AtT ** 2, axis=0)
    assert np.max(np.abs(vt_vec_dense - res["v_tgt_per_sample"])) < 1e-10


def test_woodbury_rank_k_update_matches_bruteforce_loo():
    """Verify exact K-sample LOO inside _fit_woodbury_tikhonov_update matches brute-force LOO."""
    rng = np.random.default_rng(22)
    n, K, L = 30, 6, 45
    Zc = rng.normal(size=(n, L))
    Yc = rng.normal(size=(n, 1))
    Zs = rng.normal(size=(K, L)) + 0.5
    Ys = rng.normal(size=(K, 1)) + 1.2
    zm = Zc.mean(axis=0, keepdims=True)
    zs = float(np.sqrt(((Zc - zm) ** 2).sum(axis=1).mean() + 1e-12))
    g = 1.5
    w = 8.0

    pred_fn, col_loo = _fit_woodbury_tikhonov_update(
        Zc, Yc, Zs, Ys, zm=zm, zs=zs, gamma=g, omegas=(w,)
    )
    assert pred_fn is not None

    # Brute-force leave-one-out over k=0..K-1
    Ac = (Zc - zm) / zs
    As = (Zs - zm) / zs
    ymu, ysd = Yc.mean(axis=0, keepdims=True), Yc.std(axis=0, keepdims=True)
    Ycn, Ysn = (Yc - ymu) / ysd, (Ys - ymu) / ysd
    Ac_a = np.hstack([Ac, np.ones((n, 1))])
    As_a = np.hstack([As, np.ones((K, 1))])
    pen = np.diag([g] * L + [1e-8])
    sq_errs = []
    for k in range(K):
        mask = np.arange(K) != k
        M_k = Ac_a.T @ Ac_a + pen + w * (As_a[mask].T @ As_a[mask])
        R_k = Ac_a.T @ Ycn + w * (As_a[mask].T @ Ysn[mask])
        Th_k = np.linalg.solve(M_k, R_k)
        pred_k = (As_a[k : k + 1] @ Th_k) * ysd + ymu
        sq_errs.append(float((Ys[k, 0] - pred_k[0, 0]) ** 2))
    assert abs(float(np.mean(sq_errs)) - float(col_loo[0])) < 1e-9


def test_stage1_inductive_invariance_and_stage2_covariate_shift():
    """Verify Stage 1 single-sample invariance and Stage 2 DI-Vopt shift closure + i.i.d. safety."""
    Xc, yc, _, _, lam = _make_synth_spectra(n=60, L=70, seed=3)
    rng = np.random.default_rng(4)
    # Stage 1 strictly inductive single-sample invariance
    p1, inf1 = fit_unified_spectral_pipeline(Xc, yc, steps=20, seed=0)
    assert inf1["stage"] == "inductive"
    X_te = Xc[:8] + 0.02 * rng.normal(size=(8, 70))
    assert np.max(np.abs(p1(X_te[:1]) - p1(X_te)[:1])) < 1e-12

    # Stage 2 on i.i.d. control: must not trigger aggressive eta > 0 degradation
    X_iid, y_iid, _, _, _ = _make_synth_spectra(n=60, L=70, seed=99)
    p2_iid, inf2_iid = fit_di_vopt_ridge(Xc, yc, X_iid, return_artifacts=True)
    art_iid = inf2_iid["artifacts"]
    assert np.max(np.abs(art_iid["predict_from_prep"](art_iid["transform_fn"](X_iid)) - p2_iid(X_iid))) < 1e-12
    assert float(np.sqrt(np.mean((p2_iid(X_iid) - y_iid[:, None]) ** 2))) < 0.25

    # Stage 2 on strong uninformative baseline drift where calibration has tiny drift
    # and target amplifies it (finite-sample correlation in cal -> variance explosion in tgt)
    from chemdl.prep_grid import fit_prep_grid
    drift_shape = np.cos(np.pi * lam)[None, :]
    Xc_d = Xc + 0.15 * rng.normal(size=(len(Xc), 1)) * drift_shape
    pg8, _, _ = fit_prep_grid(Xc_d, yc[:, None], grid="grid8")
    X_shift = X_iid + 3.0 * rng.normal(size=(len(X_iid), 1)) * drift_shape
    err_g8 = float(np.sqrt(np.mean((pg8(X_shift) - y_iid[:, None]) ** 2)))
    p2_sh, inf2_sh = fit_di_vopt_ridge(Xc_d, yc, X_shift, return_artifacts=True)
    err_sh = float(np.sqrt(np.mean((p2_sh(X_shift) - y_iid[:, None]) ** 2)))
    assert err_sh < 0.70 * err_g8 or err_sh < 0.35


def test_stage3_active_concept_shift_and_multitarget():
    """Verify Stage 3 closes additive+slope concept shift with zero leakage on 1D and 2D Y."""
    Xc, yc, _, _, _ = _make_synth_spectra(n=50, L=60, seed=5)
    Xt_all, yt_true, _, _, _ = _make_synth_spectra(n=80, L=60, seed=6)
    # Concept shift: y_tgt = 1.3 * y_true + 1.8
    yt_shift = 1.3 * yt_true + 1.8
    Xp, yp = Xt_all[:40], yt_shift[:40]
    Xe, ye = Xt_all[40:], yt_shift[40:]

    p2, inf2 = fit_unified_spectral_pipeline(Xc, yc, X_tgt_unlab=Xp)
    err_s2 = float(np.sqrt(np.mean((p2(Xe) - ye) ** 2)))

    # Confirm active selection requires zero labels
    art = inf2["artifacts"]
    sel, _ = select_vopt_active_samples(
        art["Z_cal_prep"], art["transform_fn"](Xp), art["v_tgt_per_sample"], k=6
    )
    assert len(sel) == 6 and len(set(sel.tolist())) == 6

    p3, inf3 = fit_unified_spectral_pipeline(
        Xc, yc, X_tgt_unlab=Xp, active_budget_k=6, oracle_label_fn=lambda idx: yp[idx]
    )
    assert inf3["stage"] == "active"
    err_s3 = float(np.sqrt(np.mean((p3(Xe) - ye) ** 2)))
    assert err_s3 < 0.35 * err_s2

    # 2D multi-target end-to-end check
    Yc2 = np.column_stack([yc, 0.5 * yc + 1.0])
    Yp2 = np.column_stack([yp, 0.5 * yp + 1.0])
    Ye2 = np.column_stack([ye, 0.5 * ye + 1.0])
    p3_2d, _ = fit_unified_spectral_pipeline(
        Xc, Yc2, X_tgt_unlab=Xp, active_budget_k=6, oracle_label_fn=lambda idx: Yp2[idx]
    )
    pred_2d = p3_2d(Xe)
    assert pred_2d.shape == Ye2.shape
    assert float(np.sqrt(np.mean((pred_2d - Ye2) ** 2))) < 0.35 * err_s2


def test_di_vopt_edge_cases_nt1_and_zero_shift():
    """Verify _score_di_vopt_operator handles nt=1, zero shift (Zt==Zc), and duplicate rows."""
    rng = np.random.default_rng(101)
    n, L = 24, 35
    Zc = rng.normal(size=(n, L))
    Yn = rng.normal(size=(n, 2))
    grid = np.array([-3.0, 0.0, 3.0])

    # nt = 1
    r1 = _score_di_vopt_operator(Zc, Zc[:1], Yn, grid, (0.0, 1.0, 4.0), 8, 0.98)
    assert np.isfinite(r1["risk"]) and np.all(np.isfinite(r1["W"]))

    # Exact zero shift (Zt == Zc): eta must stay 0.0
    r0 = _score_di_vopt_operator(Zc, Zc.copy(), Yn, grid, (0.0, 1.0, 4.0), 8, 0.98)
    assert r0["eta"] == 0.0
    assert abs(r0["var_tgt"] - r0["var_cal"]) < 1e-12

    # Duplicated target rows (rank-deficient At_c)
    Z_dup = np.vstack([Zc[:3], Zc[:3], Zc[:3]])
    rd = _score_di_vopt_operator(Zc, Z_dup, Yn, grid, (0.0, 1.0, 4.0), 8, 0.98)
    assert np.isfinite(rd["risk"]) and np.all(np.isfinite(rd["W"]))


def test_woodbury_rank_k_update_exact_with_eta_and_large_L():
    """Verify exactness of _fit_woodbury_tikhonov_update when L > n+K and eta > 0 with P_s."""
    rng = np.random.default_rng(202)
    n, K, L = 18, 5, 80
    Zc = rng.normal(size=(n, L))
    Yc = rng.normal(size=(n, 2))
    Zs = rng.normal(size=(K, L)) + 0.4
    Ys = rng.normal(size=(K, 2)) + 0.8
    zm = Zc.mean(axis=0, keepdims=True)
    zs = float(np.sqrt(((Zc - zm) ** 2).sum(axis=1).mean() + 1e-12))

    # Construct P_s with components orthogonal to span([Ac; As])
    P_raw = rng.normal(size=(L, 4))
    P_s, _ = np.linalg.qr(P_raw, mode="reduced")
    lam_s = np.array([12.0, 6.0, 3.0, 1.5])
    g, eta, w = 2.0, 4.0, 8.0

    pred_fn, col_loo = _fit_woodbury_tikhonov_update(
        Zc, Yc, Zs, Ys, zm=zm, zs=zs, gamma=g, eta=eta, P_s=P_s, lam_s=lam_s, omegas=(w,)
    )
    assert pred_fn is not None

    # Full dense (L+1)x(L+1) brute-force LOO and test prediction check
    Ac = (Zc - zm) / zs
    As = (Zs - zm) / zs
    ymu, ysd = Yc.mean(axis=0, keepdims=True), np.clip(Yc.std(axis=0, keepdims=True), 1e-9, None)
    Ycn, Ysn = (Yc - ymu) / ysd, (Ys - ymu) / ysd
    Ac_a = np.hstack([Ac, np.ones((n, 1))])
    As_a = np.hstack([As, np.ones((K, 1))])
    M_base = Ac_a.T @ Ac_a + np.diag([g] * L + [1e-8])
    M_base[:L, :L] += eta * ((P_s * lam_s[None, :]) @ P_s.T)

    # Prediction match on unseen Zq
    Zq = rng.normal(size=(7, L))
    Aq_a = np.hstack([(Zq - zm) / zs, np.ones((7, 1))])
    Th_full = np.linalg.solve(M_base + w * (As_a.T @ As_a), Ac_a.T @ Ycn + w * (As_a.T @ Ysn))
    pred_dense = (Aq_a @ Th_full) * ysd + ymu
    assert np.max(np.abs(pred_fn(Zq) - pred_dense)) < 1e-9

    # Brute-force K-sample LOO match
    sq_errs = []
    for k in range(K):
        mask = np.arange(K) != k
        M_k = M_base + w * (As_a[mask].T @ As_a[mask])
        R_k = Ac_a.T @ Ycn + w * (As_a[mask].T @ Ysn[mask])
        Th_k = np.linalg.solve(M_k, R_k)
        pk = (As_a[k : k + 1] @ Th_k) * ysd + ymu
        sq_errs.append((Ys[k] - pk[0]) ** 2)
    np.testing.assert_allclose(col_loo, np.mean(sq_errs, axis=0), atol=1e-9)


def test_ridge_sbc_k2_exact_loo_and_slope_guard():
    """Verify _fit_ridge_sbc at K=2 computes exact LOO and guards against negative total slope."""
    yh_2 = np.array([[1.0], [3.0]])
    y_2 = np.array([[2.0], [4.5]])
    pred_2, loo_2 = _fit_ridge_sbc(yh_2, y_2)
    # Exact LOO for bias-only at K=2: leave-0-out uses res[1]=1.5, error=(1.0-1.5)=-0.5;
    # leave-1-out uses res[0]=1.0, error=(1.5-1.0)=0.5 => mean sq = 0.25
    assert abs(float(loo_2[0]) - 0.25) < 1e-12
    assert pred_2(np.array([[2.0]])).shape == (1, 1)

    # Anti-correlated noisy points that would invert slope without guard
    yh_neg = np.array([[0.0], [1.0], [2.0], [3.0]])
    y_neg = np.array([[5.0], [3.0], [1.0], [-1.0]])
    pred_neg, _ = _fit_ridge_sbc(yh_neg, y_neg, alphas=(0.01,))
    out = pred_neg(np.array([[0.0], [1.0]]))
    eff_slope = float(out[1, 0] - out[0, 0])
    assert eff_slope >= 0.2 - 1e-12


def test_phys18_ops_and_single_sample_consistency():
    """Verify ops_bank='phys18' produces finite predictions matching single-sample vs batch calls."""
    Xc, yc, _, _, _ = _make_synth_spectra(n=48, L=80, seed=7)
    X_iid, _, _, _, _ = _make_synth_spectra(n=24, L=80, seed=8)
    pred, inf = fit_di_vopt_ridge(Xc, yc, X_iid, ops_bank="phys18", return_artifacts=True)
    assert inf["ops_bank"] == "phys18"
    p_batch = pred(X_iid)
    assert np.isfinite(p_batch).all()
    p_single = pred(X_iid[:1])
    np.testing.assert_allclose(p_single, p_batch[:1], atol=1e-10)


def test_orthogonal_gated_target_centering_safety_and_recovery():
    """Verify target centering stays OFF on i.i.d. data and activates on orthogonal additive shift."""
    Xc, yc, _, _, lam = _make_synth_spectra(n=60, L=80, seed=9)
    X_iid, _, _, _, _ = _make_synth_spectra(n=40, L=80, seed=10)
    _, inf_iid = fit_di_vopt_ridge(Xc, yc, X_iid, ops_bank="phys10", allow_target_center=True)
    assert inf_iid["target_centered"] is False

    # Construct strong additive instrument offset with >=45% out-of-manifold energy
    from chemdl.unified_pipeline import _score_di_vopt_operator
    orth_vec = np.sin(5.0 * np.pi * lam) * np.cos(3.0 * np.pi * lam)
    orth_vec = orth_vec - (orth_vec @ Xc.T @ np.linalg.pinv(Xc @ Xc.T) @ Xc)
    orth_vec = orth_vec / max(float(np.linalg.norm(orth_vec)), 1e-12)
    _, _, Vt_c = np.linalg.svd(Xc - Xc.mean(0, keepdims=True), full_matrices=False)
    shift_vec = 12.0 * orth_vec + 12.0 * Vt_c[1]
    X_shift = X_iid + shift_vec[None, :]
    yn = ((yc - yc.mean()) / yc.std())[:, None]
    grid = np.linspace(-4.0, 4.0, 9)

    r_no = _score_di_vopt_operator(Xc, X_shift, yn, grid, (0.0,), 8, 0.98, allow_target_center=False)
    r_tc = _score_di_vopt_operator(Xc, X_shift, yn, grid, (0.0,), 8, 0.98, allow_target_center=True)
    assert r_no["target_centered"] is False
    assert r_tc["target_centered"] is True
    assert r_tc["risk"] < 0.95 * r_no["risk"]


def test_sig2_mode_ablation_contract():
    """Verify sig2_mode='source_mse' vs default 'loo_norm' and invalid mode rejection."""
    import pytest
    Xc, yc, _, _, _ = _make_synth_spectra(n=48, L=80, seed=11)
    X_iid, _, _, _, _ = _make_synth_spectra(n=24, L=80, seed=12)
    cache = {}
    _, inf_def = fit_di_vopt_ridge(Xc, yc, X_iid, ops_bank="phys10", _cal_cache=cache)
    _, inf_mse = fit_di_vopt_ridge(Xc, yc, X_iid, ops_bank="phys10", sig2_mode="source_mse", _cal_cache=cache)
    assert inf_mse["sig2"] > inf_def["sig2"]
    with pytest.raises(ValueError, match="sig2_mode"):
        fit_di_vopt_ridge(Xc, yc, X_iid, ops_bank="phys10", sig2_mode="bad_mode")


@pytest.mark.parametrize("name", ["X_cal", "Y_cal", "X_tgt_unlab"])
def test_di_vopt_rejects_nonfinite_training_data(name):
    X, y, *_ = _make_synth_spectra(n=12, L=20)
    inputs = {"X_cal": X, "Y_cal": y, "X_tgt_unlab": X.copy()}
    inputs[name].flat[0] = np.nan
    with pytest.raises(ValueError, match=name):
        fit_di_vopt_ridge(**inputs)


def test_di_vopt_reused_cache_matches_new_fit_after_inplace_changes():
    X, y, *_ = _make_synth_spectra(n=20, L=20)
    target = X[::2].copy()
    grid = np.array([-3., 0.])
    cache = {}

    def fit(cache):
        pred, info = fit_di_vopt_ridge(X, y, target, etas=(0.,), lg_grid=grid,
                                       ops_bank="grid8", _cal_cache=cache)
        return info["chosen"], info["log_gamma"], pred(target)

    fit(cache)
    for a in (y, X, grid):
        if a is grid:
            a += 1.5
        else:
            a *= -1.
        cached, fresh = fit(cache), fit(None)
        assert cached[:2] == fresh[:2]
        np.testing.assert_allclose(cached[2], fresh[2], rtol=1e-12, atol=1e-12)
