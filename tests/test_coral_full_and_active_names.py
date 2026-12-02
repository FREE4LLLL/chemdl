import numpy as np
from scipy.linalg import sqrtm

from chemdl.unified_pipeline import _build_phys10_ops, fit_coral_ridge, fit_unified_spectral_pipeline


def test_full_coral_matches_dense_whitening_and_recoloring():
    rng = np.random.default_rng(604)
    xs = rng.normal(size=(27, 38))
    xt = rng.normal(size=(33, 38)) + 0.3
    xe = rng.normal(size=(7, 38))
    y = rng.normal(size=(27, 2))
    reg, lg = 0.05, -2.
    predict, info = fit_coral_ridge(xs, y, xt, full_rank=True, lg_grid=[lg], reg=reg)
    assert (info["alignment_space"], info["alignment_dim"]) == ("full", 38)
    op = _build_phys10_ops(xs)[info["chosen"]]
    s, t = op(xs), op(xt)
    target_mean = t.mean(0)
    cs = np.cov(s.T) + reg * np.eye(s.shape[1])
    ct = np.cov(t.T) + reg * np.eye(t.shape[1])
    aligned = (s - s.mean(0)) @ np.linalg.solve(sqrtm(cs), sqrtm(ct))
    zs = np.sqrt(np.square(aligned).sum(1).mean() + 1e-12)
    design = aligned / zs
    w = np.linalg.solve(design.T @ design + np.exp(lg) * np.eye(s.shape[1]),
                        design.T @ (y - y.mean(0)))
    expected = ((op(xe) - target_mean) / zs) @ w + y.mean(0)
    np.testing.assert_allclose(predict(xe), expected, atol=1e-10, rtol=1e-10)
    _, default = fit_coral_ridge(xs, y, xt, lg_grid=[lg], reg=reg)
    assert (default["alignment_space"], default["alignment_dim"]) == ("source_pca", 24)


def test_active_pipeline_names_each_sbc_after_its_base_model():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(24, 20))
    pool = rng.normal(size=(12, 20))
    _, info = fit_unified_spectral_pipeline(x, x[:, 1], X_tgt_unlab=pool,
            sel_idx=[1, 2, 4, 5], Y_tgt_sel=pool[[1, 2, 4, 5], 1], lg_grid=[-1., 0.])
    assert {"grid8_sbc", "stage2_sbc"} <= info["loo_scores_norm"].keys()
    assert "stage1_ridge_sbc" not in info["loo_scores_norm"]
