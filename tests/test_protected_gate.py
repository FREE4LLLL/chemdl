"""Controls for source-response protection in target centering."""

from itertools import product

import numpy as np
import pytest

from chemdl.unified_pipeline import (
    DEFAULT_LG_GRID,
    _score_di_vopt_operator,
    fit_di_vopt_ridge,
    fit_unified_spectral_pipeline,
)


def test_protected_gate_preserves_low_variance_analyte_shift():
    # Same source, pool and independent test draws as check_gate.py.
    rng = np.random.default_rng(29)
    basis, _ = np.linalg.qr(rng.normal(size=(30, 4)))
    scales = [1, 0.04, 0.01, 0.005]
    source = rng.normal(size=(60, 4)) * scales
    pool = rng.normal(size=(40, 4)) * scales
    test = rng.normal(size=(100, 4)) * scales
    source[:, 1] -= source[:, 1].mean()
    pool[:, 1] += 0.8
    test[:, 1] += 0.8
    source_x, pool_x, test_x = (coords @ basis.T for coords in (source, pool, test))

    base, _ = fit_di_vopt_ridge(source_x, source[:, 1], pool_x, ops_bank="phys18")
    default, default_info = fit_di_vopt_ridge(
        source_x, source[:, 1], pool_x, ops_bank="phys18", allow_target_center=True,
    )
    pca, pca_info = fit_di_vopt_ridge(
        source_x, source[:, 1], pool_x, ops_bank="phys18", allow_target_center=True,
        target_center_protection="pca",
    )
    protected, protected_info = fit_unified_spectral_pipeline(
        source_x, source[:, 1], X_tgt_unlab=pool_x, ops_bank="phys18",
        allow_target_center=True, target_center_protection="response",
    )
    assert pca_info["target_centered"] is default_info["target_centered"] is True
    np.testing.assert_array_equal(default(test_x), pca(test_x))
    assert np.sqrt(np.mean((pca(test_x).ravel() - test[:, 1]) ** 2)) > 0.7
    assert protected_info["response_veto"]
    assert protected_info["orth_ratio"] < 1e-8
    assert not protected_info["target_centered"]
    np.testing.assert_array_equal(protected(test_x), base(test_x).ravel())
    assert np.sqrt(np.mean((protected(test_x) - test[:, 1]) ** 2)) < 0.001


@pytest.mark.parametrize("analyte_shift, optical_shift, centered, veto", [
    (0.0, 0.0, False, False),
    (0.0, 0.8, True, False),
    (0.2, 0.8, False, True),
])
def test_protected_gate_orthogonal_and_mixed_shift_controls(analyte_shift, optical_shift, centered, veto):
    # Independent balanced signs fix the true response direction. Disable
    # domain Tikhonov to isolate the target centering gate and its risk check.
    design = np.tile(list(product((-1.0, 1.0), repeat=4)), (4, 1))
    source = np.zeros((len(design), 30))
    source[:, :3] = design[:, :3] * [1.0, 0.04, 0.01]
    response = design[:, 1] + 0.1 * design[:, 3]
    y = np.column_stack([response, -response, np.zeros(len(design))])
    target = source.copy()
    target[:, 1] += analyte_shift
    target[:, 2] += optical_shift

    result = _score_di_vopt_operator(
        source, target, y, DEFAULT_LG_GRID, (0.0,), 16, 0.98,
        allow_target_center=True, target_center_protection="response",
    )
    assert result["response_rank"] == 1
    assert result["protected_rank"] == 2
    assert result["response_veto"] is veto
    assert result["target_centered"] is centered
    if optical_shift:
        assert result["orth_ratio"] > 0.95
    else:
        assert result["orth_ratio"] < 1e-8
