import numpy as np
import pytest

from _audit.wf20261202_01_risk_probe import loo_prediction_variance, synthetic_controls
from chemdl.unified_pipeline import _fit_isotropic_calibration


@pytest.mark.parametrize("shape", [(14, 5), (8, 12)])
def test_deleted_variance_matches_explicit_leave_one_out_noise_weights(shape):
    rng = np.random.default_rng(23)
    x = rng.normal(size=shape) + 2
    cal = _fit_isotropic_calibration(x, rng.normal(size=(len(x), 2)))
    in_sample, heldout = loo_prediction_variance(cal, -1.5)
    design = np.column_stack((np.ones(len(x)), cal["Ac"]))
    penalty = np.diag([0., *np.full(x.shape[1], np.exp(-1.5))])
    for i, row in enumerate(design):
        for train, expected in ((design, in_sample[i]), (np.delete(design, i, axis=0), heldout[i])):
            weights = row @ np.linalg.solve(train.T @ train + penalty, train.T)
            assert expected == pytest.approx(weights @ weights)


def test_target_disagreement_on_identical_and_broadened_spectra():
    controls = synthetic_controls()
    for field in ("anchor_disagreement", "path_disagreement"):
        assert controls["identical_pool"][field]["positive_excess_mse"] == pytest.approx(0., abs=1e-12)
        assert controls["weak_axis_broadening"][field]["positive_excess_mse"] > 0
