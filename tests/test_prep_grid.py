import numpy as np
import pytest

from chemdl.prep_grid import fit_prep_grid, fit_ridge_loo_exact


def test_allen_losses_match_explicit_loo_with_fixed_scales():
    rng = np.random.default_rng(41)
    x = rng.normal(size=(13, 5))
    y = rng.normal(size=(13, 2)) * [1, 17] + [3, -5]
    pred, squared = fit_ridge_loo_exact(x, y)
    scale = np.sqrt(np.sum((x-x.mean(0))**2) / len(x) + 1e-12)
    z = x / scale
    yn = (y - y.mean(0)) / y.std(0, ddof=1)
    paths = []
    for gamma in np.exp(np.linspace(-7, 2.5, 25)):
        errors = []
        for i in range(len(z)):
            train = np.arange(len(z)) != i
            a, b = z[train], yn[train]
            ac = a - a.mean(0)
            w = np.linalg.solve(ac.T @ ac + gamma*np.eye(x.shape[1]), ac.T @ (b-b.mean(0)))
            residual = yn[i] - b.mean(0) - (z[i]-a.mean(0)) @ w
            errors.append(np.mean(residual**2))
        paths.append(errors)
    np.testing.assert_allclose(squared, paths[np.argmin(np.mean(paths, axis=1))], atol=1e-9)
    np.testing.assert_allclose(pred(x).mean(0), y.mean(0), atol=1e-9)


@pytest.mark.parametrize(("grid", "count"), [("grid6", 6), ("fod", 10)])
def test_grid_is_inductive_for_multiple_targets(grid, count):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(20, 19))
    y = rng.normal(size=(17, 3))
    pred, name, losses = fit_prep_grid(x[:17], y, grid)
    assert len(losses) == count
    assert name == min(losses, key=losses.get)
    assert pred(x[17:]).shape == (3, 3)
    np.testing.assert_allclose(pred(x[17:18]), pred(x[17:])[:1], atol=1e-10)
