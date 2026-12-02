"""Calibration-only Grid6 and fractional-derivative baselines for quantitative spectra."""
from functools import partial

import numpy as np
import torch

from .diffprep_phys import best_loo_log_gamma_primal_dual, exact_loo_ridge_primal_dual
from .transfer import PREPS


def fit_ridge_loo_exact(X_tr, Y_tr, lg_grid=None):
    """Return a predictor (always N x M) and per-sample, target-averaged PRESS losses.

    The Allen residuals condition on the global feature scale of the calibration set.
    All targets have equal weight after calibration-only standardization.
    """
    x = torch.as_tensor(np.asarray(X_tr, dtype=np.float64))
    y = torch.as_tensor(np.asarray(Y_tr, dtype=np.float64))
    if y.ndim == 1:
        y = y[:, None]
    if (x.ndim != 2 or y.ndim != 2 or len(x) < 2 or len(y) != len(x)
            or x.shape[1] == 0 or y.shape[1] == 0):
        raise ValueError("Expected matching calibration matrices with at least two samples")
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Calibration data must be finite")
    grid = np.linspace(-7.0, 2.5, 25) if lg_grid is None else np.asarray(lg_grid, dtype=np.float64)
    mu, sd = y.mean(0), y.std(0).clamp_min(1e-9)
    yn = (y - mu) / sd
    choice = best_loo_log_gamma_primal_dual(x, yn, grid)
    gamma = x.new_tensor(np.exp(choice.log_gamma))
    residuals, center, scale, weights = exact_loo_ridge_primal_dual(x, yn, gamma)

    def predict(samples):
        samples = torch.as_tensor(np.asarray(samples, dtype=np.float64))
        if samples.ndim != 2 or samples.shape[1] != weights.shape[0]:
            raise ValueError("Prediction matrix must have calibration wavelength count")
        return ((((samples - center) / scale) @ weights) * sd + mu).numpy()

    return predict, residuals.square().mean(1).numpy()


def _fractional_grid_transform(x, alpha, ws, common_scale):
    """4P subgrid at wc=1 and sigma=0, with its 17 taps and replicate-left boundary."""
    centered = x - x.mean(axis=1, keepdims=True)
    scale = np.maximum(x.std(axis=1, keepdims=True, ddof=1), 1e-4) if ws else common_scale
    z = centered / scale
    if alpha == 0:
        return z
    taps = 17
    padded = np.pad(z, ((0, 0), (taps-1, 0)), mode="edge")
    out = z.copy()
    coefficient = 1.0
    for lag in range(1, taps):
        coefficient *= (lag - 1 - alpha) / lag
        start = taps - 1 - lag
        out += coefficient * padded[:, start:start + z.shape[1]]
    return out


def fit_prep_grid(X_tr, Y_tr, grid="grid6", lg_grid=None):
    """Select a fixed operator by training PRESS. Return predictor, name and loss map.

    Grid6 uses textbook SG filters; Grid8 adds reverse-order sg1+snv and sg2+snv;
    the FOD grid uses GL derivatives with no Gaussian smoothing; A1 (16) and A1_18 (18)
    are unions of Grid6/Grid8 with FOD. Ties retain the first operator in enumeration order.
    """
    x = np.asarray(X_tr, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2:
        raise ValueError("Expected a calibration matrix with at least two samples")

    def _grid6_candidates():
        if x.shape[1] < 15:
            raise ValueError("Grid6 SG2 requires at least 15 wavelengths")
        cands = {k: PREPS[k] for k in ("raw", "snv", "sg1", "sg2")}
        for k in ("sg1", "sg2"):
            cands["snv+" + k] = lambda a, op=PREPS[k]: op(PREPS["snv"](a))
        return cands

    def _grid8_candidates():
        cands = _grid6_candidates()
        for k in ("sg1", "sg2"):
            cands[k + "+snv"] = lambda a, op=PREPS[k]: PREPS["snv"](op(a))
        return cands

    def _fod_candidates():
        if x.shape[1] < 2:
            raise ValueError("FOD row scales require at least two wavelengths")
        common_scale = np.maximum(x.std(axis=1, ddof=1), 1e-4).mean()
        return {
            f"ws={ws},alpha={alpha:g}": partial(_fractional_grid_transform,
                alpha=alpha, ws=ws, common_scale=common_scale)
            for ws in (0, 1) for alpha in (0, 0.5, 1, 1.5, 2)
        }

    if grid == "grid6":
        candidates = _grid6_candidates()
    elif grid == "grid8":
        candidates = _grid8_candidates()
    elif grid == "fod":
        candidates = _fod_candidates()
    elif grid == "a1":
        candidates = _grid6_candidates()
        candidates.update(_fod_candidates())
    elif grid == "a1_18":
        candidates = _grid8_candidates()
        candidates.update(_fod_candidates())
    else:
        raise ValueError("grid must be 'grid6', 'grid8', 'fod', 'a1', or 'a1_18'")

    losses = {}
    best_loss = np.inf
    winner = None
    for name, transform in candidates.items():
        model, sq = fit_ridge_loo_exact(transform(x), Y_tr, lg_grid=lg_grid)
        losses[name] = float(sq.mean())
        if losses[name] < best_loss:
            best_loss = losses[name]
            winner = name
            best_model = model
            best_transform = transform

    if winner is None:
        raise ValueError("No preprocessing candidate produced a finite PRESS score")

    def predict(samples):
        samples = np.asarray(samples, dtype=np.float64)
        if samples.ndim != 2 or samples.shape[1] != x.shape[1]:
            raise ValueError("Prediction matrix must have calibration wavelength count")
        return best_model(best_transform(samples))

    return predict, winner, losses
