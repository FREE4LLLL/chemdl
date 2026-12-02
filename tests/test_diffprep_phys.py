import numpy as np
import pytest
import torch
from scipy.fft import dct, idct

from chemdl.diffprep import _best_loo_log_gamma_eigh, exact_loo_ridge_residuals
from chemdl.diffprep_phys import (
    DCTRieszPhys5P,
    best_loo_log_gamma_primal_dual,
    exact_loo_ridge_primal_dual,
    fit_phys5p_ridge,
    torch_dct2_ortho,
    torch_idct2_ortho,
)
from chemdl.prep_grid import fit_prep_grid


@pytest.mark.parametrize("L", [16, 100, 101, 700, 2635])
def test_torch_dct2_idct2_matches_scipy_and_autograd(L):
    rng = np.random.default_rng(17 + L)
    x_np = rng.normal(size=(4, L))
    x_t = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)

    y_t = torch_dct2_ortho(x_t)
    y_s = dct(x_np, type=2, axis=-1, norm="ortho")
    np.testing.assert_allclose(y_t.detach().numpy(), y_s, atol=1e-12)

    xr_t = torch_idct2_ortho(y_t)
    xr_s = idct(y_s, type=2, axis=-1, norm="ortho")
    np.testing.assert_allclose(xr_t.detach().numpy(), xr_s, atol=1e-12)
    np.testing.assert_allclose(xr_t.detach().numpy(), x_np, atol=1e-12)

    (y_t[:, 1:] ** 2).sum().backward()
    assert x_t.grad is not None and torch.isfinite(x_t.grad).all()
    assert float(x_t.grad.abs().max()) > 0.0


@pytest.mark.parametrize("n,L", [(18, 45), (60, 20)])
def test_primal_dual_loo_and_gamma_search_exact_match(n, L):
    rng = np.random.default_rng(1000 + n + L)
    Z_np = rng.normal(size=(n, L))
    Y_np = rng.normal(size=(n, 3))
    Z1 = torch.tensor(Z_np, dtype=torch.float64, requires_grad=True)
    Z2 = torch.tensor(Z_np, dtype=torch.float64, requires_grad=True)
    Y_t = torch.tensor(Y_np, dtype=torch.float64)
    g1 = torch.tensor(0.08, dtype=torch.float64, requires_grad=True)
    g2 = torch.tensor(0.08, dtype=torch.float64, requires_grad=True)

    e_dual, zm1, zs1, da = exact_loo_ridge_residuals(Z1, Y_t, g1)
    W_dual = ((Z1 - zm1) / zs1).t() @ da
    e_pd, zm2, zs2, W_pd = exact_loo_ridge_primal_dual(Z2, Y_t, g2)

    np.testing.assert_allclose(e_pd.detach().numpy(), e_dual.detach().numpy(), atol=1e-11)
    np.testing.assert_allclose(W_pd.detach().numpy(), W_dual.detach().numpy(), atol=1e-11)

    (e_dual ** 2).mean().backward()
    (e_pd ** 2).mean().backward()
    np.testing.assert_allclose(Z2.grad.numpy(), Z1.grad.numpy(), atol=1e-11)
    np.testing.assert_allclose(float(g2.grad), float(g1.grad), atol=1e-11)

    grid = np.linspace(-10.0, 2.5, 20)
    ch1 = _best_loo_log_gamma_eigh(Z1.detach(), Y_t, grid)
    ch2 = best_loo_log_gamma_primal_dual(Z2.detach(), Y_t, grid)
    assert ch1.log_gamma == pytest.approx(ch2.log_gamma, abs=1e-12)
    assert ch1.loss == pytest.approx(ch2.loss, abs=1e-11)


def test_boundary_grad_at_v0_and_zero_phase_peak_preservation():
    L = 101
    center = 50
    lam = np.arange(L, dtype=np.float64)
    peak = np.exp(-0.5 * ((lam - center) / 4.0) ** 2)[None, :]
    x = torch.tensor(peak, dtype=torch.float64)

    # 1. Non-zero gradient at v=0 (fixes Problem A4)
    mod_dct = DCTRieszPhys5P(L, wc=1.0, ws_pre=0.0, alpha=1.5, v=0.0, ws_post=0.0, ablation_mode="dct_5p")
    out_dct = mod_dct(x)
    (out_dct ** 2).sum().backward()
    assert abs(float(mod_dct.l_v.grad)) > 1e-4

    # 2. Zero-phase peak preservation (fixes Problem A7: 0-lag vs negative lag in causal GL)
    with torch.no_grad():
        mod_even = DCTRieszPhys5P(L, wc=0.0, ws_pre=0.0, alpha=2.0, v=1.0, ws_post=0.0, ablation_mode="dct_5p")
        y_dct = mod_even(x).squeeze(0).numpy()
        lag_dct = int(np.argmax(y_dct)) - center
        assert lag_dct == 0
        np.testing.assert_allclose(y_dct, y_dct[::-1], atol=1e-12)

        mod_gl = DCTRieszPhys5P(L, wc=0.0, ws_pre=0.0, alpha=2.0, v=1.0, ws_post=0.0, ablation_mode="gl_4p")
        y_gl = mod_gl(x).squeeze(0).numpy()
        # Causal GL shifts the positive trough/peak away from 0-lag
        lag_gl = int(np.argmax(np.abs(y_gl))) - center
        assert lag_gl != 0


def test_fit_phys5p_and_a1_union_are_inductive():
    rng = np.random.default_rng(2026)
    n, L = 36, 40
    t = np.linspace(-1, 1, L)
    X = np.exp(-0.5 * ((t - 0.1) / 0.15) ** 2)[None, :] * rng.uniform(0.7, 1.3, (n, 1))
    X += rng.normal(0.0, 0.01, size=(n, L))
    Y = rng.normal(size=(n, 2))

    pred_a1, winner_a1, losses_a1 = fit_prep_grid(X[:28], Y[:28], grid="a1")
    assert len(losses_a1) == 16
    assert winner_a1 == min(losses_a1, key=losses_a1.get)
    p_batch_a1 = pred_a1(X[28:])
    p_single_a1 = pred_a1(X[28:29])
    assert p_batch_a1.shape == (8, 2)
    np.testing.assert_allclose(p_single_a1, p_batch_a1[:1], atol=1e-12)

    pred_5p, info_5p = fit_phys5p_ridge(X[:28], Y[:28], mode="dct_5p", steps=20, t_gate=1.5, seed=0)
    assert info_5p["mode"] == "dct_5p"
    p_batch = pred_5p(X[28:])
    p_single = pred_5p(X[28:29])
    assert p_batch.shape == (8, 2)
    np.testing.assert_allclose(p_single, p_batch[:1], atol=1e-12)


@pytest.mark.parametrize("n,L", [(18, 40), (50, 20)])
def test_vopt_risk_primal_dual_and_iid_zero_excess(n, L):
    from chemdl.diffprep_phys import exact_vopt_target_risk_primal_dual

    rng = np.random.default_rng(300 + n + L)
    Zc_np = rng.normal(size=(n, L))
    Zt_np = rng.normal(size=(24, L)) * 1.4
    Y_np = rng.normal(size=(n, 2))
    Zc = torch.tensor(Zc_np, dtype=torch.float64, requires_grad=True)
    Zt = torch.tensor(Zt_np, dtype=torch.float64, requires_grad=True)
    Y = torch.tensor(Y_np, dtype=torch.float64)
    g = torch.tensor(0.12, dtype=torch.float64, requires_grad=True)

    # Check exact i.i.d. identity: Z_tgt == Z_cal => var_tgt == var_cal
    rk_id, _, vt_id, vc_id, _, _, _ = exact_vopt_target_risk_primal_dual(Zc, Y, Zc.detach(), g)
    assert float(torch.abs(vt_id - vc_id).detach().item()) < 1e-12

    # Check gradients flow cleanly for both n<=L (dual) and n>L (primal)
    rk, _, vt, vc, _, _, _ = exact_vopt_target_risk_primal_dual(Zc, Y, Zt, g)
    assert float(vt.detach().item()) > float(vc.detach().item())
    rk.backward()
    assert Zc.grad is not None and torch.isfinite(Zc.grad).all()
    assert Zt.grad is not None and torch.isfinite(Zt.grad).all()
    assert g.grad is not None and torch.isfinite(g.grad)


def test_grid8_a118_mk5p_and_vopt_inductive():
    from chemdl.diffprep_phys import fit_mk_phys5p_ridge, fit_vopt_grid8_ridge, fit_vopt_phys5p_ridge

    rng = np.random.default_rng(77)
    n, L = 40, 32
    t = np.linspace(-1, 1, L)
    X = np.exp(-0.5 * ((t - 0.1) / 0.15) ** 2)[None, :] * rng.uniform(0.7, 1.3, (n, 1))
    X += rng.normal(0.0, 0.01, size=(n, L))
    Y = rng.normal(size=(n, 2))

    p8, w8, l8 = fit_prep_grid(X[:28], Y[:28], grid="grid8")
    p18, w18, l18 = fit_prep_grid(X[:28], Y[:28], grid="a1_18")
    assert len(l8) == 8 and len(l18) == 18
    assert w8 == min(l8, key=l8.get) and w18 == min(l18, key=l18.get)
    np.testing.assert_allclose(p8(X[28:29]), p8(X[28:])[:1], atol=1e-12)
    np.testing.assert_allclose(p18(X[28:29]), p18(X[28:])[:1], atol=1e-12)

    pmk, inf_mk = fit_mk_phys5p_ridge(X[:28], Y[:28], steps=15, mk_steps=15, seed=0)
    assert inf_mk["training_mode"] == "multi_kernel_optimization"
    assert len(inf_mk["view_weights"]) == 11
    np.testing.assert_allclose(pmk(X[28:29]), pmk(X[28:])[:1], atol=1e-12)

    pvg, inf_vg = fit_vopt_grid8_ridge(X[:28], Y[:28], X[28:])
    assert inf_vg["chosen"] in l8
    np.testing.assert_allclose(pvg(X[28:29]), pvg(X[28:])[:1], atol=1e-12)

    pv5, inf_v5 = fit_vopt_phys5p_ridge(X[:28], Y[:28], X[28:], steps=15, seed=0)
    assert np.isfinite(inf_v5["vopt_risk"])
    np.testing.assert_allclose(pv5(X[28:29]), pv5(X[28:])[:1], atol=1e-12)
