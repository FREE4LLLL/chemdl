"""Zero-phase DCT-II Riesz bi-stage shrinkage (5P-DCT-Riesz) and exact Primal-Dual Allen-PRESS LOO."""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .diffprep import stretched_sigmoid
from .transfer import PREPS

DEFAULT_LG_GRID: np.ndarray = np.linspace(-10.0, 2.5, 30)


class _LooGammaChoice(NamedTuple):
    """Exact-LOO regularization grid-search result."""

    loss: float
    log_gamma: float


def _inv_stretched_sigmoid(p: float, bound: float = 3.5) -> float:
    """Inverse of stretched_sigmoid(z, bound) on [0, 1]."""
    pc = max(0.0, min(1.0, float(p)))
    if pc <= 0.0:
        return -bound
    if pc >= 1.0:
        return bound
    s0 = 1.0 / (1.0 + math.exp(bound))
    sig = s0 + pc * (1.0 - 2.0 * s0)
    return math.log(sig / (1.0 - sig))


def torch_dct2_ortho(x: torch.Tensor) -> torch.Tensor:
    """Exact O(L log L) Makhoul FFT-based orthonormal DCT-II along the last axis.

    Matches ``scipy.fft.dct(x, type=2, axis=-1, norm='ortho')`` to machine precision
    for arbitrary even or odd length ``L >= 1`` and supports full PyTorch autograd.
    """
    L = x.shape[-1]
    if L == 1:
        return x
    v = torch.cat([x[..., ::2], x[..., 1::2].flip(-1)], dim=-1)
    Vf = torch.fft.fft(v, dim=-1)
    k = torch.arange(L, dtype=x.dtype, device=x.device)
    angle = -math.pi * k / (2.0 * L)
    twiddle = torch.complex(torch.cos(angle), torch.sin(angle))
    y = (Vf * twiddle).real
    scale = torch.full((L,), math.sqrt(2.0 / L), dtype=x.dtype, device=x.device)
    scale[0] = math.sqrt(1.0 / L)
    return y * scale


def torch_idct2_ortho(y: torch.Tensor) -> torch.Tensor:
    """Exact O(L log L) Makhoul FFT-based orthonormal IDCT-II (DCT-III) along the last axis.

    Matches ``scipy.fft.idct(y, type=2, axis=-1, norm='ortho')`` to machine precision
    for arbitrary even or odd length ``L >= 1`` and supports full PyTorch autograd.
    """
    L = y.shape[-1]
    if L == 1:
        return y
    ys = y.clone()
    ys[..., 0] = ys[..., 0] * math.sqrt(L)
    ys[..., 1:] = ys[..., 1:] * math.sqrt(L / 2.0)
    im = torch.zeros_like(ys)
    im[..., 1:] = -ys[..., 1:].flip(-1)
    k = torch.arange(L, dtype=y.dtype, device=y.device)
    angle = math.pi * k / (2.0 * L)
    Z = torch.complex(ys, im) * torch.complex(torch.cos(angle), torch.sin(angle))
    v = torch.fft.ifft(Z, dim=-1).real
    x = torch.empty_like(v)
    n_even = (L + 1) // 2
    x[..., ::2] = v[..., :n_even]
    x[..., 1::2] = v[..., n_even:].flip(-1)
    return x


def exact_loo_ridge_primal_dual(
    Z: torch.Tensor, Y: torch.Tensor, gamma: torch.Tensor | float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact O(min(n, L)^3) Primal-Dual switching Allen-PRESS LOO residuals with unpenalized intercept.

    Uses the n x n dual Cholesky formulation when n <= L and the L x L primal Woodbury
    Cholesky formulation when n > L. Both share the exact calibration-set Frobenius
    scale z_scale = sqrt(mean_i ||Z_{c,i}||_2^2 + 1e-12) and return identical residuals
    and gradients to float64 precision (< 1e-13).

    Scope: residuals condition on the calibration-set z_mean, z_scale, and fixed gamma.
    Supergradients are computed via reverse-mode AD through this closed-form solve.

    Returns ``(e_loo, z_mean, z_scale, W)`` where ``W`` has shape ``(L, M)``.
    """
    Z64 = Z.double()
    Y64 = Y.double()
    if Y64.ndim == 1:
        Y64 = Y64.unsqueeze(1)
    n, L = Z64.shape
    z_mean = Z64.mean(dim=0, keepdim=True)
    Zc = Z64 - z_mean
    z_scale = torch.sqrt((Zc * Zc).sum(dim=1).mean() + 1e-12)
    Zt = Zc / z_scale
    Yc = Y64 - Y64.mean(dim=0, keepdim=True)

    g = torch.as_tensor(gamma, dtype=torch.float64, device=Z64.device).clamp(1e-7, 1e3)
    if n <= L:
        eye_n = torch.eye(n, dtype=torch.float64, device=Z64.device)
        K = Zt @ Zt.t() + g * eye_n
        L_chol = torch.linalg.cholesky(K)
        A = torch.cholesky_inverse(L_chol)
        dual_alpha = A @ Yc
        denom = (torch.diagonal(A) - 1.0 / (g * float(n))).clamp_min(1e-9).unsqueeze(1)
        e_loo = dual_alpha / denom
        W = Zt.t() @ dual_alpha
        return e_loo, z_mean, z_scale, W

    eye_L = torch.eye(L, dtype=torch.float64, device=Z64.device)
    M = Zt.t() @ Zt + g * eye_L
    L_M = torch.linalg.cholesky(M)
    W = torch.cholesky_solve(Zt.t() @ Yc, L_M)
    R = Yc - Zt @ W
    U = torch.linalg.solve_triangular(L_M, Zt.t(), upper=False)
    h = (1.0 / float(n)) + (U * U).sum(dim=0)
    denom = (1.0 - h).clamp_min(1e-9).unsqueeze(1)
    e_loo = R / denom
    return e_loo, z_mean, z_scale, W


@torch.no_grad()
def best_loo_log_gamma_primal_dual(
    Z: torch.Tensor, Y: torch.Tensor, lg_grid: np.ndarray | list[float] | tuple[float, ...]
) -> _LooGammaChoice:
    """Single-eigh O(min(n, L)^3) vectorized exact-LOO log_gamma grid search."""
    Z64 = Z.double()
    Y64 = Y.double()
    if Y64.ndim == 1:
        Y64 = Y64.unsqueeze(1)
    n, L = Z64.shape
    Zc = Z64 - Z64.mean(dim=0, keepdim=True)
    z_scale = torch.sqrt((Zc * Zc).sum(dim=1).mean() + 1e-12)
    Zt = Zc / z_scale
    Yc = Y64 - Y64.mean(dim=0, keepdim=True)

    best_loss, best_lg = float("inf"), float(lg_grid[0])
    if n <= L:
        G = Zt @ Zt.t()
        evals, V = torch.linalg.eigh(G)
        evals = evals.clamp_min(0.0)
        VtY = V.t() @ Yc
        V2 = V * V
        for lg in lg_grid:
            g = max(1e-7, min(1e3, math.exp(float(lg))))
            inv_d = 1.0 / (evals + g)
            dual_alpha = V @ (inv_d.unsqueeze(1) * VtY)
            diag_A = V2 @ inv_d
            denom = (diag_A - 1.0 / (g * float(n))).clamp_min(1e-9).unsqueeze(1)
            e_loo = dual_alpha / denom
            l0 = float((e_loo * e_loo).mean().item())
            if l0 < best_loss:
                best_loss, best_lg = l0, float(lg)
        return _LooGammaChoice(loss=best_loss, log_gamma=best_lg)

    M0 = Zt.t() @ Zt
    evals, U = torch.linalg.eigh(M0)
    evals = evals.clamp_min(0.0)
    ZU = Zt @ U
    ZUtY = ZU.t() @ Yc
    ZU2 = ZU * ZU
    for lg in lg_grid:
        g = max(1e-7, min(1e3, math.exp(float(lg))))
        inv_d = 1.0 / (evals + g)
        R = Yc - ZU @ (inv_d.unsqueeze(1) * ZUtY)
        h = (1.0 / float(n)) + (ZU2 @ inv_d)
        denom = (1.0 - h).clamp_min(1e-9).unsqueeze(1)
        e_loo = R / denom
        l0 = float((e_loo * e_loo).mean().item())
        if l0 < best_loss:
            best_loss, best_lg = l0, float(lg)
    return _LooGammaChoice(loss=best_loss, log_gamma=best_lg)


VALID_ABLATION_MODES = ("dct_5p", "dct_pre4p", "dct_post4p", "gl_4p", "gl_5p")


class DCTRieszPhys5P(nn.Module):
    """5-parameter zero-phase DCT-II Riesz bi-stage shrinkage operator.

    Parameters ``(wc, ws_pre, alpha, v, ws_post)`` where:
      - ``wc in [0, 1]``: pre-derivative row-centering strength;
      - ``ws_pre in [0, 1]``: pre-derivative multiplicative shrinkage;
      - ``alpha in [0, max_order]``: fractional derivative order;
      - ``v = sigma^2 in [0, max_v]``: Gaussian smoothing variance (non-zero grad at v=0);
      - ``ws_post in [0, 1]``: post-derivative multiplicative shrinkage.
    """

    def __init__(
        self,
        length: int,
        wc: float = 0.5,
        ws_pre: float = 0.5,
        alpha: float = 0.5,
        v: float = 0.0,
        ws_post: float = 0.0,
        ablation_mode: str = "dct_5p",
        max_order: float = 2.5,
        max_v: float = 9.0,
        max_taps: int = 17,
        smooth_half: int = 5,
    ):
        super().__init__()
        if ablation_mode not in VALID_ABLATION_MODES:
            raise ValueError(f"ablation_mode must be one of {VALID_ABLATION_MODES}, got {ablation_mode!r}")
        self.length = int(length)
        self.ablation_mode = ablation_mode
        self.max_order = float(max_order)
        self.max_v = float(max_v)
        self.max_taps = int(max_taps)
        self.smooth_half = int(smooth_half)

        self.l_wc = nn.Parameter(torch.tensor(_inv_stretched_sigmoid(wc), dtype=torch.float64))
        self.l_ws_pre = nn.Parameter(torch.tensor(_inv_stretched_sigmoid(ws_pre), dtype=torch.float64))
        self.l_alpha = nn.Parameter(
            torch.tensor(_inv_stretched_sigmoid(alpha / max(self.max_order, 1e-6)), dtype=torch.float64)
        )
        self.l_v = nn.Parameter(
            torch.tensor(_inv_stretched_sigmoid(v / max(self.max_v, 1e-6)), dtype=torch.float64)
        )
        self.l_ws_post = nn.Parameter(torch.tensor(_inv_stretched_sigmoid(ws_post), dtype=torch.float64))

        freqs = torch.arange(self.length, dtype=torch.float64) * (math.pi / max(self.length, 1))
        self.register_buffer("freqs", freqs)
        self.register_buffer("log_freqs", torch.log(freqs.clamp_min(1e-12)))
        self.register_buffer("freqs2", freqs * freqs)
        self.register_buffer("offsets", torch.arange(-self.smooth_half, self.smooth_half + 1, dtype=torch.float64))
        self.register_buffer("s_bar1", torch.tensor(1.0, dtype=torch.float64))
        self.register_buffer("s_bar2", torch.tensor(1.0, dtype=torch.float64))
        self.freeze_sbar2 = False

    def params_phys(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        wc = stretched_sigmoid(self.l_wc)
        ws_pre = (
            wc.new_zeros(())
            if self.ablation_mode == "dct_post4p"
            else stretched_sigmoid(self.l_ws_pre)
        )
        alpha = self.max_order * stretched_sigmoid(self.l_alpha)
        v = self.max_v * stretched_sigmoid(self.l_v)
        ws_post = (
            wc.new_zeros(())
            if self.ablation_mode in ("dct_pre4p", "gl_4p")
            else stretched_sigmoid(self.l_ws_post)
        )
        return wc, ws_pre, alpha, v, ws_post

    def _deriv(self, x1: torch.Tensor, alpha: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if self.ablation_mode in ("dct_5p", "dct_pre4p", "dct_post4p"):
            H_pos = torch.exp(alpha * self.log_freqs[1:] - 0.5 * v * self.freqs2[1:])
            H0 = torch.exp(-20.0 * alpha)
            H = torch.cat([H0.unsqueeze(0), H_pos], dim=0)
            return torch_idct2_ortho(torch_dct2_ortho(x1) * H.unsqueeze(0))

        # Causal 17-tap GL + spatial Gaussian (gl_4p / gl_5p ablation baselines)
        x3 = x1.unsqueeze(1)
        g = torch.exp(-0.5 * (self.offsets ** 2) / (v + 1e-4))
        g = (g / g.sum().clamp_min(1e-12)).view(1, 1, -1)
        xs = F.conv1d(F.pad(x3, (self.smooth_half, self.smooth_half), mode="replicate"), g)
        c = alpha.new_ones(())
        coeffs = [c]
        for m in range(1, self.max_taps):
            c = c * ((float(m - 1) - alpha) / float(m))
            coeffs.append(c)
        kern = torch.flip(torch.stack(coeffs), dims=[0]).view(1, 1, self.max_taps)
        return F.conv1d(F.pad(xs, (self.max_taps - 1, 0), mode="replicate"), kern).squeeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wc, ws_pre, alpha, v, ws_post = self.params_phys()
        mu1 = x.mean(-1, keepdim=True)
        sd1 = x.std(-1, keepdim=True).clamp_min(1e-4)
        x1 = (x - wc * mu1) / ((1.0 - ws_pre) * self.s_bar1 + ws_pre * sd1).clamp_min(1e-4)
        u = self._deriv(x1, alpha, v)
        if self.ablation_mode in ("dct_pre4p", "gl_4p"):
            return u
        sd2 = torch.sqrt((u * u).mean(-1, keepdim=True) + 1e-12).clamp_min(1e-6)
        s_ref2 = self.s_bar2 if self.freeze_sbar2 else sd2.mean().detach()
        return u / ((1.0 - ws_post) * s_ref2 + ws_post * sd2).clamp_min(1e-6)


def _fit_ridge_anchor(
    Z_tr: np.ndarray, Y_tr: np.ndarray, lg_grid: np.ndarray
):
    x = torch.as_tensor(np.asarray(Z_tr, dtype=np.float64))
    y = torch.as_tensor(np.asarray(Y_tr, dtype=np.float64))
    if y.ndim == 1:
        y = y[:, None]
    mu, sd = y.mean(0), y.std(0).clamp_min(1e-9)
    yn = (y - mu) / sd
    ch = best_loo_log_gamma_primal_dual(x, yn, lg_grid)
    gamma = x.new_tensor(math.exp(ch.log_gamma))
    res, center, scale, W = exact_loo_ridge_primal_dual(x, yn, gamma)

    def predict(samples: np.ndarray) -> np.ndarray:
        s = torch.as_tensor(np.asarray(samples, dtype=np.float64))
        return ((((s - center) / scale) @ W) * sd + mu).numpy()

    return predict, res.square().mean(1).numpy(), float(ch.log_gamma)


def fit_phys5p_ridge(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    *,
    mode: str = "dct_5p",
    lg_grid: np.ndarray | None = None,
    steps: int = 55,
    lr: float = 0.14,
    t_gate: float = 1.5,
    max_order: float = 2.5,
    max_v: float = 9.0,
    seed: int = 0,
):
    """Fit 5P continuous physical preprocessing + 6 explicit discrete anchors with paired LOO t-gate.

    Uses the 1.5-paired-SE gate (``t_gate=1.5`` by default) and explicit parametric complexity
    preference (0 continuous parameters for discrete anchors vs 4/5 for the continuous branch).
    Both branches share the exact same Frobenius feature scaling and discrete ``lg_grid``.
    """
    if mode not in VALID_ABLATION_MODES:
        raise ValueError(f"mode must be one of {VALID_ABLATION_MODES}, got {mode!r}")
    torch.manual_seed(int(seed))
    grid = DEFAULT_LG_GRID if lg_grid is None else np.asarray(lg_grid, dtype=np.float64)
    lg_lo, lg_hi = float(grid[0]), float(grid[-1])

    X_np = np.asarray(X_tr, dtype=np.float64)
    Y_np = np.asarray(Y_tr, dtype=np.float64)
    if Y_np.ndim == 1:
        Y_np = Y_np[:, None]
    X_t = torch.from_numpy(X_np)
    Y_t = torch.from_numpy(Y_np)
    n, L = X_t.shape
    ymu, ysd = Y_t.mean(0, keepdim=True), Y_t.std(0, keepdim=True).clamp_min(1e-9)
    Yn = (Y_t - ymu) / ysd
    s_bar1 = float(X_t.std(-1).clamp_min(1e-4).mean().item())

    # 6 explicit zero-parameter textbook discrete anchors
    anchors = {
        "raw": (PREPS["raw"], (0.0, 0.0, 0.0, 0.0, 0.0)),
        "snv": (PREPS["snv"], (1.0, 1.0, 0.0, 0.0, 0.0)),
        "sg1": (PREPS["sg1"], (0.0, 0.0, 1.0, 1.0, 0.0)),
        "sg2": (PREPS["sg2"], (0.0, 0.0, 2.0, 1.0, 0.0)),
        "snv+sg1": (lambda A: PREPS["sg1"](PREPS["snv"](A)), (1.0, 1.0, 1.0, 1.0, 0.0)),
        "snv+sg2": (lambda A: PREPS["sg2"](PREPS["snv"](A)), (1.0, 1.0, 2.0, 1.0, 0.0)),
    }
    best_c = None
    for cname, (fn, phys_c) in anchors.items():
        p_c, sq_c, lg_c = _fit_ridge_anchor(fn(X_np), Y_np, grid)
        m_c = float(sq_c.mean())
        if best_c is None or m_c < best_c[0]:
            best_c = (m_c, cname, (lambda A, f=fn, p=p_c: p(f(A))), sq_c, phys_c, lg_c)

    if mode in ("dct_pre4p", "gl_4p"):
        inits = [
            (0.0, 0.0, 0.0, 0.0, 0.0),
            (1.0, 1.0, 0.7, 0.0, 0.0),
            (1.0, 0.0, 1.0, 0.5, 0.0),
            (1.0, 1.0, 1.2, 0.8, 0.0),
            (1.0, 0.95, 1.8, 1.5, 0.0),
        ]
    elif mode == "dct_post4p":
        inits = [
            (0.0, 0.0, 0.0, 0.0, 0.0),
            (1.0, 0.0, 0.7, 0.0, 0.0),
            (1.0, 0.0, 1.0, 0.5, 0.0),
            (1.0, 0.0, 1.2, 0.8, 0.9),
            (1.0, 0.0, 1.8, 1.5, 0.9),
        ]
    else:
        inits = [
            (0.0, 0.0, 0.0, 0.0, 0.0),
            (1.0, 1.0, 0.7, 0.0, 0.0),
            (1.0, 0.0, 1.0, 0.5, 0.0),
            (1.0, 1.0, 1.2, 0.8, 0.0),
            (1.0, 0.2, 1.8, 1.5, 0.9),
        ]

    best_cont = None
    for wc0, ws1_0, a0, v0, ws2_0 in inits:
        prep = DCTRieszPhys5P(
            L, wc=wc0, ws_pre=ws1_0, alpha=a0, v=v0, ws_post=ws2_0,
            ablation_mode=mode, max_order=max_order, max_v=max_v,
        )
        prep.s_bar1.fill_(s_bar1)
        with torch.no_grad():
            Z0 = prep(X_t)
            ch0 = best_loo_log_gamma_primal_dual(Z0, Yn, grid)
        log_g = nn.Parameter(torch.tensor(float(ch0.log_gamma), dtype=torch.float64))
        opt = torch.optim.Adam(list(prep.parameters()) + [log_g], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.05)
        loc_best = (float("inf"), None)
        for _ in range(steps):
            opt.zero_grad()
            Z = prep(X_t)
            g_cur = torch.exp(log_g).clamp(math.exp(lg_lo), math.exp(lg_hi))
            e_loo, _, _, _ = exact_loo_ridge_primal_dual(Z, Yn, g_cur)
            loss = (e_loo ** 2).mean()
            lv = float(loss.detach().item())
            if math.isfinite(lv) and lv < loc_best[0]:
                loc_best = (lv, {k: v.detach().clone() for k, v in prep.state_dict().items()})
            if not torch.isfinite(loss):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(prep.parameters()) + [log_g], 2.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                log_g.clamp_(lg_lo, lg_hi)

        # Evaluate final post-step state as well
        with torch.no_grad():
            Z_end = prep(X_t)
            g_end = torch.exp(log_g).clamp(math.exp(lg_lo), math.exp(lg_hi))
            e_end, _, _, _ = exact_loo_ridge_primal_dual(Z_end, Yn, g_end)
            lv_end = float((e_end ** 2).mean().item())
            if math.isfinite(lv_end) and lv_end < loc_best[0]:
                loc_best = (lv_end, {k: v.detach().clone() for k, v in prep.state_dict().items()})

        if loc_best[1] is not None:
            prep.load_state_dict(loc_best[1])

        with torch.no_grad():
            wc, ws_pre, alpha, v, _ = prep.params_phys()
            x1 = (X_t - wc * X_t.mean(-1, keepdim=True)) / (
                (1.0 - ws_pre) * prep.s_bar1 + ws_pre * X_t.std(-1, keepdim=True).clamp_min(1e-4)
            ).clamp_min(1e-4)
            u = prep._deriv(x1, alpha, v)
            sd2_mean = torch.sqrt((u * u).mean(-1, keepdim=True) + 1e-12).clamp_min(1e-6).mean()
            prep.s_bar2.copy_(sd2_mean)
            prep.freeze_sbar2 = True

            Z = prep(X_t)
            chf = best_loo_log_gamma_primal_dual(Z, Yn, grid)
            e_loo, zm, zs, W = exact_loo_ridge_primal_dual(
                Z, Yn, torch.tensor(math.exp(chf.log_gamma), dtype=torch.float64)
            )
            sq = (e_loo ** 2).mean(dim=1).numpy()
            m_val = float(sq.mean())
            if best_cont is None or m_val < best_cont[0]:
                phys = [float(val.item()) for val in prep.params_phys()]
                best_cont = (m_val, prep, zm, zs, W, sq, tuple(phys), float(chf.log_gamma))

    diff = best_c[3] - best_cont[5]
    se_pair = float(diff.std(ddof=1) / math.sqrt(max(len(diff), 1)))
    t_pair = float(diff.mean() / max(se_pair, 1e-12))

    _, prep, zm, zs, W, _, phys_cont, lg_cont = best_cont
    cont_dict = {
        "wc": phys_cont[0],
        "ws_pre": phys_cont[1],
        "alpha": phys_cont[2],
        "v": phys_cont[3],
        "sigma": math.sqrt(max(phys_cont[3], 0.0)),
        "ws_post": phys_cont[4],
        "log_gamma": lg_cont,
    }

    if t_pair > float(t_gate):
        def pred_cont(X_te: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                Xt = torch.as_tensor(np.asarray(X_te, dtype=np.float64))
                if Xt.ndim != 2 or Xt.shape[1] != L:
                    raise ValueError("Prediction matrix must have calibration wavelength count")
                Zt = (prep(Xt) - zm) / zs
                return ((Zt @ W) * ysd + ymu).numpy()

        return pred_cont, {
            "chosen": mode,
            "mode": mode,
            "t_pair": t_pair,
            "best_anchor": best_c[1],
            "anchor_loo_rmse": math.sqrt(best_c[0]),
            "cont_loo_rmse": math.sqrt(best_cont[0]),
            **cont_dict,
            "cont_params": cont_dict,
        }

    phys_a = best_c[4]
    return best_c[2], {
        "chosen": best_c[1],
        "mode": mode,
        "t_pair": t_pair,
        "best_anchor": best_c[1],
        "anchor_loo_rmse": math.sqrt(best_c[0]),
        "cont_loo_rmse": math.sqrt(best_cont[0]),
        "wc": phys_a[0],
        "ws_pre": phys_a[1],
        "alpha": phys_a[2],
        "v": phys_a[3],
        "sigma": math.sqrt(max(phys_a[3], 0.0)),
        "ws_post": phys_a[4],
        "log_gamma": best_c[5],
        "cont_params": cont_dict,
    }


def exact_vopt_target_risk_primal_dual(
    Z_cal: torch.Tensor,
    Y_cal: torch.Tensor,
    Z_tgt: torch.Tensor,
    gamma: torch.Tensor | float,
    sig2_override: torch.Tensor | float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact O(min(n, L)^3) Primal-Dual parameter-free transductive V-opt target risk.

    Minimizes ``mse_loo + sig2 * relu(var_tgt - var_cal)`` using ONLY unlabeled target
    spectra ``Z_tgt`` (zero target labels), where ``var_tgt`` is the exact Ridge
    prediction-variance factor ``1/n + E_tgt[||A (A^T A + gamma I)^{-1} x_t||_2^2]``.

    Returns ``(risk, mse_loo, var_tgt, var_cal, z_mean, z_scale, W)``.
    """
    Zc = Z_cal.double()
    Zt = Z_tgt.double()
    Yc = Y_cal.double()
    if Yc.ndim == 1:
        Yc = Yc.unsqueeze(1)
    n, L = Zc.shape
    z_mean = Zc.mean(dim=0, keepdim=True)
    Zcc = Zc - z_mean
    z_scale = torch.sqrt((Zcc * Zcc).sum(dim=1).mean() + 1e-12)
    Ac = Zcc / z_scale
    At = (Zt - z_mean) / z_scale
    Yc_c = Yc - Yc.mean(dim=0, keepdim=True)

    g = torch.as_tensor(gamma, dtype=torch.float64, device=Zc.device).clamp(1e-7, 1e3)
    if n <= L:
        eye_n = torch.eye(n, dtype=torch.float64, device=Zc.device)
        K = Ac @ Ac.t() + g * eye_n
        Lc = torch.linalg.cholesky(K)
        Ainv = torch.cholesky_inverse(Lc)
        da = Ainv @ Yc_c
        denom = (torch.diagonal(Ainv) - 1.0 / (g * float(n))).clamp_min(1e-9).unsqueeze(1)
        e_loo = da / denom
        mse_loo = (e_loo * e_loo).mean()
        K_tc = At @ Ac.t()
        S_tc = torch.cholesky_solve(K_tc.t(), Lc)
        var_tgt = (1.0 / float(n)) + (S_tc * S_tc).sum(dim=0).mean()
        H_c = eye_n - g * Ainv
        var_cal = (1.0 / float(n)) + (H_c * H_c).sum(dim=0).mean()
        W = Ac.t() @ da
    else:
        eye_L = torch.eye(L, dtype=torch.float64, device=Zc.device)
        M = Ac.t() @ Ac + g * eye_L
        Lm = torch.linalg.cholesky(M)
        W = torch.cholesky_solve(Ac.t() @ Yc_c, Lm)
        R = Yc_c - Ac @ W
        Uc = torch.linalg.solve_triangular(Lm, Ac.t(), upper=False)
        hc = (1.0 / float(n)) + (Uc * Uc).sum(dim=0)
        e_loo = R / (1.0 - hc).clamp_min(1e-9).unsqueeze(1)
        mse_loo = (e_loo * e_loo).mean()
        Ut = torch.linalg.solve_triangular(Lm, At.t(), upper=False)
        Mt_inv = torch.cholesky_solve(At.t(), Lm)
        var_tgt = (1.0 / float(n)) + ((Ut * Ut).sum(dim=0) - g * (Mt_inv * Mt_inv).sum(dim=0)).clamp_min(0.0).mean()
        Mc_inv = torch.cholesky_solve(Ac.t(), Lm)
        var_cal = (1.0 / float(n)) + ((Uc * Uc).sum(dim=0) - g * (Mc_inv * Mc_inv).sum(dim=0)).clamp_min(0.0).mean()

    if sig2_override is None:
        sig2 = (mse_loo / (1.0 + var_cal)).detach()
    else:
        sig2 = torch.as_tensor(sig2_override, dtype=torch.float64, device=Zc.device)
    risk = mse_loo + sig2 * torch.relu(var_tgt - var_cal)
    return risk, mse_loo, var_tgt, var_cal, z_mean, z_scale, W


def _gl_fod_np(x: np.ndarray, alpha: float, common_scale: float) -> np.ndarray:
    """Unsmoothed causal GL fractional derivative with calibration-frozen scale (ws=1)."""
    centered = x - x.mean(axis=1, keepdims=True)
    scale = np.maximum(x.std(axis=1, keepdims=True, ddof=1), 1e-4)
    z = centered / scale
    if alpha == 0.0:
        return z
    taps = 17
    padded = np.pad(z, ((0, 0), (taps - 1, 0)), mode="edge")
    out = z.copy()
    coef = 1.0
    for lag in range(1, taps):
        coef *= (lag - 1 - alpha) / lag
        start = taps - 1 - lag
        out += coef * padded[:, start : start + z.shape[1]]
    return out


def _grid8_and_fod_views(X_tr: np.ndarray) -> tuple[list[str], list]:
    """Return canonical zero-parameter anchor names and single-sample inductive transforms."""
    cs = float(np.maximum(X_tr.std(axis=1, ddof=1), 1e-4).mean())
    specs = [
        ("raw", PREPS["raw"]),
        ("snv", PREPS["snv"]),
        ("sg1", PREPS["sg1"]),
        ("sg2", PREPS["sg2"]),
        ("snv+sg1", lambda A: PREPS["sg1"](PREPS["snv"](A))),
        ("snv+sg2", lambda A: PREPS["sg2"](PREPS["snv"](A))),
        ("sg1+snv", lambda A: PREPS["snv"](PREPS["sg1"](A))),
        ("sg2+snv", lambda A: PREPS["snv"](PREPS["sg2"](A))),
        ("fod0.5_w1", lambda A, c=cs: _gl_fod_np(A, 0.5, c)),
        ("fod1.0_w1", lambda A, c=cs: _gl_fod_np(A, 1.0, c)),
    ]
    return [s[0] for s in specs], [s[1] for s in specs]


def fit_mk_phys5p_ridge(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    *,
    lg_grid: np.ndarray | None = None,
    steps: int = 55,
    mk_steps: int = 50,
    lr: float = 0.14,
    t_gate: float = 1.5,
    max_order: float = 2.5,
    max_v: float = 9.0,
    seed: int = 0,
):
    """Strictly inductive Multi-View Convex Kernel Fusion (MK-5P-DCT).

    Combines the continuous ``5P-DCT-Riesz`` view with 10 zero-parameter canonical views
    (``Grid8`` + unsmoothed ``FOD(0.5, 1.0)``) via exact Allen-PRESS convex simplex
    weights and hierarchical 1.5-paired-SE gating. Strictly single-sample inductive at
    test time with zero target spectra used during training.

    The returned `training_mode` records whether multi-kernel optimization ran
    or the large-sample branch selected a single view by primal-dual exact LOO.
    """
    grid = DEFAULT_LG_GRID if lg_grid is None else np.asarray(lg_grid, dtype=np.float64)
    X_np = np.asarray(X_tr, dtype=np.float64)
    Y_np = np.asarray(Y_tr, dtype=np.float64)
    if Y_np.ndim == 1:
        Y_np = Y_np[:, None]
    n, L = X_np.shape

    pred_5p, inf_5p = fit_phys5p_ridge(
        X_np, Y_np, mode="dct_5p", lg_grid=grid, steps=steps, lr=lr,
        t_gate=t_gate, max_order=max_order, max_v=max_v, seed=seed,
    )

    # Build continuous 5P view using frozen calibration buffers
    cp = inf_5p["cont_params"]
    prep_c = DCTRieszPhys5P(
        L, wc=cp["wc"], ws_pre=cp["ws_pre"], alpha=cp["alpha"], v=cp["v"],
        ws_post=cp["ws_post"], ablation_mode="dct_5p", max_order=max_order, max_v=max_v,
    )
    Xt_tr = torch.from_numpy(X_np)
    prep_c.s_bar1.fill_(float(Xt_tr.std(-1).clamp_min(1e-4).mean().item()))
    with torch.no_grad():
        wc, ws1, a, v, _ = prep_c.params_phys()
        x1 = (Xt_tr - wc * Xt_tr.mean(-1, keepdim=True)) / (
            (1.0 - ws1) * prep_c.s_bar1 + ws1 * Xt_tr.std(-1, keepdim=True).clamp_min(1e-4)
        ).clamp_min(1e-4)
        u = prep_c._deriv(x1, a, v)
        prep_c.s_bar2.copy_(torch.sqrt((u * u).mean(-1, keepdim=True) + 1e-12).clamp_min(1e-6).mean())
        prep_c.freeze_sbar2 = True
        Z5_tr = prep_c(Xt_tr).numpy()

    def _fn_5p(A: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return prep_c(torch.as_tensor(np.asarray(A, dtype=np.float64))).numpy()

    anc_names, anc_fns = _grid8_and_fod_views(X_np)
    view_names = ["5P_cont"] + anc_names
    view_fns = [_fn_5p] + anc_fns
    Z_views = [Z5_tr] + [fn(X_np) for fn in anc_fns]
    V = len(Z_views)

    Yt = torch.from_numpy(Y_np)
    ymu, ysd = Yt.mean(0, keepdim=True), Yt.std(0, keepdim=True).clamp_min(1e-9)
    Yn = (Yt - ymu) / ysd
    Yc = Yn - Yn.mean(0, keepdim=True)

    # Large-n guard (n > 800): exact Primal-Dual best single view without O(n^2) Gram
    if n > 800:
        best_v_idx = 0
        best_loss = float("inf")
        best_choice = None
        for idx_v, Zv in enumerate(Z_views):
            Zt = torch.as_tensor(Zv, dtype=torch.float64)
            ch = best_loo_log_gamma_primal_dual(Zt, Yn, grid)
            if ch.loss < best_loss:
                best_loss = ch.loss
                best_v_idx = idx_v
                best_choice = ch
        Zt_b = torch.as_tensor(Z_views[best_v_idx], dtype=torch.float64)
        _, zm_b, zs_b, W_b = exact_loo_ridge_primal_dual(Zt_b, Yn, math.exp(best_choice.log_gamma))
        fn_b = view_fns[best_v_idx]

        def pred_big(X_te: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                Zte = torch.as_tensor(fn_b(np.asarray(X_te, dtype=np.float64)), dtype=torch.float64)
                return ((((Zte - zm_b) / zs_b) @ W_b) * ysd + ymu).numpy()

        w_out = [1.0 if i == best_v_idx else 0.0 for i in range(V)]
        return pred_big, {
            "training_mode": "single_view_primal_dual",
            "chosen": "5P" if best_v_idx == 0 else view_names[best_v_idx],
            "best_anchor": view_names[best_v_idx],
            "t_mk_vs_anc": 0.0,
            "t_5p_vs_anc": float(inf_5p["t_pair"]),
            "t_mk_vs_5p": 0.0,
            "view_names": view_names,
            "view_weights": w_out,
            "cont_params": cp,
        }

    zms, zss, Zts, Gs, single_losses = [], [], [], [], []
    for Zv in Z_views:
        Zt = torch.as_tensor(Zv, dtype=torch.float64)
        zm = Zt.mean(dim=0, keepdim=True)
        Zc = Zt - zm
        zs = torch.sqrt((Zc * Zc).sum(dim=1).mean() + 1e-12)
        A = Zc / zs
        zms.append(zm)
        zss.append(zs)
        Zts.append(A)
        Gs.append(A @ A.t())
        ch = best_loo_log_gamma_primal_dual(Zt, Yn, grid)
        single_losses.append((ch.loss, ch.log_gamma))

    G_stack = torch.stack(Gs, dim=0)
    eye_n = torch.eye(n, dtype=torch.float64)
    best_anc = 1 + int(np.argmin([x[0] for x in single_losses[1:]]))
    best_any = int(np.argmin([x[0] for x in single_losses]))

    def _eval_sq(G_mat: torch.Tensor, lg_val: float):
        g = math.exp(lg_val)
        A_inv = torch.cholesky_inverse(torch.linalg.cholesky(G_mat + g * eye_n))
        da = A_inv @ Yc
        den = (torch.diagonal(A_inv) - 1.0 / (g * float(n))).clamp_min(1e-9).unsqueeze(1)
        sq = ((da / den) ** 2).mean(dim=1).numpy()
        return sq, da

    with torch.no_grad():
        sq_anc, da_anc = _eval_sq(G_stack[best_anc], single_losses[best_anc][1])
        sq_5p, da_5p = _eval_sq(G_stack[0], single_losses[0][1])

    logits = torch.full((V,), -1.8, dtype=torch.float64)
    logits[best_any] = 1.8
    logits_p = nn.Parameter(logits)
    log_g = nn.Parameter(torch.tensor(single_losses[best_any][1], dtype=torch.float64))
    opt = torch.optim.Adam([logits_p, log_g], lr=0.15)
    lg_lo, lg_hi = float(grid[0]), float(grid[-1])
    best_mk = (float("inf"), None)
    for _ in range(mk_steps):
        opt.zero_grad()
        w = torch.softmax(logits_p, dim=0)
        g = torch.exp(log_g).clamp(math.exp(lg_lo), math.exp(lg_hi))
        K = torch.einsum("v,vij->ij", w, G_stack) + g * eye_n
        A_inv = torch.cholesky_inverse(torch.linalg.cholesky(K))
        da = A_inv @ Yc
        e = da / (torch.diagonal(A_inv) - 1.0 / (g * float(n))).clamp_min(1e-9).unsqueeze(1)
        loss = (e * e).mean()
        lv = float(loss.detach().item())
        if math.isfinite(lv) and lv < best_mk[0]:
            best_mk = (lv, w.detach().clone())
        if not torch.isfinite(loss):
            break
        loss.backward()
        opt.step()
        with torch.no_grad():
            log_g.clamp_(lg_lo, lg_hi)

    w_opt = best_mk[1] if best_mk[1] is not None else torch.eye(V, dtype=torch.float64)[best_any]
    with torch.no_grad():
        Gm = torch.einsum("v,vij->ij", w_opt, G_stack)
        evals, Q = torch.linalg.eigh(Gm)
        evals = evals.clamp_min(0.0)
        QtY = Q.t() @ Yc
        Q2 = Q * Q
        bl, blg = float("inf"), single_losses[best_any][1]
        for lg in grid:
            g = math.exp(float(lg))
            inv_d = 1.0 / (evals + g)
            da = Q @ (inv_d.unsqueeze(1) * QtY)
            den = (Q2 @ inv_d - 1.0 / (g * float(n))).clamp_min(1e-9).unsqueeze(1)
            l0 = float(((da / den) ** 2).mean().item())
            if l0 < bl:
                bl, blg = l0, float(lg)
        sq_mk, da_mk = _eval_sq(Gm, blg)

    def _tstat(sq_ref: np.ndarray, sq_cand: np.ndarray) -> float:
        d = sq_ref - sq_cand
        return float(d.mean() / max(d.std(ddof=1) / math.sqrt(max(len(d), 1)), 1e-12))

    t_5p_vs_anc = _tstat(sq_anc, sq_5p)
    t_mk_vs_anc = _tstat(sq_anc, sq_mk)
    t_mk_vs_5p = _tstat(sq_5p, sq_mk)

    if t_mk_vs_anc > t_gate and (t_5p_vs_anc <= t_gate or t_mk_vs_5p > 1.0):
        chosen = "MK"
        w_final, da_final = w_opt, da_mk
    elif t_5p_vs_anc > t_gate:
        chosen = "5P"
        w_final = torch.zeros(V, dtype=torch.float64)
        w_final[0] = 1.0
        da_final = da_5p
    else:
        chosen = view_names[best_anc]
        w_final = torch.zeros(V, dtype=torch.float64)
        w_final[best_anc] = 1.0
        da_final = da_anc

    Ws = [float(w_final[v].item()) * (Zts[v].t() @ da_final) for v in range(V)]

    def predict(X_te: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            Xa = np.asarray(X_te, dtype=np.float64)
            if Xa.ndim != 2 or Xa.shape[1] != L:
                raise ValueError("Prediction matrix must have calibration wavelength count")
            acc = None
            for v, fn in enumerate(view_fns):
                if float(w_final[v].item()) < 1e-12:
                    continue
                Zt = (torch.as_tensor(fn(Xa), dtype=torch.float64) - zms[v]) / zss[v]
                part = Zt @ Ws[v]
                acc = part if acc is None else acc + part
            return (acc * ysd + ymu).numpy()

    return predict, {
        "training_mode": "multi_kernel_optimization",
        "chosen": chosen,
        "best_anchor": view_names[best_anc],
        "t_mk_vs_anc": t_mk_vs_anc,
        "t_5p_vs_anc": t_5p_vs_anc,
        "t_mk_vs_5p": t_mk_vs_5p,
        "view_names": view_names,
        "view_weights": [round(float(x.item()), 4) for x in w_final],
        "cont_params": cp,
    }


def _svd_vopt_grid_score_full(Zc_np: np.ndarray, Yn: torch.Tensor, Zt_np: np.ndarray, grid: np.ndarray):
    """Exact SVD V-opt score over all discrete gammas in grid plus per-sample target leverage."""
    Zc = torch.as_tensor(Zc_np, dtype=torch.float64)
    Zt = torch.as_tensor(Zt_np, dtype=torch.float64)
    n = Zc.shape[0]
    zm = Zc.mean(dim=0, keepdim=True)
    Zcc = Zc - zm
    zs = torch.sqrt((Zcc * Zcc).sum(dim=1).mean() + 1e-12)
    Ac = Zcc / zs
    At = (Zt - zm) / zs
    Yc_c = Yn - Yn.mean(dim=0, keepdim=True)

    U, S, Vh = torch.linalg.svd(Ac, full_matrices=False)
    S2 = S * S
    UtY = U.t() @ Yc_c
    U2 = U * U
    AtV2 = (At @ Vh.t()) ** 2

    rows = []
    for lg in grid:
        g = math.exp(float(lg))
        f = S2 / (S2 + g)
        R = Yc_c - U @ (f.unsqueeze(1) * UtY)
        hc = (1.0 / float(n)) + (U2 @ f)
        mse_loo = float(((R / (1.0 - hc).clamp_min(1e-9).unsqueeze(1)) ** 2).mean().item())
        vc = float(((1.0 / float(n)) + (U2 @ (f * f))).mean().item())
        vt = float(((1.0 / float(n)) + (AtV2 @ (S2 / ((S2 + g) ** 2)))).mean().item())
        rows.append((mse_loo, vc, vt, float(lg)))
    bc = min(rows, key=lambda r: r[0])
    sig2 = bc[0] / (1.0 + bc[1])
    bv = min(rows, key=lambda r: r[0] + sig2 * max(0.0, r[2] - r[1]))
    risk = bv[0] + sig2 * max(0.0, bv[2] - bv[1])
    g_opt = math.exp(bv[3])
    W = Vh.t() @ ((S / (S2 + g_opt)).unsqueeze(1) * UtY)
    v_tgt_vec = ((1.0 / float(n)) + (AtV2 @ (S2 / ((S2 + g_opt) ** 2)))).detach().cpu().numpy()
    return risk, bv[0], bv[2], bv[1], bv[3], sig2, zm, zs, W, v_tgt_vec


def _svd_vopt_grid_score(Zc_np: np.ndarray, Yn: torch.Tensor, Zt_np: np.ndarray, grid: np.ndarray):
    """Exact SVD V-opt score over all discrete gammas in grid (zero target labels)."""
    return _svd_vopt_grid_score_full(Zc_np, Yn, Zt_np, grid)[:9]


def fit_vopt_grid8_ridge(
    X_cal: np.ndarray,
    Y_cal: np.ndarray,
    X_tgt_unlab: np.ndarray,
    *,
    lg_grid: np.ndarray | None = None,
    return_artifacts: bool = False,
):
    """Parameter-free transductive V-opt selection over Grid8 (unlabeled X_tgt only)."""
    grid = DEFAULT_LG_GRID if lg_grid is None else np.asarray(lg_grid, dtype=np.float64)
    Xc = np.asarray(X_cal, dtype=np.float64)
    Xt = np.asarray(X_tgt_unlab, dtype=np.float64)
    Yc = torch.as_tensor(np.asarray(Y_cal, dtype=np.float64))
    if Yc.ndim == 1:
        Yc = Yc.unsqueeze(1)
    ymu, ysd = Yc.mean(0, keepdim=True), Yc.std(0, keepdim=True).clamp_min(1e-9)
    Yn = (Yc - ymu) / ysd

    g8_ops = {
        "raw": PREPS["raw"],
        "snv": PREPS["snv"],
        "sg1": PREPS["sg1"],
        "sg2": PREPS["sg2"],
        "snv+sg1": lambda A: PREPS["sg1"](PREPS["snv"](A)),
        "snv+sg2": lambda A: PREPS["sg2"](PREPS["snv"](A)),
        "sg1+snv": lambda A: PREPS["snv"](PREPS["sg1"](A)),
        "sg2+snv": lambda A: PREPS["snv"](PREPS["sg2"](A)),
    }
    best = None
    for name, fn in g8_ops.items():
        Zc_op = fn(Xc)
        res = _svd_vopt_grid_score_full(Zc_op, Yn, fn(Xt), grid)
        if best is None or res[0] < best[0]:
            best = (res[0], name, fn, Zc_op, res)

    risk, mse_loo, vt, vc, lg_opt, _, zm, zs, W, v_tgt_vec = best[4]
    fn_best = best[2]
    Zc_best = best[3]

    def pred_from_prep(Z_te: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            Zt = (torch.as_tensor(np.asarray(Z_te, dtype=np.float64), dtype=torch.float64) - zm) / zs
            return ((Zt @ W) * ysd + ymu).numpy()

    def predict(X_te: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            Xa = np.asarray(X_te, dtype=np.float64)
            if Xa.ndim != 2 or Xa.shape[1] != Xc.shape[1]:
                raise ValueError("Prediction matrix must have calibration wavelength count")
            return pred_from_prep(fn_best(Xa))

    info = {
        "chosen": best[1],
        "vopt_risk": float(risk),
        "cal_loo_rmse": math.sqrt(mse_loo),
        "var_tgt": float(vt),
        "var_cal": float(vc),
        "log_gamma": float(lg_opt),
    }
    if return_artifacts:
        info["artifacts"] = {
            "transform_fn": lambda A, f=fn_best: np.asarray(f(np.asarray(A, dtype=np.float64)), dtype=np.float64),
            "predict_from_prep": pred_from_prep,
            "v_tgt_per_sample": v_tgt_vec,
            "Z_cal_prep": np.asarray(Zc_best, dtype=np.float64),
            "zm": zm.detach().cpu().numpy(),
            "zs": float(zs.item()),
            "log_gamma": float(lg_opt),
        }
    return predict, info


def fit_vopt_phys5p_ridge(
    X_cal: np.ndarray,
    Y_cal: np.ndarray,
    X_tgt_unlab: np.ndarray,
    *,
    lg_grid: np.ndarray | None = None,
    steps: int = 50,
    lr: float = 0.14,
    max_order: float = 2.5,
    max_v: float = 9.0,
    seed: int = 0,
    return_artifacts: bool = False,
):
    """Parameter-free differentiable V-opt 5P-DCT-Riesz (unlabeled X_tgt only, zero target labels)."""
    torch.manual_seed(int(seed))
    grid = DEFAULT_LG_GRID if lg_grid is None else np.asarray(lg_grid, dtype=np.float64)
    lg_lo, lg_hi = float(grid[0]), float(grid[-1])

    Xc_np = np.asarray(X_cal, dtype=np.float64)
    Xt_np = np.asarray(X_tgt_unlab, dtype=np.float64)
    Yc_np = np.asarray(Y_cal, dtype=np.float64)
    if Yc_np.ndim == 1:
        Yc_np = Yc_np[:, None]
    Xc = torch.from_numpy(Xc_np)
    Xt = torch.from_numpy(Xt_np)
    Yc = torch.from_numpy(Yc_np)
    L = Xc.shape[1]
    ymu, ysd = Yc.mean(0, keepdim=True), Yc.std(0, keepdim=True).clamp_min(1e-9)
    Yn = (Yc - ymu) / ysd
    s_bar1 = float(Xc.std(-1).clamp_min(1e-4).mean().item())

    pred_anc, inf_anc = fit_vopt_grid8_ridge(
        Xc_np, Yc_np, Xt_np, lg_grid=grid, return_artifacts=return_artifacts
    )

    inits = [
        (0.0, 0.0, 0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0, 0.8, 0.0),
        (1.0, 0.2, 1.6, 1.2, 0.9),
    ]
    best_c = None
    for wc0, ws1_0, a0, v0, ws2_0 in inits:
        prep = DCTRieszPhys5P(
            L, wc=wc0, ws_pre=ws1_0, alpha=a0, v=v0, ws_post=ws2_0,
            ablation_mode="dct_5p", max_order=max_order, max_v=max_v,
        )
        prep.s_bar1.fill_(s_bar1)
        log_g = nn.Parameter(torch.tensor(float(inf_anc["log_gamma"]), dtype=torch.float64))
        opt = torch.optim.Adam(list(prep.parameters()) + [log_g], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.05)
        loc_best = (float("inf"), None)
        for _ in range(steps):
            opt.zero_grad()
            with torch.no_grad():
                wc, ws1, a, v, _ = prep.params_phys()
                x1 = (Xc - wc * Xc.mean(-1, keepdim=True)) / (
                    (1.0 - ws1) * prep.s_bar1 + ws1 * Xc.std(-1, keepdim=True).clamp_min(1e-4)
                ).clamp_min(1e-4)
                u = prep._deriv(x1, a, v)
                prep.s_bar2.copy_(torch.sqrt((u * u).mean(-1, keepdim=True) + 1e-12).clamp_min(1e-6).mean())
            prep.freeze_sbar2 = True
            Zc = prep(Xc)
            Zt = prep(Xt)
            g_cur = torch.exp(log_g).clamp(math.exp(lg_lo), math.exp(lg_hi))
            rk, _, _, _, _, _, _ = exact_vopt_target_risk_primal_dual(Zc, Yn, Zt, g_cur)
            rv = float(rk.detach().item())
            if math.isfinite(rv) and rv < loc_best[0]:
                loc_best = (rv, {k: v.detach().clone() for k, v in prep.state_dict().items()})
            if not torch.isfinite(rk):
                break
            rk.backward()
            torch.nn.utils.clip_grad_norm_(list(prep.parameters()) + [log_g], 2.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                log_g.clamp_(lg_lo, lg_hi)

        if loc_best[1] is not None:
            prep.load_state_dict(loc_best[1])
        with torch.no_grad():
            wc, ws1, a, v, _ = prep.params_phys()
            x1 = (Xc - wc * Xc.mean(-1, keepdim=True)) / (
                (1.0 - ws1) * prep.s_bar1 + ws1 * Xc.std(-1, keepdim=True).clamp_min(1e-4)
            ).clamp_min(1e-4)
            u = prep._deriv(x1, a, v)
            prep.s_bar2.copy_(torch.sqrt((u * u).mean(-1, keepdim=True) + 1e-12).clamp_min(1e-6).mean())
            prep.freeze_sbar2 = True
            Zc_np = prep(Xc).numpy()
            Zt_np = prep(Xt).numpy()
            rk, mse_loo, vt, vc, lg_opt, _, zm, zs, W, v_tgt_vec = _svd_vopt_grid_score_full(
                Zc_np, Yn, Zt_np, grid
            )
            if best_c is None or rk < best_c[0]:
                phys = [float(val.item()) for val in prep.params_phys()]
                best_c = (rk, mse_loo, vt, vc, lg_opt, prep, zm, zs, W, phys, Zc_np, v_tgt_vec)

    rk_c, mse_c, vt_c, vc_c, lg_c, prep_c, zm_c, zs_c, W_c, phys_c, Zc_c_np, v_tgt_c = best_c
    cont_dict = {
        "wc": phys_c[0],
        "ws_pre": phys_c[1],
        "alpha": phys_c[2],
        "v": phys_c[3],
        "sigma": math.sqrt(max(phys_c[3], 0.0)),
        "ws_post": phys_c[4],
        "log_gamma": lg_c,
    }
    if rk_c < inf_anc["vopt_risk"] * 0.95:
        def _fn_c(A: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                return prep_c(torch.as_tensor(np.asarray(A, dtype=np.float64), dtype=torch.float64)).numpy()

        def pred_from_prep_c(Z_te: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                Zt = (torch.as_tensor(np.asarray(Z_te, dtype=np.float64), dtype=torch.float64) - zm_c) / zs_c
                return ((Zt @ W_c) * ysd + ymu).numpy()

        def pred_cont(X_te: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                Xa = torch.as_tensor(np.asarray(X_te, dtype=np.float64))
                if Xa.ndim != 2 or Xa.shape[1] != L:
                    raise ValueError("Prediction matrix must have calibration wavelength count")
                Zt = (prep_c(Xa) - zm_c) / zs_c
                return ((Zt @ W_c) * ysd + ymu).numpy()

        info_c = {
            "chosen": "vopt_5p",
            "vopt_risk": float(rk_c),
            "cal_loo_rmse": math.sqrt(mse_c),
            "var_tgt": float(vt_c),
            "var_cal": float(vc_c),
            "anchor_name": inf_anc["chosen"],
            "anchor_risk": inf_anc["vopt_risk"],
            "cont_params": cont_dict,
        }
        if return_artifacts:
            info_c["artifacts"] = {
                "transform_fn": _fn_c,
                "predict_from_prep": pred_from_prep_c,
                "v_tgt_per_sample": v_tgt_c,
                "Z_cal_prep": np.asarray(Zc_c_np, dtype=np.float64),
                "zm": zm_c.detach().cpu().numpy(),
                "zs": float(zs_c.item()),
                "log_gamma": float(lg_c),
            }
        return pred_cont, info_c

    info_fallback = {
        "chosen": inf_anc["chosen"],
        "vopt_risk": inf_anc["vopt_risk"],
        "cal_loo_rmse": inf_anc["cal_loo_rmse"],
        "var_tgt": inf_anc["var_tgt"],
        "var_cal": inf_anc["var_cal"],
        "anchor_name": inf_anc["chosen"],
        "anchor_risk": inf_anc["vopt_risk"],
        "cont_params": cont_dict,
    }
    if return_artifacts:
        info_fallback["artifacts"] = inf_anc["artifacts"]
    return pred_anc, info_fallback
