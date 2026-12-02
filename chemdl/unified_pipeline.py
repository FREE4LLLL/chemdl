"""Unified 3-Stage Physical-Statistical Spectral Modeling & Calibration Transfer Pipeline.

Unifies three deployment regimes under one mathematically consistent framework:
  - Stage 1 (K=0, strictly inductive): MK-5P-DCT (convex multi-view kernel fusion over
    5P-DCT-Riesz + Grid8 + FOD with 1.5-paired-SE gate).
  - Stage 2 (K=0, unlabeled transductive): Parameter-free DI-Vopt-Phys10 (Domain-Invariant
    Tikhonov V-opt risk over Phys10 = Grid8 + Regularized EMSC + RNV, solved exactly via
    low-rank Woodbury identity with zero target labels and zero tuning hyperparameters).
  - Stage 3 (K>=2, few-shot active): Bridges Stage 2's exact per-sample target prediction
    variance v_tgt(x_j) into leverage-diversity active sample selection, followed by an
    exact K-sample LOO AutoGate over Bare Active-EB, Ridge-SBC, Rank-K Woodbury Tikhonov
    model updating, and Subspace-LOT in Stage 2 preprocessed space.

Also provides clean, textbook-faithful implementations of standard literature baselines
(CORAL+Ridge, ASTM E1655 SBC, Calibration Augmentation Ridge) for fair comparison.
"""
from __future__ import annotations

import hashlib
import math
from typing import Callable

import numpy as np

from .diffprep_phys import DEFAULT_LG_GRID, PREPS, fit_mk_phys5p_ridge
from .prep_grid import fit_prep_grid
from .transfer import (
    emsc_reg_apply,
    fit_active_residual_corrector,
    msc_apply,
    rnv_apply,
    subspace_lot_apply,
    subspace_lot_fit,
)


def _ensure_2d_y(Y: np.ndarray) -> tuple[np.ndarray, bool]:
    Ya = np.asarray(Y, dtype=np.float64)
    was_1d = Ya.ndim == 1
    if was_1d:
        Ya = Ya[:, None]
    return Ya, was_1d


def _maf_apply(A: np.ndarray, window: int = 5) -> np.ndarray:
    """Edge-padded moving average filter along wavelength axis (single-sample compatible)."""
    X = np.asarray(A, dtype=np.float64)
    w = max(1, int(window))
    if w <= 1 or X.shape[1] < 2:
        return X.copy()
    pad_l = w // 2
    pad_r = w - 1 - pad_l
    Xp = np.pad(X, ((0, 0), (pad_l, pad_r)), mode="edge")
    cs = np.cumsum(np.pad(Xp, ((0, 0), (1, 0)), mode="constant"), axis=1)
    return (cs[:, w:] - cs[:, :-w]) / float(w)


def _build_phys10_ops(X_cal: np.ndarray) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Build 10 single-sample-compatible physical preprocessing operators.

    Includes Grid8 (Raw, SNV, SG1, SG2, SNV+SG1/2, SG1/2+SNV) plus calibration-referenced
    Regularized EMSC (Afseth & Kohler 2012) and Robust Normal Variate (Guo et al. 1999).
    """
    ref_c = np.asarray(X_cal, dtype=np.float64).mean(axis=0)
    return {
        "raw": PREPS["raw"],
        "snv": PREPS["snv"],
        "sg1": PREPS["sg1"],
        "sg2": PREPS["sg2"],
        "snv+sg1": lambda A: PREPS["sg1"](PREPS["snv"](A)),
        "snv+sg2": lambda A: PREPS["sg2"](PREPS["snv"](A)),
        "sg1+snv": lambda A: PREPS["snv"](PREPS["sg1"](A)),
        "sg2+snv": lambda A: PREPS["snv"](PREPS["sg2"](A)),
        "emsc_reg": lambda A, r=ref_c: emsc_reg_apply(A, ref=r),
        "rnv": lambda A: rnv_apply(A),
    }


def _build_phys18_ops(X_cal: np.ndarray) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Build 18 single-sample-compatible physical preprocessing operators (Phys10 + MSC/EMSC combos).

    All reference spectra are computed strictly on X_cal (zero target leakage).
    """
    Xc = np.asarray(X_cal, dtype=np.float64)
    ops = _build_phys10_ops(Xc)
    ref_c = Xc.mean(axis=0)
    ref_sg1 = PREPS["sg1"](Xc).mean(axis=0)
    ref_sg2 = PREPS["sg2"](Xc).mean(axis=0)
    ref_maf_sg1 = PREPS["sg1"](_maf_apply(Xc, 5)).mean(axis=0)
    ops.update({
        "msc": lambda A, r=ref_c: msc_apply(A, ref=r),
        "sg1+msc": lambda A, r=ref_sg1: msc_apply(PREPS["sg1"](A), ref=r),
        "sg2+msc": lambda A, r=ref_sg2: msc_apply(PREPS["sg2"](A), ref=r),
        "sg1+emsc": lambda A, r=ref_sg1: emsc_reg_apply(PREPS["sg1"](A), ref=r),
        "sg2+emsc": lambda A, r=ref_sg2: emsc_reg_apply(PREPS["sg2"](A), ref=r),
        "emsc+sg1": lambda A, r=ref_c: PREPS["sg1"](emsc_reg_apply(A, ref=r)),
        "emsc+sg2": lambda A, r=ref_c: PREPS["sg2"](emsc_reg_apply(A, ref=r)),
        "maf+sg1+emsc": lambda A, r=ref_maf_sg1: emsc_reg_apply(PREPS["sg1"](_maf_apply(A, 5)), ref=r),
    })
    return ops


def _fit_isotropic_calibration(Zc_np: np.ndarray, Yn: np.ndarray) -> dict:
    """Fit the shared source-only calibration coordinates for isotropic ridge."""
    Zc = np.asarray(Zc_np, dtype=np.float64)
    zm = Zc.mean(axis=0, keepdims=True)
    Zcc = Zc - zm
    zs = float(np.sqrt((Zcc * Zcc).sum(axis=1).mean() + 1e-12))
    Ac = Zcc / zs
    Yc = Yn - Yn.mean(axis=0, keepdims=True)
    U, S, Vh = np.linalg.svd(Ac, full_matrices=False)
    return {
        "Zc": Zc, "zm": zm, "zs": zs, "Ac": Ac, "Yc": Yc,
        "U": U, "S": S, "Vh": Vh, "S2": S * S, "UtY": U.T @ Yc, "U2": U * U,
    }


def _isotropic_loo_path(cal: dict, grid: np.ndarray):
    """Yield PRESS, variance and standardized calibration fits at each gamma."""
    U, S2, UtY, U2, Yc = (cal[key] for key in ("U", "S2", "UtY", "U2", "Yc"))
    intercept_var = 1.0 / float(len(Yc))
    for lg in grid:
        lg_f = float(lg)
        f = S2 / (S2 + math.exp(lg_f))
        fitted = U @ (f[:, None] * UtY)
        hc = intercept_var + (U2 @ f)
        mse_loo = float((((Yc - fitted) / np.maximum(1.0 - hc, 1e-9)[:, None]) ** 2).mean())
        vc = float((intercept_var + (U2 @ (f * f))).mean())
        yield mse_loo, vc, lg_f, fitted


def _isotropic_target_variance(projected_squares: np.ndarray, S2: np.ndarray,
                               n_cal: int, lg: float):
    g = math.exp(lg)
    return (1.0 / float(n_cal)) + (projected_squares @ (S2 / ((S2 + g) ** 2)))


def _isotropic_projected_coefficients(S: np.ndarray, coef: np.ndarray, UtY: np.ndarray) -> np.ndarray:
    return (S * coef)[:, None] * UtY


def _response_center_protection(S, Vh, UtY, Yc, k99, cal_rows):
    """Source-only span of two Krylov blocks and the PRESS-optimal ridge."""
    S2 = S * S
    gamma = math.exp(min(cal_rows, key=lambda row: row[0])[2])
    first = S[:, None] * UtY
    second = S2[:, None] * first
    ridge = first / (S2 + gamma)[:, None]
    # Scale columns before the rank test so the high-variance Krylov block
    # cannot mask the weaker response directions.
    weights = (S, S2 * S, S / (S2 + gamma))
    eps = np.finfo(float).eps
    zero_tol = eps * max(Yc.shape[0], Vh.shape[1])
    rank_tol = math.sqrt(eps)
    blocks = []
    response_norms = np.linalg.norm(Yc, axis=0)
    for block, weight in zip((first, second, ridge), weights):
        norms = np.linalg.norm(block, axis=0)
        keep = norms > zero_tol * np.max(weight) * response_norms
        blocks.append(block[:, keep] / norms[keep])
    candidate = np.column_stack(blocks)
    u, s, _ = np.linalg.svd(candidate, full_matrices=False)
    response = u[:, s > rank_tol * s[0]] if s.size else u
    # Leading singular coordinates already form the PCA protection.
    u, s, _ = np.linalg.svd(response[k99:], full_matrices=False)
    supplement = u[:, s > rank_tol]
    return Vh.T @ response, Vh[k99:].T @ supplement


def _validate_target_center_protection(mode):
    if mode not in ("pca", "response"):
        raise ValueError(f"target_center_protection must be 'pca' or 'response', got {mode!r}")


def _score_di_vopt_operator(
    Zc_np: np.ndarray,
    Zt_np: np.ndarray,
    Yn: np.ndarray,
    grid: np.ndarray,
    etas: tuple[float, ...],
    shift_rank: int,
    di_margin: float,
    cal_entry: dict | None = None,
    *,
    allow_target_center: bool = False,
    target_center_protection: str = "pca",
    sig2_mode: str = "loo_norm",
) -> dict:
    """Exact SVD isotropic V-opt + low-rank Woodbury Tikhonov domain-shift V-opt."""
    _validate_target_center_protection(target_center_protection)
    if sig2_mode not in ("loo_norm", "source_mse"):
        raise ValueError(f"sig2_mode must be 'loo_norm' or 'source_mse', got {sig2_mode!r}")
    Zt = np.asarray(Zt_np, dtype=np.float64)
    nt = len(Zt)

    if cal_entry is not None and "U" in cal_entry:
        Zc = cal_entry["Zc"]
        n, L = Zc.shape
        zm, zs = cal_entry["zm"], cal_entry["zs"]
        Ac, U, S, Vh = cal_entry["Ac"], cal_entry["U"], cal_entry["S"], cal_entry["Vh"]
        S2, UtY, U2 = cal_entry["S2"], cal_entry["UtY"], cal_entry["U2"]
        Yc, best_loo0, cal_rows = cal_entry["Yc"], cal_entry["best_loo0"], cal_entry["cal_rows"]
        V_k99, q_cal_rms = cal_entry["V_k99"], cal_entry["q_cal_rms"]
    else:
        core = _fit_isotropic_calibration(Zc_np, Yn)
        Zc, zm, zs, Ac = (core[key] for key in ("Zc", "zm", "zs", "Ac"))
        U, S, Vh, S2, UtY, U2, Yc = (core[key] for key in ("U", "S", "Vh", "S2", "UtY", "U2", "Yc"))
        n, L = Zc.shape
        cal_rows = []
        best_loo0 = (float("inf"), 0.0)
        for mse_loo, vc, lg_f, _ in _isotropic_loo_path(core, grid):
            cal_rows.append((mse_loo, vc, lg_f))
            if mse_loo < best_loo0[0]:
                best_loo0 = (mse_loo, vc)
        s2_sum = float(S2.sum())
        if len(S2) > 0 and s2_sum > 1e-12:
            k99 = min(int(np.searchsorted(np.cumsum(S2) / s2_sum, 0.99)) + 1, len(S), max(1, n - 2))
        else:
            k99 = 0
        V_k99 = Vh[:k99].T if k99 > 0 else np.empty((L, 0), dtype=np.float64)
        Ac_res = Ac - (Ac @ V_k99) @ V_k99.T if k99 > 0 else Ac
        q_cal_rms = float(np.sqrt(np.mean(np.sum(Ac_res * Ac_res, axis=1))))
        if cal_entry is not None:
            cal_entry.update({
                **core, "best_loo0": best_loo0, "cal_rows": cal_rows,
                "V_k99": V_k99, "q_cal_rms": q_cal_rms,
            })
    sig2 = best_loo0[0] if sig2_mode == "source_mse" else (best_loo0[0] / (1.0 + best_loo0[1]))

    def _eval_target(At_mat: np.ndarray, extra_var: float = 0.0) -> dict:
        AtVh = At_mat @ Vh.T
        AtV2 = AtVh * AtVh
        rows0 = []
        for mse_loo, vc, lg_f in cal_rows:
            vt = float(_isotropic_target_variance(AtV2, S2, n, lg_f).mean()) + extra_var
            rows0.append((mse_loo, vc, vt, lg_f))

        b0 = min(rows0, key=lambda r: r[0] + sig2 * max(0.0, r[2] - r[1]))
        iso_risk = b0[0] + sig2 * max(0.0, b0[2] - b0[1])
        v_tgt_iso = _isotropic_target_variance(AtV2, S2, n, b0[3])

        dm_loc = At_mat.mean(axis=0)
        At_c = At_mat - dm_loc[None, :]
        if nt > 1:
            k_pca = min(32, nt - 1, L)
            if nt <= L:
                ev, evec = np.linalg.eigh((At_c @ At_c.T) / float(nt))
                idx = np.argsort(ev)[::-1][:k_pca]
                basis_mat = np.column_stack([dm_loc, At_c.T @ evec[:, idx]])
            else:
                _, _, Vt_t = np.linalg.svd(At_c, full_matrices=False)
                basis_mat = np.column_stack([dm_loc, Vt_t[:k_pca].T])
        else:
            basis_mat = dm_loc[:, None]
        U_q, s_q, _ = np.linalg.svd(basis_mat, full_matrices=False)
        q_keep = s_q > 1e-12 * max(float(s_q[0]), 1e-12)
        Q_s = U_q[:, q_keep]

        if Q_s.shape[1] > 0:
            AcQ = Ac @ Q_s
            AtQ = At_mat @ Q_s
            Cc_q = (AcQ.T @ AcQ) / float(n)
            Ct_q = (AtQ.T @ AtQ) / float(max(nt, 1))
            dm_q = AtQ.mean(axis=0)
            Ct_cent_q = Ct_q - np.outer(dm_q, dm_q)
            ev_d, U_d = np.linalg.eigh(Ct_cent_q - Cc_q)
            D_q = (U_d * np.maximum(ev_d, 0.0)) @ U_d.T + np.outer(dm_q, dm_q)
            ev_s, U_s = np.linalg.eigh(D_q)
            keep = ev_s > 1e-10 * max(float(ev_s.max()), 1e-12)
            idx_s = np.argsort(ev_s[keep])[::-1][:shift_rank]
            lam_s = float(n) * ev_s[keep][idx_s]
            P_s = Q_s @ U_s[:, keep][:, idx_s]
            r_s = len(lam_s)
        else:
            lam_s = np.empty(0, dtype=np.float64)
            P_s = np.empty((L, 0), dtype=np.float64)
            r_s = 0

        VhP = Vh @ P_s
        AtP = At_mat @ P_s
        best_di = (iso_risk, b0[3], 0.0, b0[0], b0[2], b0[1], v_tgt_iso)
        if r_s > 0:
            lg_cands = sorted(
                set(float(np.clip(b0[3] + d, grid[0], grid[-1])) for d in (-3.0, -1.5, 0.0, 1.5, 3.0))
            )
            for lg in lg_cands:
                g = math.exp(lg)
                coef = 1.0 / (S2 + g)
                f = S2 * coef
                Ac_W0 = U @ (f[:, None] * UtY)
                Pt_W0 = VhP.T @ ((S * coef)[:, None] * UtY)
                hc0 = (1.0 / float(n)) + (U2 @ f)
                d_sub = S2 / (g * (S2 + g))
                Vh_M0iP = coef[:, None] * VhP
                PtM0iP = (1.0 / g) * np.eye(r_s) - (VhP.T * d_sub[None, :]) @ VhP
                Ac_M0iP = U @ ((S * coef)[:, None] * VhP)
                At_M0iP = (1.0 / g) * AtP - (AtVh * d_sub[None, :]) @ VhP
                S_Vh_M0iP = S[:, None] * Vh_M0iP
                A_gram = S_Vh_M0iP.T @ S_Vh_M0iP
                Zc0_dot = U @ (f[:, None] * S_Vh_M0iP)
                Zt0_dot = AtVh @ ((S * coef)[:, None] * S_Vh_M0iP)
                vc0_vec = (1.0 / float(n)) + (U2 @ (f * f))
                vt0_vec = (1.0 / float(n)) + (AtV2 @ (S2 * (coef ** 2)))

                for eta in etas:
                    if eta <= 0.0:
                        continue
                    C = np.diag(1.0 / (float(eta) * lam_s)) + PtM0iP
                    try:
                        Lc = np.linalg.cholesky(C)
                    except np.linalg.LinAlgError:
                        continue

                    def _csolve(B, _Lc=Lc):
                        return np.linalg.solve(_Lc.T, np.linalg.solve(_Lc, B))

                    Ac_W = Ac_W0 - Ac_M0iP @ _csolve(Pt_W0)
                    K_c = _csolve(Ac_M0iP.T).T
                    hc = hc0 - np.sum(K_c * Ac_M0iP, axis=1)
                    if float(np.max(hc)) >= 0.999:
                        continue
                    mse_loo = float((((Yc - Ac_W) / np.maximum(1.0 - hc, 1e-9)[:, None]) ** 2).mean())
                    vc_vec = np.maximum(
                        vc0_vec - 2.0 * np.sum(Zc0_dot * K_c, axis=1) + np.sum((K_c @ A_gram) * K_c, axis=1),
                        0.0,
                    )
                    K_t = _csolve(At_M0iP.T).T
                    vt_vec = np.maximum(
                        vt0_vec - 2.0 * np.sum(Zt0_dot * K_t, axis=1) + np.sum((K_t @ A_gram) * K_t, axis=1),
                        0.0,
                    )
                    vc = float(vc_vec.mean())
                    vt = float(vt_vec.mean()) + extra_var
                    rk = mse_loo + sig2 * max(0.0, vt - vc)
                    if rk < best_di[0] and rk < di_margin * iso_risk:
                        best_di = (rk, lg, float(eta), mse_loo, vt, vc, vt_vec)

        rk_b, lg_b, eta_b, mse_b, vt_b, vc_b, v_tgt_b = best_di
        g_b = math.exp(lg_b)
        coef_b = 1.0 / (S2 + g_b)
        W = Vh.T @ _isotropic_projected_coefficients(S, coef_b, UtY)
        if eta_b > 0.0 and r_s > 0:
            d_sub = S2 / (g_b * (S2 + g_b))
            PtM0iP = (1.0 / g_b) * np.eye(r_s) - (VhP.T * d_sub[None, :]) @ VhP
            C = np.diag(1.0 / (eta_b * lam_s)) + PtM0iP
            Pt_W0 = VhP.T @ ((S * coef_b)[:, None] * UtY)
            alpha_w = np.linalg.solve(C, Pt_W0)
            M0iP_a = (1.0 / g_b) * (P_s @ alpha_w) - Vh.T @ (d_sub[:, None] * (VhP @ alpha_w))
            W = W - M0iP_a

        return {
            "risk": float(rk_b),
            "iso_risk": float(iso_risk),
            "log_gamma": float(lg_b),
            "eta": float(eta_b),
            "mse_loo": float(mse_b),
            "var_tgt": float(vt_b),
            "var_cal": float(vc_b),
            # E3 fix (2026-11-30): the scalar `var_tgt` above is mean(vt_vec)+extra_var,
            # but the per-sample vector was returned WITHOUT extra_var, so var_tgt and
            # mean(v_tgt_per_sample) disagreed by exactly extra_var (1/nt). Downstream
            # weighting v/median(v) then used an inconsistent numerator. Add it here so
            # both contracts agree; ordering by leverage is unchanged either way.
            "v_tgt_per_sample": v_tgt_b + extra_var,
            "W": W,
            "P_s": P_s,
            "lam_s": lam_s,
        }

    At_src = (Zt - zm) / zs
    best = _eval_target(At_src, extra_var=0.0)
    dm = At_src.mean(axis=0)
    dm_norm = float(np.linalg.norm(dm))
    dm_orth = dm - V_k99 @ (V_k99.T @ dm) if V_k99.shape[1] > 0 else dm
    response_veto = False
    protection_info = {}
    if target_center_protection == "response" and allow_target_center:
        V_y, V_extra = _response_center_protection(S, Vh, UtY, Yc, V_k99.shape[1], cal_rows)
        dm_orth = dm_orth - V_extra @ (V_extra.T @ dm_orth)
        cal_proj = Ac @ V_y
        tgt_proj = At_src @ V_y
        response_shift = float(np.linalg.norm(V_y.T @ dm))
        # Full target centering would remove the protected component even if
        # most of the shift is orthogonal. Screen it against centroid sampling noise.
        centroid_se = math.sqrt(
            cal_proj.var(axis=0).sum() / n + tgt_proj.var(axis=0).sum() / nt
        )
        response_veto = response_shift > max(3.0 * centroid_se, 1e-12)
        protection_info = {
            "target_center_protection": target_center_protection,
            "response_rank": int(V_y.shape[1]),
            "protected_rank": int(V_k99.shape[1] + V_extra.shape[1]),
            "response_ratio": response_shift / max(dm_norm, 1e-12),
            "response_centroid_se": centroid_se,
            "response_veto": response_veto,
        }
    dm_orth_norm = float(np.linalg.norm(dm_orth))
    orth_ratio = dm_orth_norm / max(dm_norm, 1e-12)
    zm_tgt = zm
    target_centered = False

    if (allow_target_center and not response_veto and nt >= 10
            and orth_ratio >= 0.45 and dm_orth_norm > max(0.08, 1.5 * q_cal_rms)):
        zt_mean = Zt.mean(axis=0, keepdims=True)
        cand_tc = _eval_target((Zt - zt_mean) / zs, extra_var=1.0 / float(nt))
        if cand_tc["risk"] < 0.95 * best["risk"]:
            best = cand_tc
            zm_tgt = zt_mean
            target_centered = True

    best.update({
        "zm": zm,
        "zm_tgt": zm_tgt,
        "zs": zs,
        "sig2": float(sig2),
        "target_centered": target_centered,
        "orth_ratio": float(orth_ratio),
        "V_r": Vh[: min(8, len(Vh))].T,
        "Z_cal_prep": Zc,
        **protection_info,
    })
    return best


def fit_di_vopt_ridge(
    X_cal: np.ndarray,
    Y_cal: np.ndarray,
    X_tgt_unlab: np.ndarray,
    *,
    lg_grid: np.ndarray | None = None,
    etas: tuple[float, ...] = (0.0, 0.25, 1.0, 4.0, 16.0, 64.0),
    shift_rank: int = 16,
    di_margin: float = 0.98,
    ops_bank: str = "phys10",
    allow_target_center: bool = False,
    target_center_protection: str = "pca",
    sig2_mode: str = "loo_norm",
    include_rnv: bool = True,
    return_artifacts: bool = True,
    _cal_cache: dict | None = None,
):
    """Stage 2 (K=0 unlabeled transductive): DI-Vopt Ridge.

    Minimizes exact Allen-PRESS LOO + sigma^2_cal * [var_tgt - var_cal]_+ over Phys18/Phys10/Grid8
    operators, low-rank positive domain-shift Tikhonov penalty eta * n * Delta_+, and
    orthogonality-gated target-domain mean centering.
    The experimental response gate adds a second-order source-response Krylov space
    and vetoes centering for response shifts above three centroid standard errors.
    Uses zero target labels.
    """
    _validate_target_center_protection(target_center_protection)
    grid = DEFAULT_LG_GRID if lg_grid is None else np.asarray(lg_grid, dtype=np.float64)
    Xc = np.asarray(X_cal, dtype=np.float64)
    Xt = np.asarray(X_tgt_unlab, dtype=np.float64)
    Yc, _ = _ensure_2d_y(Y_cal)
    if Xc.ndim != 2 or len(Xc) < 2 or Xc.shape[1] < 15:
        raise ValueError("X_cal must have at least two rows and 15 wavelengths for SG2")
    if Xt.ndim != 2 or len(Xt) == 0 or Xt.shape[1] != Xc.shape[1]:
        raise ValueError("X_tgt_unlab must contain spectra on the calibration wavelength grid")
    if Yc.ndim != 2 or len(Yc) != len(Xc) or Yc.shape[1] == 0:
        raise ValueError("Y_cal must contain one response row per calibration spectrum")
    if grid.ndim != 1 or grid.size == 0 or not np.isfinite(grid).all():
        raise ValueError("lg_grid must be a nonempty vector of finite log penalties")
    for name, values in (("X_cal", Xc), ("Y_cal", Yc), ("X_tgt_unlab", Xt)):
        if not np.isfinite(values).all():
            raise ValueError(f"{name} must contain only finite values")
    ymu = Yc.mean(axis=0, keepdims=True)
    ysd = np.clip(Yc.std(axis=0, keepdims=True), 1e-9, None)
    Yn = (Yc - ymu) / ysd

    if ops_bank == "phys18":
        ops = _build_phys18_ops(Xc)
    elif ops_bank == "phys10":
        ops = _build_phys10_ops(Xc)
    elif ops_bank == "grid8":
        ops = _build_phys10_ops(Xc)
        ops.pop("emsc_reg", None)
        ops.pop("rnv", None)
    else:
        raise ValueError(f"ops_bank must be 'phys18', 'phys10', or 'grid8', got {ops_bank!r}")
    if not include_rnv:
        ops.pop("rnv", None)

    operator_cache = None
    if _cal_cache is not None:
        # A new target pool can reuse the source SVD and PRESS path. Source
        # spectra, labels and log penalties can all change in place between fits.
        signature = tuple((a.shape, hashlib.sha256(np.ascontiguousarray(a)).digest())
                          for a in (Xc, Yc, grid))
        cached = _cal_cache.get("calibration")
        if cached is None or cached[0] != signature:
            cached = (signature, {})
            _cal_cache["calibration"] = cached
        operator_cache = cached[1]

    best_name, best_fn, best_res = None, None, None
    for name, fn in ops.items():
        cal_entry = operator_cache.setdefault(name, {}) if operator_cache is not None else None
        Zc = cal_entry["Zc"] if (cal_entry is not None and "Zc" in cal_entry) else fn(Xc)
        Zt = fn(Xt)
        res = _score_di_vopt_operator(
            Zc, Zt, Yn, grid, etas, shift_rank, di_margin,
            cal_entry=cal_entry, allow_target_center=allow_target_center, sig2_mode=sig2_mode,
            target_center_protection=target_center_protection,
        )
        if np.isfinite(res["risk"]) and (best_res is None or res["risk"] < best_res["risk"]):
            best_name, best_fn, best_res = name, fn, res

    if best_res is None:
        raise ValueError("No preprocessing candidate produced a finite DI-Vopt risk")
    zm = best_res["zm"]
    zm_tgt = best_res["zm_tgt"]
    zs = best_res["zs"]
    W = best_res["W"]

    def pred_from_prep(Z_te: np.ndarray) -> np.ndarray:
        Za = np.asarray(Z_te, dtype=np.float64)
        return (((Za - zm_tgt) / zs) @ W) * ysd + ymu

    def predict(X_te: np.ndarray) -> np.ndarray:
        Xa = np.asarray(X_te, dtype=np.float64)
        if Xa.ndim != 2 or Xa.shape[1] != Xc.shape[1]:
            raise ValueError("Prediction matrix must have calibration wavelength count")
        return pred_from_prep(best_fn(Xa))

    info = {
        "stage": "transductive",
        "chosen": best_name,
        "ops_bank": ops_bank,
        "target_centered": bool(best_res["target_centered"]),
        "orth_ratio": float(best_res["orth_ratio"]),
        "vopt_risk": best_res["risk"],
        "iso_risk": best_res["iso_risk"],
        "cal_loo_rmse": math.sqrt(best_res["mse_loo"]),
        "var_tgt": best_res["var_tgt"],
        "var_cal": best_res["var_cal"],
        "log_gamma": best_res["log_gamma"],
        "eta": best_res["eta"],
        "sig2": float(best_res["sig2"]),
    }
    if "target_center_protection" in best_res:
        info.update({key: best_res[key] for key in (
            "target_center_protection", "response_rank", "protected_rank",
            "response_ratio", "response_centroid_se", "response_veto",
        )})
    if return_artifacts:
        info["artifacts"] = {
            "transform_fn": lambda A, f=best_fn: np.asarray(f(np.asarray(A, dtype=np.float64)), dtype=np.float64),
            "predict_from_prep": pred_from_prep,
            "v_tgt_per_sample": best_res["v_tgt_per_sample"],
            "Z_cal_prep": best_res["Z_cal_prep"],
            "zm": zm,
            "zm_tgt": zm_tgt,
            "target_centered": bool(best_res["target_centered"]),
            "zs": zs,
            "ymu": ymu,
            "ysd": ysd,
            "log_gamma": best_res["log_gamma"],
            "eta": best_res["eta"],
            "P_s": best_res["P_s"],
            "lam_s": best_res["lam_s"],
            "V_r": best_res["V_r"],
        }
    return predict, info


def select_vopt_active_samples(
    Z_cal_prep: np.ndarray,
    Z_tgt_pool_prep: np.ndarray,
    v_tgt_per_sample: np.ndarray,
    k: int,
    *,
    yhat_pool: np.ndarray | None = None,
    V_r: np.ndarray | None = None,
    mu_c: np.ndarray | None = None,
    rank: int = 8,
    trim_q: float = 85.0,
) -> tuple[np.ndarray, dict]:
    """Select K target pool indices using Stage 2 v_tgt-trimmed response-stratified core medoids.

    Uses ZERO target labels:
      1. Trims extreme extrapolation outliers via Stage 2's exact v_tgt(x) <= q_{trim_q};
      2. When Stage 2 predictions yhat_pool are provided, stratifies inliers into K equal-count
         quantiles along the standardized Stage 2 response axis and picks the lowest-leverage
         central medoid inside each stratum;
      3. Otherwise falls back to median-anchored inlier Kennard-Stone within the v_tgt inlier core.
    """
    Zc = np.asarray(Z_cal_prep, dtype=np.float64)
    Zp = np.asarray(Z_tgt_pool_prep, dtype=np.float64)
    if mu_c is None:
        mu_c = Zc.mean(axis=0, keepdims=True)
    if V_r is None:
        _, S, Vt = np.linalg.svd(Zc - mu_c, full_matrices=False)
        r = min(int(rank), len(S), max(1, Zc.shape[0] - 1))
        V_r = Vt[:r].T

    Zp_sub = (Zp - mu_c) @ V_r
    n = len(Zp_sub)
    if k <= 0:
        return np.empty(0, dtype=int), {"mu_c": mu_c, "V_r": V_r}
    if k >= n:
        return np.arange(n, dtype=int), {"mu_c": mu_c, "V_r": V_r}

    v = np.asarray(v_tgt_per_sample, dtype=np.float64).ravel()
    thr = float(np.percentile(v, trim_q))
    inliers = np.where(v <= thr)[0]
    if len(inliers) < max(k, min(n, 12)):
        inliers = np.argsort(v)[: max(k, min(n, 12))]

    sd_s = np.clip(Zp_sub[inliers].std(axis=0, keepdims=True), 1e-6, None)
    Zw = Zp_sub / sd_s
    proj_state = {"mu_c": mu_c, "V_r": V_r, "sd_s": sd_s}

    if yhat_pool is not None:
        yh = np.asarray(yhat_pool, dtype=np.float64)
        if yh.ndim == 1:
            yh = yh[:, None]
        yh_in = yh[inliers]
        yh_std = (yh_in - yh_in.mean(axis=0, keepdims=True)) / np.clip(
            yh_in.std(axis=0, keepdims=True), 1e-9, None
        )
        if yh_std.shape[1] == 1:
            score = yh_std[:, 0]
        else:
            _, _, Vt_y = np.linalg.svd(yh_std, full_matrices=False)
            score = yh_std @ Vt_y[0]
        strata = np.array_split(inliers[np.argsort(score)], k)
        v_med = float(np.median(v[inliers])) + 1e-12
        sel = []
        for st in strata:
            if len(st) == 1:
                sel.append(int(st[0]))
                continue
            d_med = np.linalg.norm(Zw[st] - np.median(Zw[st], axis=0), axis=1)
            crit = d_med * (1.0 + 0.25 * (v[st] / v_med))
            sel.append(int(st[int(np.argmin(crit))]))
        return np.asarray(sel, dtype=int), proj_state

    # Fallback when yhat_pool is not supplied: median-anchored Kennard-Stone on v_tgt inliers
    Zw_in = Zw[inliers]
    sel_local = [int(np.argmin(np.linalg.norm(Zw_in - np.median(Zw_in, axis=0), axis=1)))]
    min_d = np.linalg.norm(Zw_in - Zw_in[sel_local[0]], axis=1)
    for _ in range(1, k):
        min_d[sel_local] = -1.0
        nxt = int(np.argmax(min_d))
        sel_local.append(nxt)
        min_d = np.minimum(min_d, np.linalg.norm(Zw_in - Zw_in[nxt], axis=1))
    return inliers[np.asarray(sel_local, dtype=int)], proj_state


def _fit_ridge_sbc(yhat_k: np.ndarray, y_k: np.ndarray, alphas=(0.05, 0.25, 1.0, 4.0, 16.0)):
    """Select a fixed SBC candidate using leave-one-out calibration residuals."""
    yh = np.asarray(yhat_k, dtype=np.float64)
    yk = np.asarray(y_k, dtype=np.float64)
    K, m = yk.shape
    models = []
    col_loo = []
    for j in range(m):
        res = yk[:, j] - yh[:, j]
        if K <= 1:
            models.append((0.0, 0.0))
            col_loo.append(float(np.mean(res ** 2)))
            continue
        if K == 2:
            b = float(res.mean())
            e_b = (res - b) * (float(K) / float(K - 1))
            models.append((0.0, b))
            col_loo.append(float(np.mean(e_b ** 2)))
            continue
        x = yh[:, j] - float(yh[:, j].mean())
        x_sd = max(float(np.std(x)), 1e-8)
        xn = x / x_sd
        rmu = float(res.mean())
        rc = res - rmu
        ssx = float(xn @ xn)
        best = (float(np.mean(((res - rmu) * (K / (K - 1.0))) ** 2)), 0.0, rmu)
        for a in alphas:
            h_ii = (1.0 / K) + (xn * xn) / (ssx + float(a))
            if float(np.max(h_ii)) >= 0.92:
                continue
            slope_n = float(xn @ rc) / (ssx + float(a))
            slope = slope_n / x_sd
            if not (-0.8 <= slope <= 2.0):
                continue
            errors = []
            for i in range(K):
                train = np.arange(K) != i
                x_mean = x[train].mean()
                r_mean = res[train].mean()
                x_fold = x[train] - x_mean
                r_fold = res[train] - r_mean
                scale = max(float(x_fold.std()), 1e-8)
                denom = float(x_fold @ x_fold) + a * scale**2
                fold_slope = float(x_fold @ r_fold) / denom
                fold_leverage = 1.0 / (K - 1) + np.max(x_fold**2) / denom
                if K == 3 or fold_leverage >= 0.92 or not (-0.8 <= fold_slope <= 2.0):
                    fold_slope = 0.0
                pred_res = r_mean + fold_slope * (x[i] - x_mean)
                errors.append(res[i] - pred_res)
            mse_loo = float(np.mean(np.square(errors)))
            if mse_loo < best[0]:
                # res = rmu + (slope_n / x_sd) * (yh - yh_mean)
                bias = rmu - slope * float(yh[:, j].mean())
                best = (mse_loo, slope, bias)
        models.append((best[1], best[2]))
        col_loo.append(best[0])

    def predict(yhat_q: np.ndarray) -> np.ndarray:
        ya = np.asarray(yhat_q, dtype=np.float64)
        out = ya.copy()
        for j, (slp, b) in enumerate(models):
            out[:, j] = ya[:, j] + slp * ya[:, j] + b
        return out

    return predict, np.asarray(col_loo, dtype=np.float64)


def _fit_woodbury_tikhonov_update(
    Z_cal_prep: np.ndarray,
    Y_cal: np.ndarray,
    Z_sel_prep: np.ndarray,
    Y_sel: np.ndarray,
    zm: np.ndarray,
    zs: float,
    gamma: float,
    eta: float = 0.0,
    P_s: np.ndarray | None = None,
    lam_s: np.ndarray | None = None,
    omegas: tuple[float, ...] = (0.5, 2.0, 8.0, 32.0, 128.0),
    zm_tgt: np.ndarray | None = None,
):
    """Exact rank-K Woodbury target-weighted calibration update with exact K-sample LOO."""
    zm_eval = zm if zm_tgt is None else zm_tgt
    Ac = (np.asarray(Z_cal_prep, dtype=np.float64) - zm) / zs
    As = (np.asarray(Z_sel_prep, dtype=np.float64) - zm_eval) / zs
    Yc, _ = _ensure_2d_y(Y_cal)
    Ys, _ = _ensure_2d_y(Y_sel)
    ymu = Yc.mean(axis=0, keepdims=True)
    ysd = np.clip(Yc.std(axis=0, keepdims=True), 1e-9, None)
    Ycn = (Yc - ymu) / ysd
    Ysn = (Ys - ymu) / ysd
    y_scale_n = np.clip(Ysn.std(axis=0, keepdims=True), 1e-6, None).ravel()

    n, L = Ac.shape
    K = len(As)
    has_shift = eta > 0.0 and P_s is not None and lam_s is not None and len(lam_s) > 0
    n_basis = n + K + (P_s.shape[1] if has_shift else 0)
    if L > n_basis:
        basis_stack = np.vstack([Ac, As, P_s.T]) if has_shift else np.vstack([Ac, As])
        _, s_b, Vt_b = np.linalg.svd(basis_stack, full_matrices=False)
        keep_b = s_b > 1e-12 * max(float(s_b[0]), 1e-12)
        Q = Vt_b[keep_b].T
        Bc, Bs = Ac @ Q, As @ Q
    else:
        Q = None
        Bc, Bs = Ac, As

    D = Bc.shape[1]
    Bc_a = np.hstack([Bc, np.ones((n, 1), dtype=np.float64)])
    Bs_a = np.hstack([Bs, np.ones((K, 1), dtype=np.float64)])

    pen_diag = np.full(D + 1, float(gamma), dtype=np.float64)
    pen_diag[-1] = 1e-8
    M0 = Bc_a.T @ Bc_a + np.diag(pen_diag)
    if has_shift:
        P_sub = (Q.T @ P_s) if Q is not None else P_s
        M0[:D, :D] += float(eta) * ((P_sub * lam_s[None, :]) @ P_sub.T)
    R0 = Bc_a.T @ Ycn

    best = (float("inf"), None, None)
    BsT_Bs = Bs_a.T @ Bs_a
    BsT_Ys = Bs_a.T @ Ysn
    for w in omegas:
        M = M0 + float(w) * BsT_Bs
        R = R0 + float(w) * BsT_Ys
        try:
            Theta = np.linalg.solve(M, R)
            Minv_BsT = np.linalg.solve(M, Bs_a.T)
        except np.linalg.LinAlgError:
            continue
        h_k = float(w) * np.sum(Bs_a.T * Minv_BsT, axis=0)
        if float(np.max(h_k)) >= 0.96:
            continue
        pred_k = Bs_a @ Theta
        e_loo_orig = ((Ysn - pred_k) / np.maximum(1.0 - h_k, 1e-9)[:, None]) * ysd
        col_loo_orig = np.mean(e_loo_orig ** 2, axis=0)
        col_loo_norm = np.mean(((Ysn - pred_k) / np.maximum(1.0 - h_k, 1e-9)[:, None]) ** 2, axis=0) / (y_scale_n ** 2)
        score = float(np.mean(col_loo_norm))
        if score < best[0]:
            best = (score, Theta, col_loo_orig)

    if best[1] is None:
        return None, np.full(Ys.shape[1], float("inf"))
    Theta_b = best[1]
    W_sub, b_sub = Theta_b[:-1], Theta_b[-1:]
    W_full = (Q @ W_sub) if Q is not None else W_sub

    def predict_from_prep(Z_q: np.ndarray) -> np.ndarray:
        Aq = (np.asarray(Z_q, dtype=np.float64) - zm_eval) / zs
        return ((Aq @ W_full + b_sub) * ysd + ymu)

    return predict_from_prep, best[2]


def _validate_target_indices(indices, pool_size):
    indices = np.asarray(indices)
    if (indices.ndim != 1 or (len(indices) and indices.dtype.kind not in "iu")
            or np.any(indices < 0) or np.any(indices >= pool_size)
            or len(np.unique(indices)) != len(indices)):
        raise ValueError("sel_idx must contain unique integer indices within the target pool")
    return indices.astype(int, copy=False)


def fit_stage3_active_refiner(
    X_cal: np.ndarray,
    Y_cal: np.ndarray,
    X_tgt_pool: np.ndarray,
    sel_idx: np.ndarray,
    Y_sel: np.ndarray,
    stage2_pred: Callable[[np.ndarray], np.ndarray],
    stage2_info: dict,
    *,
    stage1_pred: Callable[[np.ndarray], np.ndarray] | None = None,
    grid8_pred: Callable[[np.ndarray], np.ndarray] | None = None,
    robust_huber: bool = True,
    gate_margin: float | None = None,
):
    """Stage 3 (few-shot active): compares several updaters by held-out target residuals.

    Compares against zero-correction Stage 2 baseline:
      1. bare_eb_affine: Empirical-Bayes James-Stein bias + Huber/Ridge slope (d=0);
      2. stage2_sbc: stabilized slope/bias correction on the Stage 2 predictions;
      3. woodbury_update: Exact rank-K Woodbury target-weighted Tikhonov update;
      4. slot_prep_eb: Subspace-LOT inside Stage 2 preprocessed space + Active-EB.
    Only promotes an updater if it reduces normalized K-sample LOO MSE by >= (1 - gate_margin).
    """
    art = stage2_info["artifacts"]
    tf_fn = art["transform_fn"]
    pred_prep = art["predict_from_prep"]
    Zc_prep = art["Z_cal_prep"]

    Yc2, was_1d = _ensure_2d_y(Y_cal)
    Ys2, _ = _ensure_2d_y(Y_sel)
    sel_idx = _validate_target_indices(sel_idx, len(X_tgt_pool))
    K = len(sel_idx)
    if Ys2.shape != (K, Yc2.shape[1]) or not np.isfinite(Ys2).all():
        raise ValueError("Y_sel must contain one finite response row per selected index")
    if K < 2:
        def predict_base(X_te):
            out = np.asarray(stage2_pred(X_te))
            return out[:, 0] if was_1d and out.ndim == 2 else out

        return predict_base, {"stage": "active", "chosen_branch": "stage2_identity",
                              "K": K, "sel_idx": sel_idx.tolist()}

    Zp_prep = tf_fn(X_tgt_pool)
    Z_sel_prep = Zp_prep[sel_idx]
    yh_sel = np.asarray(pred_prep(Z_sel_prep), dtype=np.float64)
    if yh_sel.ndim == 1:
        yh_sel = yh_sel[:, None]

    y_scale = np.clip(Ys2.std(axis=0, keepdims=True), 1e-6, None).ravel()
    loo0_col = np.mean((Ys2 - yh_sel) ** 2, axis=0)
    loo0_norm = float(np.mean(loo0_col / (y_scale ** 2)))

    def _norm(col_mse: np.ndarray) -> float:
        return float(np.mean(np.asarray(col_mse, dtype=np.float64).ravel() / (y_scale ** 2)))

    candidates: list[tuple[float, str, Callable[[np.ndarray], np.ndarray]]] = []

    def fit_eb_and_score(yhat, features):
        fit = fit_active_residual_corrector(yhat, features, Ys2, robust_huber=robust_huber)
        errors = np.empty_like(Ys2)
        for i in range(K):
            train = np.arange(K) != i
            held_out_fit = fit_active_residual_corrector(
                yhat[train], features[train], Ys2[train], robust_huber=robust_huber,
            )
            errors[i] = Ys2[i] - held_out_fit(yhat[i:i+1], features[i:i+1])[0]
        return fit, np.mean(errors**2, axis=0)

    # 1. Bare Stage 2 + Active-EB (d=0)
    eb_fn, loo_eb = fit_eb_and_score(yh_sel, np.empty((K, 0), dtype=np.float64))
    candidates.append((
        _norm(loo_eb),
        "bare_eb_affine",
        lambda X_q, _eb=eb_fn: _eb(pred_prep(tf_fn(X_q)), np.empty((len(X_q), 0), dtype=np.float64)),
    ))

    # 2. Stabilized Ridge-SBC on Stage 2 predictions
    sbc_fn, loo_sbc = _fit_ridge_sbc(yh_sel, Ys2)
    candidates.append((
        _norm(loo_sbc),
        "stage2_sbc",
        lambda X_q, _sbc=sbc_fn: _sbc(pred_prep(tf_fn(X_q))),
    ))

    for base_name, base_pred in (("grid8_sbc", grid8_pred), ("stage1_ridge_sbc", stage1_pred)):
        if base_pred is None:
            continue
        yh1_sel = np.asarray(base_pred(np.asarray(X_tgt_pool, dtype=np.float64)[sel_idx]), dtype=np.float64)
        if yh1_sel.ndim == 1:
            yh1_sel = yh1_sel[:, None]
        sbc1_fn, loo_sbc1 = _fit_ridge_sbc(yh1_sel, Ys2)
        def _pred_s1_sbc(X_q, _p1=base_pred, _sbc=sbc1_fn):
            yh1 = np.asarray(_p1(X_q), dtype=np.float64)
            if yh1.ndim == 1:
                yh1 = yh1[:, None]
            return _sbc(yh1)
        candidates.append((_norm(loo_sbc1), base_name, _pred_s1_sbc))

    # 3. Exact Rank-K Woodbury Tikhonov Model Updating
    wb_fn, loo_wb = _fit_woodbury_tikhonov_update(
        Zc_prep, Yc2, Z_sel_prep, Ys2,
        zm=art["zm"], zs=art["zs"], gamma=math.exp(art["log_gamma"]),
        eta=float(art.get("eta", 0.0)), P_s=art.get("P_s"), lam_s=art.get("lam_s"),
        zm_tgt=art.get("zm_tgt"),
    )
    if wb_fn is not None:
        candidates.append((
            _norm(loo_wb),
            "woodbury_update",
            lambda X_q, _wb=wb_fn: _wb(tf_fn(X_q)),
        ))

    # 4. Subspace-LOT in Stage 2 preprocessed space + Active-EB (only when K >= 8)
    if K >= 8:
        # E4 fix (2026-11-30): subspace_lot_apply() with mean_match=True translates the
        # target mean back onto the SOURCE mean (ms), but every downstream predictor
        # (predict_from_prep) subtracts zm_eval == zm_tgt. That double correction
        # shifts the mean by (ms - mt) twice. Disabling mean_match when TC is active leaves the
        # output in target coordinates, which is exactly what the predictor expects.
        st_lot = subspace_lot_fit(Zc_prep, Zp_prep, y_src=Yc2, rank=8, basis="auto",
                                  mean_match=not art.get("target_centered", False))
        Z_sel_lot = subspace_lot_apply(Z_sel_prep, st_lot)
        yh_sel_lot = np.asarray(pred_prep(Z_sel_lot), dtype=np.float64)
        if yh_sel_lot.ndim == 1:
            yh_sel_lot = yh_sel_lot[:, None]
        Z_lot_sub = (Z_sel_lot - st_lot["ms"]) @ st_lot["U_r"]
        eb_lot_fn, loo_lot = fit_eb_and_score(yh_sel_lot, Z_lot_sub)
        candidates.append((
            _norm(loo_lot),
            "slot_prep_eb",
            lambda X_q, _st=st_lot, _eb=eb_lot_fn: _eb(
                pred_prep(subspace_lot_apply(tf_fn(X_q), _st)),
                (subspace_lot_apply(tf_fn(X_q), _st) - _st["ms"]) @ _st["U_r"],
            ),
        ))

    eff_margin = float(gate_margin) if gate_margin is not None else (0.85 if K <= 6 else 0.92)
    best_norm, best_name, best_fn = min(candidates, key=lambda c: c[0])
    if best_norm >= eff_margin * loo0_norm:
        chosen_name, chosen_fn = "stage2_identity", stage2_pred
    else:
        chosen_name, chosen_fn = best_name, best_fn

    def predict(X_te: np.ndarray) -> np.ndarray:
        out = np.asarray(chosen_fn(np.asarray(X_te, dtype=np.float64)), dtype=np.float64)
        return out[:, 0] if was_1d and out.ndim == 2 and out.shape[1] == 1 else out

    return predict, {
        "stage": "active",
        "chosen_branch": chosen_name,
        "K": int(K),
        "sel_idx": np.asarray(sel_idx, dtype=int).tolist(),
        "loo_identity_norm": float(loo0_norm),
        "loo_scores_norm": {name: float(val) for val, name, _ in candidates},
        "stage2_chosen": stage2_info["chosen"],
        "stage2_eta": stage2_info["eta"],
    }


def fit_unified_spectral_pipeline(
    X_cal: np.ndarray,
    Y_cal: np.ndarray,
    *,
    X_tgt_unlab: np.ndarray | None = None,
    active_budget_k: int = 0,
    oracle_label_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    sel_idx: np.ndarray | None = None,
    Y_tgt_sel: np.ndarray | None = None,
    lg_grid: np.ndarray | None = None,
    steps: int = 50,
    seed: int = 0,
    ops_bank: str = "phys10",
    allow_target_center: bool = False,
    target_center_protection: str = "pca",
):
    """Unified 3-stage orchestrator across Inductive, Unlabeled Transductive, and Active regimes.

    ops_bank, allow_target_center and target_center_protection are forwarded to Stage 2. The
    library defaults stay phys10 + no target centering; the paper's Phys18 + TC
    configuration must be requested explicitly so the two are never conflated.
    Pre-labeled target responses require explicit pool indices. A positive
    active_budget_k caps the number of distinct indices.
    """
    _validate_target_center_protection(target_center_protection)
    grid = DEFAULT_LG_GRID if lg_grid is None else np.asarray(lg_grid, dtype=np.float64)
    _, was_1d = _ensure_2d_y(Y_cal)

    if X_tgt_unlab is None:
        pred1, inf1 = fit_mk_phys5p_ridge(X_cal, Y_cal, lg_grid=grid, steps=steps, seed=seed)
        def _p1(X_te: np.ndarray) -> np.ndarray:
            out = pred1(X_te)
            return out[:, 0] if was_1d and out.ndim == 2 and out.shape[1] == 1 else out
        inf1["stage"] = "inductive"
        return _p1, inf1

    if active_budget_k < 0 or int(active_budget_k) != active_budget_k:
        raise ValueError("active_budget_k must be a nonnegative integer")
    if Y_tgt_sel is not None and sel_idx is None:
        raise ValueError("Y_tgt_sel requires matching sel_idx")
    if sel_idx is not None:
        sel_idx = _validate_target_indices(sel_idx, len(X_tgt_unlab))
        if active_budget_k > 0 and len(sel_idx) > active_budget_k:
            raise ValueError("sel_idx exceeds active_budget_k")

    pred2, inf2 = fit_di_vopt_ridge(
        X_cal, Y_cal, X_tgt_unlab, lg_grid=grid, return_artifacts=True,
        ops_bank=ops_bank, allow_target_center=allow_target_center,
        target_center_protection=target_center_protection,
    )
    if active_budget_k <= 0 and Y_tgt_sel is None:
        def _p2(X_te: np.ndarray) -> np.ndarray:
            out = pred2(X_te)
            return out[:, 0] if was_1d and out.ndim == 2 and out.shape[1] == 1 else out
        return _p2, inf2

    art = inf2["artifacts"]
    Zp_prep = art["transform_fn"](X_tgt_unlab)
    if sel_idx is None:
        sel_idx, _ = select_vopt_active_samples(
            art["Z_cal_prep"], Zp_prep, art["v_tgt_per_sample"], int(active_budget_k),
            yhat_pool=pred2(X_tgt_unlab), V_r=art.get("V_r"), mu_c=art.get("zm"),
        )
    if Y_tgt_sel is None:
        if oracle_label_fn is None:
            raise ValueError("Stage 3 active mode requires either Y_tgt_sel or oracle_label_fn")
        Y_tgt_sel = oracle_label_fn(sel_idx)

    Yc2, _ = _ensure_2d_y(Y_cal)
    pg8, _, _ = fit_prep_grid(X_cal, Yc2, grid="grid8", lg_grid=grid)
    return fit_stage3_active_refiner(
        X_cal, Y_cal, X_tgt_unlab, sel_idx, Y_tgt_sel, pred2, inf2, grid8_pred=pg8
    )


# --------------------------------------------------------------------------- #
# Standard Literature Baselines (for fair head-to-head benchmarking)
# --------------------------------------------------------------------------- #
def fit_coral_ridge(
    X_cal: np.ndarray,
    Y_cal: np.ndarray,
    X_tgt_unlab: np.ndarray,
    *,
    lg_grid: np.ndarray | None = None,
    reg: float = 1e-4,
    full_rank: bool = False,
):
    """CORAL + Ridge after Grid8 selection. Default uses at most 24 source PCs.

    full_rank=True whitens and recolors in the entire wavelength space, including
    target variation outside the source span. Its covariance matrices are L x L.
    """
    if not np.isfinite(reg) or reg < 0 or (full_rank and reg == 0):
        raise ValueError("CORAL needs nonnegative regularization (positive for full rank)")
    grid = DEFAULT_LG_GRID if lg_grid is None else np.asarray(lg_grid, dtype=np.float64)
    Xc = np.asarray(X_cal, dtype=np.float64)
    Xt = np.asarray(X_tgt_unlab, dtype=np.float64)
    Yc, _ = _ensure_2d_y(Y_cal)

    _, g8_chosen, _ = fit_prep_grid(Xc, Yc, grid="grid8", lg_grid=grid)
    op_fn = _build_phys10_ops(Xc)[g8_chosen]
    Zc = op_fn(Xc)
    Zt = op_fn(Xt)

    mu_s = Zc.mean(axis=0, keepdims=True)
    mu_t = Zt.mean(axis=0, keepdims=True)
    Zsc, Ztc = Zc - mu_s, Zt - mu_t
    if full_rank:
        V_r = None
        r = Zsc.shape[1]
        Zs_r, Zt_r = Zsc, Ztc
    else:
        _, S_s, Vt_s = np.linalg.svd(Zsc, full_matrices=False)
        r = min(24, len(S_s), max(1, len(Zc) - 2))
        V_r = Vt_s[:r].T
        Zs_r, Zt_r = Zsc @ V_r, Ztc @ V_r

    Cs = (Zs_r.T @ Zs_r) / max(len(Zs_r) - 1, 1) + reg * np.eye(r)
    Ct = (Zt_r.T @ Zt_r) / max(len(Zt_r) - 1, 1) + reg * np.eye(r)
    es, Us = np.linalg.eigh(Cs)
    et, Ut = np.linalg.eigh(Ct)
    floor = reg if full_rank else 1e-9
    Cs_inv_sqrt = (Us / np.sqrt(np.maximum(es, floor))) @ Us.T
    Ct_sqrt = (Ut * np.sqrt(np.maximum(et, floor))) @ Ut.T
    A_coral = Cs_inv_sqrt @ Ct_sqrt
    Zc_al = Zs_r @ A_coral

    # Exact Allen-PRESS Ridge in aligned space
    ymu = Yc.mean(axis=0, keepdims=True)
    ysd = np.clip(Yc.std(axis=0, keepdims=True), 1e-9, None)
    Yn = (Yc - ymu) / ysd
    Yc_c = Yn - Yn.mean(axis=0, keepdims=True)
    zs = float(np.sqrt((Zc_al * Zc_al).sum(axis=1).mean() + 1e-12))
    Ac = Zc_al / zs
    U, S, Vh = np.linalg.svd(Ac, full_matrices=False)
    S2, UtY, U2 = S * S, U.T @ Yc_c, U * U
    best = (float("inf"), 0.0)
    for lg in grid:
        g = math.exp(float(lg))
        f = S2 / (S2 + g)
        R = Yc_c - U @ (f[:, None] * UtY)
        hc = (1.0 / len(Ac)) + (U2 @ f)
        mse = float(((R / np.maximum(1.0 - hc, 1e-9)[:, None]) ** 2).mean())
        if mse < best[0]:
            best = (mse, g)
    W = Vh.T @ ((S / (S2 + best[1]))[:, None] * UtY)

    def predict(X_te: np.ndarray) -> np.ndarray:
        Zt_te = op_fn(np.asarray(X_te, dtype=np.float64)) - mu_t
        if V_r is not None:
            Zt_te = Zt_te @ V_r
        return ((Zt_te / zs) @ W) * ysd + ymu

    return predict, {"chosen": g8_chosen, "alignment_space": "full" if full_rank else "source_pca",
                     "alignment_dim": r, "reg": reg}


def fit_sbc_baseline(pred_base: Callable[[np.ndarray], np.ndarray], X_sel: np.ndarray, Y_sel: np.ndarray):
    """Classical ASTM E1655 Slope/Bias Correction (OLS affine per target on base predictions)."""
    Ys, _ = _ensure_2d_y(Y_sel)
    yh_k = np.asarray(pred_base(X_sel), dtype=np.float64)
    if yh_k.ndim == 1:
        yh_k = yh_k[:, None]
    coefs = []
    for j in range(Ys.shape[1]):
        A = np.column_stack([yh_k[:, j], np.ones(len(yh_k), dtype=np.float64)])
        c, *_ = np.linalg.lstsq(A, Ys[:, j], rcond=None)
        coefs.append((float(c[0]), float(c[1])))

    def predict(X_te: np.ndarray) -> np.ndarray:
        yh = np.asarray(pred_base(X_te), dtype=np.float64)
        if yh.ndim == 1:
            yh = yh[:, None]
        out = np.empty_like(yh)
        for j, (slp, b) in enumerate(coefs):
            out[:, j] = slp * yh[:, j] + b
        return out

    return predict


def fit_aug_ridge_baseline(
    X_cal: np.ndarray,
    Y_cal: np.ndarray,
    X_sel: np.ndarray,
    Y_sel: np.ndarray,
    *,
    lg_grid: np.ndarray | None = None,
):
    """Standard calibration augmentation Ridge on [X_cal; X_sel] using Grid8(cal) operator."""
    grid = DEFAULT_LG_GRID if lg_grid is None else np.asarray(lg_grid, dtype=np.float64)
    Yc, _ = _ensure_2d_y(Y_cal)
    Ys, _ = _ensure_2d_y(Y_sel)
    _, g8_chosen, _ = fit_prep_grid(X_cal, Yc, grid="grid8", lg_grid=grid)
    op_fn = _build_phys10_ops(X_cal)[g8_chosen]
    X_aug = np.vstack([X_cal, X_sel])
    Y_aug = np.vstack([Yc, Ys])
    Z_aug = op_fn(X_aug)
    zm = Z_aug.mean(axis=0, keepdims=True)
    Zc = Z_aug - zm
    zs = float(np.sqrt((Zc * Zc).sum(axis=1).mean() + 1e-12))
    A = Zc / zs
    ymu = Y_aug.mean(axis=0, keepdims=True)
    ysd = np.clip(Y_aug.std(axis=0, keepdims=True), 1e-9, None)
    Yn = (Y_aug - ymu) / ysd
    Yc_c = Yn - Yn.mean(axis=0, keepdims=True)
    U, S, Vh = np.linalg.svd(A, full_matrices=False)
    S2, UtY, U2 = S * S, U.T @ Yc_c, U * U
    best = (float("inf"), 0.0)
    for lg in grid:
        g = math.exp(float(lg))
        f = S2 / (S2 + g)
        R = Yc_c - U @ (f[:, None] * UtY)
        hc = (1.0 / len(A)) + (U2 @ f)
        mse = float(((R / np.maximum(1.0 - hc, 1e-9)[:, None]) ** 2).mean())
        if mse < best[0]:
            best = (mse, g)
    W = Vh.T @ ((S / (S2 + best[1]))[:, None] * UtY)

    def predict(X_te: np.ndarray) -> np.ndarray:
        Zt = (op_fn(np.asarray(X_te, dtype=np.float64)) - zm) / zs
        return (Zt @ W) * ysd + ymu

    return predict
