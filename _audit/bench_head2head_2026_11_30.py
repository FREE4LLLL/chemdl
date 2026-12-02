"""Benchmark helpers used in the paper, extracted from the development benchmark."""
from pathlib import Path

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

from _audit._deploy_holdout_loaders import load_deploy_holdout_tasks
from _audit._round3_unseen_loaders import load_round3_unseen_tasks
from chemdl.corn import load_corn
from chemdl.tablets import load_tablets
from chemdl.unified_pipeline import _build_phys10_ops

ROOT = Path(__file__).resolve().parents[1]


def _calc_wasserstein_1d(ys: np.ndarray, yt: np.ndarray, n_points: int = 100) -> float:
    prob = np.linspace(0.0, 1.0, n_points)
    qs = np.quantile(np.asarray(ys, dtype=np.float64).ravel(), prob)
    qt = np.quantile(np.asarray(yt, dtype=np.float64).ravel(), prob)
    return float(np.mean(np.abs(qs - qt)))


def fit_predict_apf_wd_phys10(
    X_cal: np.ndarray, Y_cal: np.ndarray, X_tgt_adapt: np.ndarray, X_eval: np.ndarray,
    *, lv_range: tuple[int, ...] = (6, 7, 8, 9, 10)
) -> np.ndarray:
    """Exact Gu 2026 dual-metric (norm_RMSECV^2 + norm_WD^2) over Phys10 x LV_range."""
    Yc = np.asarray(Y_cal, dtype=np.float64)
    if Yc.ndim == 1:
        Yc = Yc[:, None]
    ops = _build_phys10_ops(X_cal)
    kf = KFold(n_splits=4, shuffle=True, random_state=0)
    splits = list(kf.split(X_cal))
    max_fold_lv = min(X_cal.shape[1], min(len(tr) - 1 for tr, _ in splits))
    lvs = sorted({max(1, min(lv, max_fold_lv)) for lv in lv_range})
    fold_ops = [_build_phys10_ops(X_cal[tr]) for tr, _ in splits]

    preds_out = []
    for j in range(Yc.shape[1]):
        y = Yc[:, j]
        cands = []
        for name, fn in ops.items():
            Zc = fn(X_cal)
            Z_ad = fn(X_tgt_adapt)
            Z_ev = fn(X_eval)
            max_lv = max(lvs)
            res_by_lv = {lv: np.zeros_like(y) for lv in lvs}
            for (tr_i, va_i), ops_i in zip(splits, fold_ops):
                fn_i = ops_i[name]
                Ztr, Zva = fn_i(X_cal[tr_i]), fn_i(X_cal[va_i])
                m_cv = PLSRegression(n_components=max_lv, scale=False).fit(Ztr, y[tr_i])
                for lv in lvs:
                    coef = m_cv.x_rotations_[:, :lv] @ m_cv.y_loadings_[:, :lv].T
                    res_by_lv[lv][va_i] = y[va_i] - ((Zva - m_cv._x_mean) @ coef + m_cv._y_mean).ravel()
            m_full = PLSRegression(n_components=max_lv, scale=False).fit(Zc, y)
            for lv in lvs:
                rmsecv = float(np.sqrt(np.mean(res_by_lv[lv] ** 2)))
                coef = m_full.x_rotations_[:, :lv] @ m_full.y_loadings_[:, :lv].T
                ys_hat = ((Zc - m_full._x_mean) @ coef + m_full._y_mean).ravel()
                yt_hat = ((Z_ad - m_full._x_mean) @ coef + m_full._y_mean).ravel()
                ye_hat = ((Z_ev - m_full._x_mean) @ coef + m_full._y_mean).ravel()
                wd = _calc_wasserstein_1d(ys_hat, yt_hat)
                cands.append((rmsecv, wd, ye_hat))
        R = np.array([c[0] for c in cands])
        W = np.array([c[1] for c in cands])
        Rn = (R - R.min()) / max(R.max() - R.min(), 1e-12)
        Wn = (W - W.min()) / max(W.max() - W.min(), 1e-12)
        best = int(np.argmin(Rn ** 2 + Wn ** 2))
        preds_out.append(cands[best][2])
    out = np.column_stack(preds_out)
    return out.ravel() if Y_cal.ndim == 1 else out


def _p2d(y):
    a = np.asarray(y, dtype=np.float64)
    return a[:, None] if a.ndim == 1 else a


def _load_15_unified_tasks():
    c = load_corn()
    tab = load_tablets()
    dp = {x["task_id"]: x for x in load_deploy_holdout_tasks(ROOT)}
    r3 = {x["task_id"]: x for x in load_round3_unseen_tasks(ROOT)}
    return [
        ("Corn_m5_to_mp5", "shift_inst", c["m5"], _p2d(c["y"]), c["mp5"], _p2d(c["y"])),
        ("Corn_m5_to_mp6", "shift_inst", c["m5"], _p2d(c["y"]), c["mp6"], _p2d(c["y"])),
        ("Tablets_X1_to_X2", "shift_inst", tab["X1"][tab["part"] == 0], _p2d(tab["y"][tab["part"] == 0]),
         tab["X2"][tab["part"] == 1], _p2d(tab["y"][tab["part"] == 1])),
        ("CRAW_Wheat_Moist", "shift_year", dp["Deploy_CRAW_Wheat_XDS_Moist_NewOnly__Temporal"]["X_cal"],
         _p2d(dp["Deploy_CRAW_Wheat_XDS_Moist_NewOnly__Temporal"]["y_cal"]),
         dp["Deploy_CRAW_Wheat_XDS_Moist_NewOnly__Temporal"]["X_test"],
         _p2d(dp["Deploy_CRAW_Wheat_XDS_Moist_NewOnly__Temporal"]["y_test"])),
        ("CRAW_Wheat_Prot", "shift_year", dp["Deploy_CRAW_Wheat_XDS_Prot_NewOnly__Temporal"]["X_cal"],
         _p2d(dp["Deploy_CRAW_Wheat_XDS_Prot_NewOnly__Temporal"]["y_cal"]),
         dp["Deploy_CRAW_Wheat_XDS_Prot_NewOnly__Temporal"]["X_test"],
         _p2d(dp["Deploy_CRAW_Wheat_XDS_Prot_NewOnly__Temporal"]["y_test"])),
        ("CRAW_Barley_Moist", "shift_year", dp["Deploy_CRAW_Barley_NIRS5000_Moist__Temporal"]["X_cal"],
         _p2d(dp["Deploy_CRAW_Barley_NIRS5000_Moist__Temporal"]["y_cal"]),
         dp["Deploy_CRAW_Barley_NIRS5000_Moist__Temporal"]["X_test"],
         _p2d(dp["Deploy_CRAW_Barley_NIRS5000_Moist__Temporal"]["y_test"])),
        ("CRAW_Barley_Prot", "shift_year", dp["Deploy_CRAW_Barley_NIRS5000_Prot__Temporal"]["X_cal"],
         _p2d(dp["Deploy_CRAW_Barley_NIRS5000_Prot__Temporal"]["y_cal"]),
         dp["Deploy_CRAW_Barley_NIRS5000_Prot__Temporal"]["X_test"],
         _p2d(dp["Deploy_CRAW_Barley_NIRS5000_Prot__Temporal"]["y_test"])),
        ("PeaForage_CP", "shift_year", r3["R3_PeaForage_2019to2020__CP"]["X_cal"],
         _p2d(r3["R3_PeaForage_2019to2020__CP"]["y_cal"]),
         r3["R3_PeaForage_2019to2020__CP"]["X_test"],
         _p2d(r3["R3_PeaForage_2019to2020__CP"]["y_test"])),
        ("PeaForage_ADF", "shift_year", r3["R3_PeaForage_2019to2020__ADF"]["X_cal"],
         _p2d(r3["R3_PeaForage_2019to2020__ADF"]["y_cal"]),
         r3["R3_PeaForage_2019to2020__ADF"]["X_test"],
         _p2d(r3["R3_PeaForage_2019to2020__ADF"]["y_test"])),
        ("PeaForage_NDF", "shift_year", r3["R3_PeaForage_2019to2020__NDF"]["X_cal"],
         _p2d(r3["R3_PeaForage_2019to2020__NDF"]["y_cal"]),
         r3["R3_PeaForage_2019to2020__NDF"]["X_test"],
         _p2d(r3["R3_PeaForage_2019to2020__NDF"]["y_test"])),
        ("AustrianSoil_SOC", "shift_year", r3["R3_AustrianSoil_Pre21toPost21__SOC"]["X_cal"],
         _p2d(r3["R3_AustrianSoil_Pre21toPost21__SOC"]["y_cal"]),
         r3["R3_AustrianSoil_Pre21toPost21__SOC"]["X_test"],
         _p2d(r3["R3_AustrianSoil_Pre21toPost21__SOC"]["y_test"])),
        ("AustrianSoil_TN", "shift_year", r3["R3_AustrianSoil_Pre21toPost21__TN"]["X_cal"],
         _p2d(r3["R3_AustrianSoil_Pre21toPost21__TN"]["y_cal"]),
         r3["R3_AustrianSoil_Pre21toPost21__TN"]["X_test"],
         _p2d(r3["R3_AustrianSoil_Pre21toPost21__TN"]["y_test"])),
        ("Melamine_R568_R862", "shift_concept", dp["Deploy_Melamine_R568_to_R862__CloudPoint"]["X_cal"],
         _p2d(dp["Deploy_Melamine_R568_to_R862__CloudPoint"]["y_cal"]),
         dp["Deploy_Melamine_R568_to_R862__CloudPoint"]["X_test"],
         _p2d(dp["Deploy_Melamine_R568_to_R862__CloudPoint"]["y_test"])),
        ("Wheat_A1_iid", "iid_ctrl", dp["Deploy_Wheat_A1_Official__Protein"]["X_cal"],
         _p2d(dp["Deploy_Wheat_A1_Official__Protein"]["y_cal"]),
         dp["Deploy_Wheat_A1_Official__Protein"]["X_test"],
         _p2d(dp["Deploy_Wheat_A1_Official__Protein"]["y_test"])),
        ("Walnut_Moist_iid", "iid_ctrl", r3["R3_Walnut_Official__Moisture"]["X_cal"],
         _p2d(r3["R3_Walnut_Official__Moisture"]["y_cal"]),
         r3["R3_Walnut_Official__Moisture"]["X_test"],
         _p2d(r3["R3_Walnut_Official__Moisture"]["y_test"])),
    ]
