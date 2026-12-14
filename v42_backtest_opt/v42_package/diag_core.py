# -*- coding: utf-8 -*-
"""诊断与优化的公共数据层：一次性载入行情/信号，并缓存到 .cache/ 加速反复实验。"""
import os
import numpy as np
import pandas as pd
from strategy_core import (load_panel, load_factor_matrix, load_st_matrix,
                           build_signals, MAIN_PREFIX)

CACHE = ".cache"
os.makedirs(CACHE, exist_ok=True)


def get_all(data_dir="data", rebuild=False):
    """返回 (SG, dates, codes, names, F, ST, uni)"""
    f_npz = f"{CACHE}/panel.npz"
    if os.path.exists(f_npz) and not rebuild:
        z = np.load(f_npz, allow_pickle=True)
        dates = z["dates"].astype("datetime64[D]")
        codes = list(z["codes"])
        SG = {k: z[k] for k in z.files if k not in ("dates", "codes")}
        SG["diag"] = {}
    else:
        P, dates, codes = load_panel(data_dir)
        F = load_factor_matrix(data_dir, dates, codes)
        ST, TS, st_cov = load_st_matrix(data_dir, dates, codes)
        SG = build_signals(P, F, dates, codes, _ipo(data_dir), ST, TS, st_cov)
        np.savez_compressed(f_npz, dates=dates, codes=np.array(codes),
                            **{k: v for k, v in SG.items() if isinstance(v, np.ndarray)})
    uni = pd.read_csv(f"{data_dir}/universe.csv")
    names = dict(zip(uni["code"], uni["code_name"]))
    return SG, dates, codes, names, uni


def _ipo(data_dir="data"):
    uni = pd.read_csv(f"{data_dir}/universe.csv")
    return {c: pd.Timestamp(d) for c, d in
            zip(uni["code"], pd.to_datetime(uni["ipoDate"], errors="coerce"))}


MATRIX_KEYS = ("O", "H", "C", "U", "D", "A", "S", "F", "valid", "sig", "down_limit")


def market_features(SG, dates):
    """全市场情绪指标（只用当日及之前数据，全部为收盘后可观测）"""
    C, O = SG["C"], SG["O"]
    U = SG["U"]
    valid = SG["valid"]
    T = C.shape[0]
    with np.errstate(invalid="ignore"):
        lu = (np.abs(C - U) < 1e-3) & valid            # 当日收盘涨停家数
        r = C / np.vstack([np.full((1, C.shape[1]), np.nan), C[:-1]]) - 1.0
    # 等权主板指数（用当日收益等权平均，涨幅截断到 ±11% 以免异常值主导）
    r_c = np.clip(r, -0.11, 0.11)
    with np.errstate(invalid="ignore"):
        mkt_ret = np.nanmean(np.where(valid, r_c, np.nan), axis=1)
    idx = np.cumprod(1.0 + np.nan_to_num(mkt_ret))
    s = pd.Series(idx)
    ma20 = s.rolling(20).mean().values
    ma60 = s.rolling(60).mean().values
    breadth = lu.sum(axis=1)                        # 涨停家数
    # 昨日涨停股的“次日溢价”滚动均值（用 T-1 日涨停股在 T 日的开盘缺口）
    gap = np.full_like(C, np.nan)
    gap[1:] = O[1:] / C[:-1] - 1.0
    with np.errstate(invalid="ignore"):
        gap = np.where(valid & np.isfinite(gap), gap, np.nan)
    prev_lu = np.vstack([np.zeros((1, C.shape[1]), bool), lu[:-1]])
    with np.errstate(invalid="ignore"):
        lu_num = np.nansum(np.where(prev_lu, gap, np.nan), axis=1)
        lu_cnt = np.isfinite(gap) & prev_lu
    prem = np.where(lu_cnt.sum(axis=1) > 0, lu_num / np.maximum(lu_cnt.sum(axis=1), 1), np.nan)
    with np.errstate(invalid="ignore"):
        dl = (np.abs(C - SG["D"]) < 1e-3) & valid
        down_lim = dl.sum(axis=1)
    vol20 = pd.Series(np.nan_to_num(mkt_ret)).rolling(20).std().values
    med_ret = np.nanmedian(r_c, axis=1)
    return dict(mkt_ret=mkt_ret, idx=idx, ma20=ma20, ma60=ma60,
                breadth=breadth, lu_prem=prem, down_lim=down_lim, vol20=vol20, med_ret=med_ret,
                lu_ratio=lu.sum(axis=1) / np.maximum(np.isfinite(r).sum(axis=1), 1))
