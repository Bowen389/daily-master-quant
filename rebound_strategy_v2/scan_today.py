"""Daily post-close scanner for T1 (Two-Up-One-Down V2), P2 (One-Up-One-Down V2), and T1 U P2 Union."""
from __future__ import annotations

import numpy as np
import pandas as pd
from tdx_loader import load_data
from rebound_engine import round_fen


def scan_latest():
    data = load_data()
    dates = data["dates"]
    O = data["open"].astype(np.float64)
    H = data["high"].astype(np.float64)
    L = data["low"].astype(np.float64)
    C = data["close"].astype(np.float64)
    A = data["amount"].astype(np.float64)
    codes = data["codes"]
    names = data["names"]

    n_dates, n_stocks = C.shape
    t1 = n_dates - 1  # T-1 is the latest completed trading day (2026-12-02)
    print(f"Latest TDX trading day (T-1): {dates[t1]}  (Candidates for next trading day T)")

    prev_C = np.vstack([np.full((1, n_stocks), np.nan), C[:-1]])
    ret = (C - prev_C) / prev_C
    lim_up = round_fen(prev_C * 1.10)
    is_zt = (C >= lim_up - 1e-4) & np.isfinite(C) & np.isfinite(prev_C)
    is_oneword_zt = is_zt & (L >= lim_up - 1e-4)
    is_reset = (np.abs(ret) > 0.112) | (~np.isfinite(C)) | (C <= 0)

    df_C = pd.DataFrame(C)
    df_H = pd.DataFrame(H)
    df_L = pd.DataFrame(L)
    df_A = pd.DataFrame(A)
    df_valid = pd.DataFrame(np.isfinite(C).astype(np.int8))

    cum_bars = df_valid.cumsum().to_numpy()
    valid20 = df_valid.rolling(20).sum().to_numpy()
    amt_ma20 = df_A.rolling(20).mean().to_numpy()
    hi60_prev = df_H.rolling(60, min_periods=20).max().shift(1).to_numpy()
    lo60_prev = df_L.rolling(60, min_periods=20).min().shift(1).to_numpy()
    ma20 = df_C.rolling(20).mean().to_numpy()
    vol20 = pd.DataFrame(ret).rolling(20).std().to_numpy()

    prev_is_zt = np.vstack([np.zeros((1, n_stocks), dtype=bool), is_zt[:-1]])
    rng60 = hi60_prev - lo60_prev
    with np.errstate(divide="ignore", invalid="ignore"):
        pos60_prev_day = np.where(rng60 > 1e-6, (prev_C - lo60_prev) / rng60, np.nan)
    sig_first_zt = is_zt & (~prev_is_zt) & (~is_oneword_zt) & (pos60_prev_day <= 0.5)

    day_rng = H - L
    with np.errstate(divide="ignore", invalid="ignore"):
        close_in_rng = np.where(day_rng > 1e-6, (C - L) / day_rng, 0.0)
    amt_ma20_prev = df_A.rolling(20).mean().shift(1).to_numpy()
    sig_big_yang = (
        (ret >= 0.05)
        & ((C - O) / prev_C >= 0.035)
        & (A >= 2.0 * amt_ma20_prev)
        & (close_in_rng >= 0.75)
        & (~is_reset)
    )

    # At T-1 = t1:
    # T-4 = t1-3, T-3 = t1-2, T-2 = t1-1, T-1 = t1
    # Initiation window [T-20 .. T-4] = [t1-19 .. t1-3] (slice t1-19 : t1-2)
    c_m4, c_m3, c_m2, c_m1 = C[t1 - 3], C[t1 - 2], C[t1 - 1], C[t1]
    o_m1, h_m1 = O[t1], H[t1]
    a_m1, a_m2 = A[t1], A[t1 - 1]
    r_m3, r_m2, r_m1 = ret[t1 - 2], ret[t1 - 1], ret[t1]

    no_reset = (~is_reset[t1 - 2]) & (~is_reset[t1 - 1]) & (~is_reset[t1]) & np.isfinite(c_m4)
    univ = (cum_bars[t1] >= 60) & (c_m1 >= 3.0) & (valid20[t1] >= 20) & (amt_ma20[t1] >= 3e7) & no_reset
    has_init = np.any(sig_first_zt[t1 - 19:t1 - 2] | sig_big_yang[t1 - 19:t1 - 2], axis=0)

    pat_t1 = (r_m3 >= 0.005) & (r_m3 <= 0.045) & (r_m2 >= 0.005) & (r_m2 <= 0.045) & (r_m1 <= -0.005) & (r_m1 >= -0.045) & (c_m1 < o_m1) & (c_m1 > c_m4)
    pat_p2 = (r_m2 >= 0.01) & (r_m2 <= 0.05) & (r_m1 <= -0.005) & (r_m1 >= -0.045) & (c_m1 < o_m1) & (c_m1 > c_m3)

    def build_table(mask: np.ndarray, label: str) -> pd.DataFrame:
        idxs = np.where(univ & has_init & mask)[0]
        rows = []
        for j in idxs:
            trig = float(round_fen(h_m1[j] + 0.01))
            max_open = float(round_fen(trig * 1.01))
            rows.append({
                "code": str(codes[j]),
                "name": str(names[j]),
                "c_m1": float(c_m1[j]),
                "r_m1%": float(r_m1[j] * 100),
                "trig_hi": trig,
                "max_open": max_open,
                "trig_dist%": float((trig / c_m1[j] - 1.0) * 100),
                "bias_ma20%": float((c_m1[j] / ma20[t1, j] - 1.0) * 100),
                "vol20%": float(vol20[t1, j] * 100),
                "amt_yi": float(a_m1[j] / 1e8),
                "amt_ratio_prev": float(a_m1[j] / max(a_m2[j], 1.0)),
            })
        df = pd.DataFrame(rows)
        if len(df) == 0:
            print(f"\n=== {label}: 0 candidates ===")
            return df
        # V2_rel4 equal-weight rank (higher = better)
        df["v2_score"] = 100.0 * (1.0 - 0.25 * (
            df["bias_ma20%"].rank(pct=True, ascending=True)
            + df["vol20%"].rank(pct=True, ascending=True)
            + df["amt_yi"].rank(pct=True, ascending=True)
            + df["amt_ratio_prev"].rank(pct=True, ascending=False)
        ))
        df = df.sort_values("v2_score", ascending=False).reset_index(drop=True)
        print(f"\n=== {label} (Total: {len(df)} candidates; Top 5 by V2_rel4) ===")
        print(df.head(5).to_string(index=True, float_format=lambda x: f"{x:.2f}"))
        return df

    df1 = build_table(pat_t1, "T1 进二退一 V2 (明日突破条件单候选)")
    df2 = build_table(pat_p2, "P2 一阳一阴 V2 (明日突破条件单候选)")
    dfu = build_table(pat_t1 | pat_p2, "T1 ∪ P2 单账户联合池 V2")
    if len(df1) > 0:
        print("\n=== 原版原型 (T1 按回调日成交额降序 Top 3) ===")
        print(df1.sort_values("amt_yi", ascending=False).head(3)[["code", "name", "c_m1", "trig_hi", "max_open", "amt_yi"]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    scan_latest()
