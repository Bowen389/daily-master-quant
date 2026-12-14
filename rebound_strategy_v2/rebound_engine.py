"""Baseline reproduction & vectorized feature extraction for Two-Up-One-Down Rebound."""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from tdx_loader import load_data


def round_fen(x: np.ndarray) -> np.ndarray:
    return np.floor(x * 100.0 + 0.5) / 100.0


def build_events(end_date: int = 20261118) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Extract all Two-Up-One-Down candidates & triggered events with rich causal features."""
    t0 = time.time()
    data = load_data()
    dates = data["dates"]
    mask_d = dates <= end_date
    dates = dates[mask_d]
    O = data["open"][mask_d].astype(np.float64)
    H = data["high"][mask_d].astype(np.float64)
    L = data["low"][mask_d].astype(np.float64)
    C = data["close"][mask_d].astype(np.float64)
    A = data["amount"][mask_d].astype(np.float64)
    V = data["vol"][mask_d].astype(np.float64)
    idx_C = data["idx_close"][mask_d].astype(np.float64)
    codes = data["codes"]
    names = data["names"]

    n_dates, n_stocks = C.shape

    # Previous close
    prev_C = np.vstack([np.full((1, n_stocks), np.nan), C[:-1]])
    ret = (C - prev_C) / prev_C

    # Limit-up / limit-down prices (10% main board)
    lim_up = round_fen(prev_C * 1.10)
    lim_dn = round_fen(prev_C * 0.90)
    is_zt = (C >= lim_up - 1e-4) & np.isfinite(C) & np.isfinite(prev_C)
    is_dt = (C <= lim_dn + 1e-4) & np.isfinite(C) & np.isfinite(prev_C)
    is_oneword_zt = is_zt & (L >= lim_up - 1e-4)

    # Price reset / ex-dividend anomaly detection (|ret| > 11.2% on main board)
    is_reset = (np.abs(ret) > 0.112) | (~np.isfinite(C)) | (C <= 0)

    # Market-level daily stats (main board non-ST)
    valid_ret = np.isfinite(ret) & (np.abs(ret) <= 0.112)
    mkt_up_ratio = np.full(n_dates, np.nan)
    mkt_med_ret = np.full(n_dates, np.nan)
    mkt_zt_cnt = np.full(n_dates, 0, dtype=np.int32)
    mkt_dt_cnt = np.full(n_dates, 0, dtype=np.int32)
    for t in range(1, n_dates):
        r_t = ret[t, valid_ret[t]]
        if len(r_t) > 100:
            mkt_up_ratio[t] = np.mean(r_t > 0)
            mkt_med_ret[t] = np.median(r_t)
        mkt_zt_cnt[t] = int(np.sum(is_zt[t]))
        mkt_dt_cnt[t] = int(np.sum(is_dt[t]))

    # Rolling 5-day mean of market median ret (causal: up to t)
    mkt_med5 = pd.Series(mkt_med_ret).rolling(5).mean().to_numpy()
    mkt_up5 = pd.Series(mkt_up_ratio).rolling(5).mean().to_numpy()
    idx_ma5 = pd.Series(idx_C).rolling(5).mean().to_numpy()
    idx_ma10 = pd.Series(idx_C).rolling(10).mean().to_numpy()
    idx_ma20 = pd.Series(idx_C).rolling(20).mean().to_numpy()
    idx_ma60 = pd.Series(idx_C).rolling(60).mean().to_numpy()
    idx_ret5 = idx_C / np.roll(idx_C, 5) - 1.0
    idx_ret5[:5] = np.nan
    idx_ret20 = idx_C / np.roll(idx_C, 20) - 1.0
    idx_ret20[:20] = np.nan

    # Precompute rolling stats per stock using pandas DataFrames (fast Cython rolling)
    df_C = pd.DataFrame(C)
    df_H = pd.DataFrame(H)
    df_L = pd.DataFrame(L)
    df_A = pd.DataFrame(A)
    df_valid = pd.DataFrame(np.isfinite(C).astype(np.int8))

    # Cumulative valid bar count (for >=60 historical bars)
    cum_bars = df_valid.cumsum().to_numpy()
    # Rolling 20-day valid count & mean amount (strictly prior 20 days -> shift(1))
    valid20_prev = df_valid.rolling(20).sum().shift(1).to_numpy()
    amt_ma20_prev = df_A.rolling(20).mean().shift(1).to_numpy()
    amt_ma5_prev = df_A.rolling(5).mean().shift(1).to_numpy()
    # Rolling 60-day high/low (up to day k-1 -> shift(1))
    hi60_prev = df_H.rolling(60, min_periods=20).max().shift(1).to_numpy()
    lo60_prev = df_L.rolling(60, min_periods=20).min().shift(1).to_numpy()
    hi20_prev = df_H.rolling(20, min_periods=10).max().shift(1).to_numpy()
    lo20_prev = df_L.rolling(20, min_periods=10).min().shift(1).to_numpy()
    ma5_prev = df_C.rolling(5).mean().shift(1).to_numpy()
    ma10_prev = df_C.rolling(10).mean().shift(1).to_numpy()
    ma20_prev = df_C.rolling(20).mean().shift(1).to_numpy()
    ma60_prev = df_C.rolling(60).mean().shift(1).to_numpy()
    ret_std20_prev = pd.DataFrame(ret).rolling(20).std().shift(1).to_numpy()

    # Initiation signals on each day k:
    # 1) Low-position first limit-up (低位首板)
    prev_is_zt = np.vstack([np.zeros((1, n_stocks), dtype=bool), is_zt[:-1]])
    rng60 = hi60_prev - lo60_prev
    pos60_prev_day = np.where(rng60 > 1e-6, (prev_C - lo60_prev) / rng60, np.nan)
    sig_first_zt = is_zt & (~prev_is_zt) & (~is_oneword_zt) & (pos60_prev_day <= 0.5)

    # 2) Explosive Yang (爆阳)
    day_rng = H - L
    close_in_rng = np.where(day_rng > 1e-6, (C - L) / day_rng, 0.0)
    body_pct = (C - O) / prev_C
    sig_big_yang = (
        (ret >= 0.05)
        & (body_pct >= 0.035)
        & (A >= 2.0 * amt_ma20_prev)
        & (close_in_rng >= 0.75)
        & (~is_reset)
    )

    # Pattern check at day T (indices t >= 65 and t <= n_dates - 2)
    # T-3, T-2: ret in [0.005, 0.045]
    # T-1: ret in [-0.045, -0.005], close < open, close(T-1) > close(T-4)
    # No reset/NaN across T-4..T-1 (and T itself)
    rows = []
    for t in range(65, n_dates - 1):
        # Universe & pattern vectorized over all stocks at day t
        c_m4 = C[t - 4]
        c_m3 = C[t - 3]
        c_m2 = C[t - 2]
        c_m1 = C[t - 1]
        o_m1 = O[t - 1]
        h_m1 = H[t - 1]
        l_m1 = L[t - 1]
        a_m1 = A[t - 1]
        a_m2 = A[t - 2]

        r_m3 = ret[t - 3]
        r_m2 = ret[t - 2]
        r_m1 = ret[t - 1]

        no_reset = (
            (~is_reset[t - 3])
            & (~is_reset[t - 2])
            & (~is_reset[t - 1])
            & np.isfinite(c_m4)
            & np.isfinite(O[t])
            & np.isfinite(C[t])
            & (~is_reset[t])
        )
        univ = (
            (cum_bars[t - 1] >= 60)
            & (c_m1 >= 3.0)
            & (valid20_prev[t] >= 20)
            & (amt_ma20_prev[t] >= 3e7)
            & no_reset
        )
        pat = (
            (r_m3 >= 0.005) & (r_m3 <= 0.045)
            & (r_m2 >= 0.005) & (r_m2 <= 0.045)
            & (r_m1 <= -0.005) & (r_m1 >= -0.045)
            & (c_m1 < o_m1)
            & (c_m1 > c_m4)
        )
        cand_mask = univ & pat
        if not np.any(cand_mask):
            continue

        # Check initiation in [t-20, t-4]
        w_zt = sig_first_zt[t - 20:t - 3]   # shape (17, n_stocks), index 0 is t-20, 16 is t-4
        w_by = sig_big_yang[t - 20:t - 3]
        has_zt = np.any(w_zt, axis=0)
        has_by = np.any(w_by, axis=0)
        has_init = has_zt | has_by

        final_mask = cand_mask & has_init
        idxs = np.where(final_mask)[0]
        if len(idxs) == 0:
            continue

        for j in idxs:
            # Find most recent initiation day distance
            zt_days = np.where(w_zt[:, j])[0]
            by_days = np.where(w_by[:, j])[0]
            all_days = np.union1d(zt_days, by_days)
            last_k = int(all_days[-1])  # 0..16 -> dist = 20 - last_k (in 4..20)
            init_dist = 20 - last_k
            init_t = t - init_dist
            is_zt_only = bool(has_zt[j] and not has_by[j])
            is_by_only = bool(has_by[j] and not has_zt[j])
            is_both = bool(has_zt[j] and has_by[j])

            # High-point trigger on T
            trig_hi = round_fen(h_m1[j] + 0.01)
            o_t = O[t, j]
            h_t = H[t, j]
            l_t = L[t, j]
            c_t = C[t, j]
            lu_t = lim_up[t, j]
            ld_t = lim_dn[t, j]

            buy_hi = max(o_t, trig_hi)
            # Skip conditions: open > trigger*1.01, open at limit-down, buy_price near limit-up
            skip_hi = (
                (o_t > trig_hi * 1.01)
                or (o_t <= ld_t + 1e-4)
                or (buy_hi >= lu_t - 0.01)
                or (buy_hi >= c_m1[j] * 1.095)
            )
            trig_hit = (not skip_hi) and (h_t >= trig_hi)

            # Close-confirmed rebound (buy at T close if C[t] > H[t-1] and not limit-up)
            close_hit = (c_t > h_m1[j]) and (c_t < lu_t - 1e-4) and (o_t > ld_t + 1e-4)

            # Find exit prices for T+1..T+5 (delay if suspended or limit-down)
            def get_exit(horizon: int, use_open: bool = False):
                et = t + horizon
                while et < n_dates:
                    px = O[et, j] if use_open else C[et, j]
                    if np.isfinite(px) and px > 0:
                        # Check not limit-down
                        if px > lim_dn[et, j] + 1e-4:
                            return et, px
                    et += 1
                return -1, np.nan

            et1, ex1_c = get_exit(1, False)
            et1_o, ex1_o = get_exit(1, True)
            et2, ex2_c = get_exit(2, False)
            et3, ex3_c = get_exit(3, False)

            # Net return for high-point trigger -> T+1 close (6bp round-trip base cost)
            ret1_hi = (ex1_c * (1.0 - 0.0003)) / (buy_hi * (1.0 + 0.0003)) - 1.0 if (trig_hit and et1 > 0) else np.nan
            ret2_hi = (ex2_c * (1.0 - 0.0003)) / (buy_hi * (1.0 + 0.0003)) - 1.0 if (trig_hit and et2 > 0) else np.nan
            ret3_hi = (ex3_c * (1.0 - 0.0003)) / (buy_hi * (1.0 + 0.0003)) - 1.0 if (trig_hit and et3 > 0) else np.nan
            # Close-confirmed T close -> T+1 / T+2 close
            ret1_cc = (ex1_c * (1.0 - 0.0003)) / (c_t * (1.0 + 0.0003)) - 1.0 if (close_hit and et1 > 0) else np.nan

            # Causal features (all <= T-1)
            two_up_cum = c_m2[j] / c_m4[j] - 1.0
            pb_ratio = (c_m2[j] - c_m1[j]) / max(c_m2[j] - c_m4[j], 1e-6)
            amt_ratio_prev = a_m1[j] / max(a_m2[j], 1.0)
            amt_ratio_ma20 = a_m1[j] / max(amt_ma20_prev[t, j], 1.0)
            amt_ratio_ma5 = a_m1[j] / max(amt_ma5_prev[t, j], 1.0)
            trig_dist_pct = trig_hi / c_m1[j] - 1.0
            # Pullback candle shape on T-1
            pb_body = (o_m1[j] - c_m1[j]) / c_m2[j]
            pb_lower_shad = (c_m1[j] - l_m1[j]) / max(h_m1[j] - l_m1[j], 1e-6)
            pb_upper_shad = (h_m1[j] - o_m1[j]) / max(h_m1[j] - l_m1[j], 1e-6)
            # Position in 60d / 20d range as of T-1
            rng60_m1 = hi60_prev[t, j] - lo60_prev[t, j]
            pos60 = (c_m1[j] - lo60_prev[t, j]) / rng60_m1 if rng60_m1 > 1e-6 else np.nan
            rng20_m1 = hi20_prev[t, j] - lo20_prev[t, j]
            pos20 = (c_m1[j] - lo20_prev[t, j]) / rng20_m1 if rng20_m1 > 1e-6 else np.nan
            # Moving average trend & bias as of T-1
            bias_ma5 = c_m1[j] / ma5_prev[t, j] - 1.0
            bias_ma10 = c_m1[j] / ma10_prev[t, j] - 1.0
            bias_ma20 = c_m1[j] / ma20_prev[t, j] - 1.0
            bias_ma60 = c_m1[j] / ma60_prev[t, j] - 1.0
            ma_bull = float((ma5_prev[t, j] > ma10_prev[t, j]) and (ma10_prev[t, j] > ma20_prev[t, j]))
            # Gain since initiation day close
            ret_since_init = c_m1[j] / C[init_t, j] - 1.0 if np.isfinite(C[init_t, j]) else np.nan
            # Number of limit-ups in past 20 days
            zt_cnt20 = int(np.sum(is_zt[t - 20:t, j]))
            # Volume expansion on T-3..T-2 vs MA20
            up2_amt_ratio = 0.5 * (A[t - 3, j] + A[t - 2, j]) / max(amt_ma20_prev[t, j], 1.0)
            # Relative strength vs index over 20d
            stock_ret20 = c_m1[j] / C[t - 21, j] - 1.0 if np.isfinite(C[t - 21, j]) else np.nan
            rs20 = stock_ret20 - idx_ret20[t - 1]
            # Volatility
            vol20 = ret_std20_prev[t, j]
            # T-day intraday strength (only known at T close, for exit/analysis)
            t_close_above_trig = float(c_t >= trig_hi)
            t_ret = (c_t - c_m1[j]) / c_m1[j]
            t_zt = float(is_zt[t, j])

            rows.append({
                "t": t,
                "j": j,
                "date": int(dates[t]),
                "year": int(dates[t]) // 10000,
                "code": str(codes[j]),
                "name": str(names[j]),
                "c_m1": float(c_m1[j]),
                "amt_m1": float(a_m1[j]),
                "amt_m1_yi": float(a_m1[j] / 1e8),
                "amt_ma20_yi": float(amt_ma20_prev[t, j] / 1e8),
                "init_type": 1 if is_zt_only else (2 if is_by_only else 3),
                "init_dist": init_dist,
                "zt_cnt20": zt_cnt20,
                "ret_since_init": ret_since_init,
                "two_up_cum": two_up_cum,
                "r_m3": float(r_m3[j]),
                "r_m2": float(r_m2[j]),
                "r_m1": float(r_m1[j]),
                "pb_ratio": pb_ratio,
                "pb_body": pb_body,
                "pb_lower_shad": pb_lower_shad,
                "pb_upper_shad": pb_upper_shad,
                "amt_ratio_prev": amt_ratio_prev,
                "amt_ratio_ma20": amt_ratio_ma20,
                "amt_ratio_ma5": amt_ratio_ma5,
                "up2_amt_ratio": up2_amt_ratio,
                "trig_hi": float(trig_hi),
                "trig_dist_pct": trig_dist_pct,
                "pos60": pos60,
                "pos20": pos20,
                "bias_ma5": bias_ma5,
                "bias_ma10": bias_ma10,
                "bias_ma20": bias_ma20,
                "bias_ma60": bias_ma60,
                "ma_bull": ma_bull,
                "rs20": rs20,
                "vol20": vol20,
                # Market regime (causal, as of T-1)
                "mkt_up_m1": float(mkt_up_ratio[t - 1]),
                "mkt_med_m1": float(mkt_med_ret[t - 1]),
                "mkt_med5_m1": float(mkt_med5[t - 1]),
                "mkt_up5_m1": float(mkt_up5[t - 1]),
                "mkt_zt_m1": int(mkt_zt_cnt[t - 1]),
                "mkt_dt_m1": int(mkt_dt_cnt[t - 1]),
                "idx_above_ma5": float(idx_C[t - 1] > idx_ma5[t - 1]),
                "idx_above_ma10": float(idx_C[t - 1] > idx_ma10[t - 1]),
                "idx_above_ma20": float(idx_C[t - 1] > idx_ma20[t - 1]),
                "idx_above_ma60": float(idx_C[t - 1] > idx_ma60[t - 1]),
                "idx_ret5_m1": float(idx_ret5[t - 1]),
                "idx_ret20_m1": float(idx_ret20[t - 1]),
                # Execution & outcomes
                "buy_hi": float(buy_hi),
                "trig_hit": bool(trig_hit),
                "skip_hi": bool(skip_hi),
                "close_hit": bool(close_hit),
                "c_t": float(c_t),
                "t_ret": float(t_ret),
                "t_zt": t_zt,
                "t_close_above_trig": t_close_above_trig,
                "et1": et1,
                "ex1_c": float(ex1_c) if np.isfinite(ex1_c) else np.nan,
                "ex1_o": float(ex1_o) if np.isfinite(ex1_o) else np.nan,
                "et2": et2,
                "ex2_c": float(ex2_c) if np.isfinite(ex2_c) else np.nan,
                "et3": et3,
                "ex3_c": float(ex3_c) if np.isfinite(ex3_c) else np.nan,
                "ret1_hi": ret1_hi,
                "ret2_hi": ret2_hi,
                "ret3_hi": ret3_hi,
                "ret1_cc": ret1_cc,
            })

    df = pd.DataFrame(rows)
    print(f"Extracted {len(df)} total candidates ({df['trig_hit'].sum()} triggered) in {time.time()-t0:.2f}s")
    ctx = {
        "dates": dates,
        "O": O, "H": H, "L": L, "C": C, "A": A,
        "lim_up": lim_up, "lim_dn": lim_dn, "is_zt": is_zt, "is_dt": is_dt,
        "idx_C": idx_C,
    }
    return df, ctx


def simulate_portfolio(
    df_cand: pd.DataFrame,
    ctx: dict[str, np.ndarray],
    start_date: int,
    end_date: int,
    rank_col: str = "amt_m1",
    rank_ascending: bool = False,
    max_daily: int = 2,
    max_pos: int = 5,
    extra_cost_rt: float = 0.0,
    base_fee_side: float = 0.0003,
    init_cash: float = 100000.0,
    target_alloc: float = 20000.0,
    exit_mode: str = "T1_close",
    entry_mode: str = "intraday_hi",
    backfill_on_miss: bool = False,
) -> dict:
    """
    Fixed-position daily mark-to-market portfolio backtest matching the HTML report protocol.
    Supports:
      - entry_mode: 'intraday_hi' (pre-select before T trigger) or 'close_confirm' (buy at T close)
      - exit_mode: 'T1_close', 'T2_close', 'T3_close', 'adaptive_T1_T2', 'adaptive_trail'
    """
    dates = ctx["dates"]
    C = ctx["C"]
    H = ctx["H"]
    L = ctx["L"]
    O = ctx["O"]
    lim_dn = ctx["lim_dn"]
    is_zt = ctx["is_zt"]

    t_start = int(np.searchsorted(dates, start_date))
    t_end = int(np.searchsorted(dates, end_date, side="right")) - 1

    # Group candidates by day index t
    sub = df_cand[(df_cand["date"] >= start_date) & (df_cand["date"] <= end_date)]
    by_day = {int(t): grp for t, grp in sub.groupby("t")}

    fee_buy = base_fee_side + extra_cost_rt * 0.5
    fee_sell = base_fee_side + extra_cost_rt * 0.5

    cash = init_cash
    positions: list[dict] = []  # each: {j, code, buy_t, buy_date, buy_px, shares, cost_cash, hold_days, max_c, trig_hi, t_zt}
    trades: list[dict] = []
    equity_curve = []

    for t in range(t_start, t_end + 1):
        # 1) Pre-market: count open positions (slots reserved before market open)
        open_slots_pre = max_pos - len(positions)
        held_js = {p["j"] for p in positions}

        # 2) Intraday / T-day entries
        if t in by_day and open_slots_pre > 0:
            day_cands = by_day[t]
            day_cands = day_cands[~day_cands["j"].isin(held_js)]
            if len(day_cands) > 0:
                if entry_mode == "close_confirm":
                    day_cands = day_cands[day_cands["close_hit"]]
                day_cands = day_cands.sort_values(rank_col, ascending=rank_ascending)
                slots_today = min(max_daily, open_slots_pre)
                if not backfill_on_miss and entry_mode == "intraday_hi":
                    selected = day_cands.head(slots_today)
                else:
                    selected = day_cands

                bought_today = 0
                for _, row in selected.iterrows():
                    if bought_today >= slots_today:
                        break
                    if entry_mode == "intraday_hi":
                        if not row["trig_hit"]:
                            continue
                        bpx = float(row["buy_hi"])
                    else:
                        bpx = float(row["c_t"])
                    # Compute round lots (~20k RMB, capped by cash)
                    budget = min(target_alloc, cash)
                    shares = int(budget / (bpx * (1.0 + fee_buy))) // 100 * 100
                    if shares < 100:
                        continue
                    cost_cash = shares * bpx * (1.0 + fee_buy)
                    if cost_cash > cash + 1e-6:
                        continue
                    cash -= cost_cash
                    positions.append({
                        "j": int(row["j"]),
                        "code": row["code"],
                        "buy_t": t,
                        "buy_date": int(dates[t]),
                        "buy_px": bpx,
                        "shares": shares,
                        "cost_cash": cost_cash,
                        "trig_hi": float(row["trig_hi"]),
                        "t_zt": bool(row["t_zt"]),
                        "t_close_above_trig": bool(row["t_close_above_trig"]),
                        "max_c": float(row["c_t"]),
                    })
                    bought_today += 1

        # 3) Close-of-day exits (only for positions bought BEFORE today, i.e., buy_t < t)
        still_open = []
        for p in positions:
            j = p["j"]
            hold_d = t - p["buy_t"]
            if hold_d <= 0:
                still_open.append(p)
                continue

            c_now = C[t, j]
            can_sell = np.isfinite(c_now) and (c_now > 0) and (c_now > lim_dn[t, j] + 1e-4)
            should_sell = False

            if exit_mode == "T1_close":
                should_sell = hold_d >= 1
            elif exit_mode == "T2_close":
                should_sell = hold_d >= 2
            elif exit_mode == "T3_close":
                should_sell = hold_d >= 3
            elif exit_mode == "adaptive_zt_hold":
                # Sell at T+1 close UNLESS stock is limit-up at T+1 (then hold until not limit-up, max T+3)
                if hold_d >= 3:
                    should_sell = True
                elif hold_d >= 1:
                    should_sell = not bool(is_zt[t, j])
            elif exit_mode == "adaptive_strong_hold":
                # If T+1 closes > buy_px * 1.03 (or ZT), hold to T+2 (or T+3 if still ZT); else exit at T+1 close
                if hold_d >= 3:
                    should_sell = True
                elif hold_d == 2:
                    should_sell = not bool(is_zt[t, j])
                elif hold_d == 1:
                    strong = bool(is_zt[t, j]) or (np.isfinite(c_now) and c_now >= p["buy_px"] * 1.035)
                    should_sell = not strong
            elif exit_mode == "adaptive_t1_open_weak":
                # If T failed to close above trigger (failed breakout) -> exit T+1 close; else if T+1 strong hold to T+2
                if hold_d >= 2:
                    should_sell = True
                elif hold_d == 1:
                    strong = p["t_close_above_trig"] and np.isfinite(c_now) and (c_now >= p["buy_px"] * 1.02)
                    should_sell = not strong

            if should_sell and can_sell:
                proceeds = p["shares"] * c_now * (1.0 - fee_sell)
                cash += proceeds
                net_pnl = proceeds - p["cost_cash"]
                net_ret = proceeds / p["cost_cash"] - 1.0
                trades.append({
                    "code": p["code"],
                    "buy_date": p["buy_date"],
                    "sell_date": int(dates[t]),
                    "buy_px": p["buy_px"],
                    "sell_px": float(c_now),
                    "shares": p["shares"],
                    "hold_d": hold_d,
                    "net_pnl": net_pnl,
                    "net_ret": net_ret,
                })
            else:
                if np.isfinite(c_now):
                    p["max_c"] = max(p["max_c"], float(c_now))
                still_open.append(p)
        positions = still_open

        # 4) Mark-to-market equity
        pos_val = 0.0
        for p in positions:
            j = p["j"]
            px = C[t, j]
            if not np.isfinite(px):
                # carry forward last valid close
                prev_valid = C[:t + 1, j]
                px = prev_valid[np.isfinite(prev_valid)][-1]
            pos_val += p["shares"] * float(px)
        equity_curve.append((int(dates[t]), cash + pos_val, len(positions)))

    eq = np.array([x[1] for x in equity_curve], dtype=np.float64)
    eq_dates = np.array([x[0] for x in equity_curve], dtype=np.int32)
    daily_rets = np.diff(eq) / eq[:-1] if len(eq) > 1 else np.array([0.0])
    tot_ret = (eq[-1] / init_cash - 1.0) * 100.0
    peak = np.maximum.accumulate(eq)
    dd = (peak - eq) / peak
    max_dd = float(np.max(dd) * 100.0)
    n_days = len(eq)
    ann_ret = ((eq[-1] / init_cash) ** (242.0 / max(n_days, 1)) - 1.0) * 100.0
    std_d = float(np.std(daily_rets, ddof=1)) if len(daily_rets) > 1 else 0.0
    sharpe = (float(np.mean(daily_rets)) / std_d * np.sqrt(242.0)) if std_d > 1e-12 else 0.0
    calmar = ann_ret / max_dd if max_dd > 1e-6 else 0.0

    tdf = pd.DataFrame(trades)
    n_trades = len(tdf)
    win_rate = float((tdf["net_ret"] > 0).mean() * 100.0) if n_trades > 0 else 0.0
    avg_ret = float(tdf["net_ret"].mean() * 100.0) if n_trades > 0 else 0.0
    med_ret = float(tdf["net_ret"].median() * 100.0) if n_trades > 0 else 0.0
    big_win = float((tdf["net_ret"] >= 0.05).mean() * 100.0) if n_trades > 0 else 0.0
    pf = float(tdf.loc[tdf["net_pnl"] > 0, "net_pnl"].sum() / max(-tdf.loc[tdf["net_pnl"] < 0, "net_pnl"].sum(), 1e-6)) if n_trades > 0 else 0.0

    return {
        "n_trades": n_trades,
        "unclosed": len(positions),
        "tot_ret": tot_ret,
        "ann_ret": ann_ret,
        "max_dd": max_dd,
        "sharpe": sharpe,
        "calmar": calmar,
        "win_rate": win_rate,
        "avg_ret": avg_ret,
        "med_ret": med_ret,
        "big_win": big_win,
        "pf": pf,
        "eq_dates": eq_dates,
        "eq": eq,
        "trades": tdf,
    }


if __name__ == "__main__":
    df, ctx = build_events(end_date=20261118)
    trig = df[df["trig_hit"] & df["ret1_hi"].notna()]
    print("\n=== Event Stats by Year (Baseline Prototype: High-point trigger, T+1 close) ===")
    for yr in [2022, 2023, 2024, 2025, 2026]:
        sub = trig[trig["year"] == yr]
        r = sub["ret1_hi"] * 100.0
        print(f"  {yr}: n={len(sub):4d}  mean={r.mean():+.2f}%  med={r.median():+.2f}%  win={(r>0).mean()*100:.1f}%  big5={(r>=5).mean()*100:.2f}%")

    print("\n=== Portfolio Baseline Check (vs HTML report) ===")
    for label, s, e in [("2022-23 (Pre-IS)", 20220101, 20231231), ("2024-25 (IS)", 20240101, 20251231), ("2026 (OOS)", 20260101, 20261118)]:
        for ec in [0.0, 0.003]:
            res = simulate_portfolio(df, ctx, s, e, extra_cost_rt=ec)
            print(f"  {label:16s} +{ec*100:.1f}%: trades={res['n_trades']:3d} ret={res['tot_ret']:+6.2f}% ann={res['ann_ret']:+6.2f}% dd={res['max_dd']:5.2f}% sharpe={res['sharpe']:+5.2f} win={res['win_rate']:4.1f}%")
