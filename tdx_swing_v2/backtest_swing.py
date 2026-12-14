"""
Full A-Share Portfolio Backtest & Systematic Comparison for the 4-Pillar Swing Strategy.

Strict A-share realism:
  - T+1 (cannot sell on buy day)
  - No buying suspended / ST / limit-up stocks
  - No selling suspended / limit-down stocks (delayed until tradable)
  - Round-trip transaction cost = 0.25% (0.10% buy + 0.15% sell incl. stamp duty & slippage)
  - Supports BOTH entry modes:
      * 'next_open': signal at day t close -> buy at day t+1 open (strictly causal)
      * 'close':     signal at day t 14:50 -> buy at day t close
  - Equal-weight slots (default max_pos=5, 20% per slot)
  - Clean IS (2022-01..2024-12) vs OOS (2025-01..2026-11) reporting + yearly breakdown
"""

import json
import os
import numpy as np

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
PREV_DIR = os.path.join(os.path.dirname(CUR_DIR), "tdx_swing_strategy")


def rolling_mean(arr: np.ndarray, w: int) -> np.ndarray:
    T, N = arr.shape
    valid = np.isfinite(arr).astype(np.float64)
    vals = np.where(np.isfinite(arr), arr, 0.0).astype(np.float64)
    cs_v = np.vstack([np.zeros((1, N)), np.cumsum(vals, axis=0)])
    cs_c = np.vstack([np.zeros((1, N)), np.cumsum(valid, axis=0)])
    out = np.full((T, N), np.nan, dtype=np.float32)
    s_v = cs_v[w:] - cs_v[:-w]
    s_c = cs_c[w:] - cs_c[:-w]
    with np.errstate(invalid="ignore", divide="ignore"):
        out[w - 1 :] = np.where(s_c == w, s_v / s_c, np.nan).astype(np.float32)
    return out


def rolling_sum(arr: np.ndarray, w: int) -> np.ndarray:
    T, N = arr.shape
    vals = np.where(np.isfinite(arr), arr, 0.0).astype(np.float64)
    cs = np.vstack([np.zeros((1, N)), np.cumsum(vals, axis=0)])
    out = np.full((T, N), np.nan, dtype=np.float32)
    out[w - 1 :] = (cs[w:] - cs[:-w]).astype(np.float32)
    return out


def rolling_max(arr: np.ndarray, w: int) -> np.ndarray:
    safe = np.where(np.isfinite(arr), arr, -1e30)
    cur = safe.copy()
    for k in range(1, w):
        shifted = np.full_like(safe, -1e30)
        shifted[k:] = safe[:-k]
        cur = np.maximum(cur, shifted)
    cur[: w - 1] = np.nan
    cur[cur < -1e29] = np.nan
    return cur


def rolling_min(arr: np.ndarray, w: int) -> np.ndarray:
    safe = np.where(np.isfinite(arr), arr, 1e30)
    cur = safe.copy()
    for k in range(1, w):
        shifted = np.full_like(safe, 1e30)
        shifted[k:] = safe[:-k]
        cur = np.minimum(cur, shifted)
    cur[: w - 1] = np.nan
    cur[cur > 1e29] = np.nan
    return cur


def rolling_any(mask: np.ndarray, w: int) -> np.ndarray:
    return rolling_sum(mask.astype(np.float32), w) >= 0.5


def shift(arr: np.ndarray, k: int, fill=np.nan) -> np.ndarray:
    out = np.full_like(arr, fill)
    if k > 0:
        out[k:] = arr[:-k]
    elif k < 0:
        out[:k] = arr[-k:]
    else:
        out[:] = arr
    return out


def load_data():
    z = np.load(os.path.join(PREV_DIR, "tdx_cache.npz"))
    b = np.load(os.path.join(CUR_DIR, "block_cache.npz"))
    with open(os.path.join(PREV_DIR, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(CUR_DIR, "block_meta.json"), "r", encoding="utf-8") as f:
        bmeta = json.load(f)
    return z, b, meta, bmeta


def precompute_features(z, b):
    O = z["adj_open"]
    H = z["adj_high"]
    L = z["adj_low"]
    C = z["adj_close"]
    V = z["volume"].astype(np.float32)
    A = z["amount"].astype(np.float32)
    is_lu = z["is_limit_up"].astype(bool)
    is_ld = z["is_limit_down"].astype(bool)
    is_st = z["is_st"].astype(bool)
    T, N = C.shape
    eps = 1e-8

    valid_days = np.cumsum(np.isfinite(C).astype(np.int32), axis=0)
    amt_ma20 = rolling_mean(A, 20)
    ret1 = C / np.maximum(shift(C, 1), eps) - 1.0
    ret60 = C / np.maximum(shift(C, 60), eps) - 1.0

    ma5 = rolling_mean(C, 5)
    ma10 = rolling_mean(C, 10)
    ma20 = rolling_mean(C, 20)
    ma60 = rolling_mean(C, 60)
    vol_ma5 = rolling_mean(V, 5)
    vol_ma20 = rolling_mean(V, 20)
    vol_ratio = V / np.maximum(vol_ma20, eps)

    # Market regime (CSI 1000 & Equal-Weight All-A breadth)
    idx_1000 = z["idx_sh000852"]
    idx_1000_ma20 = np.full(T, np.nan, dtype=np.float32)
    for t in range(19, T):
        idx_1000_ma20[t] = np.nanmean(idx_1000[t - 19 : t + 1])
    # Market breadth: fraction of liquid stocks above their MA20
    mkt_breadth20 = np.nanmean((C > ma20).astype(np.float32), axis=1)
    # Market regime ON when CSI1000 >= MA20*0.985 OR breadth >= 0.35 (avoids systemic crash)
    mkt_ok = (idx_1000 >= idx_1000_ma20 * 0.985) | (mkt_breadth20 >= 0.35)

    # --- Pillar 3: Strict Bullish MA Alignment ---
    ma_bull_3 = (
        (ma5 > ma10) & (ma10 > ma20) & (C > ma5)
        & (ma10 >= shift(ma10, 1)) & (ma20 >= shift(ma20, 1))
    )
    tier1_strict4 = ma_bull_3 & (ma20 > ma60)
    tier2a_c_gt60 = ma_bull_3 & (ma20 <= ma60) & (C > ma60)
    tier2b_c_le60 = ma_bull_3 & (C <= ma60)
    tier_1_2a = ma_bull_3 & (C > ma60)

    # --- Pillar 1: Observable Main-Force Behavior ---
    close_loc = (C - L) / np.maximum(H - L, eps)
    # Ignition bar in [t-22, t-3]: strong bullish volume surge
    ign_bar = (ret1 >= 0.045) & (C > O) & (vol_ratio >= 1.8) & (close_loc >= 0.60)
    mf_ign = rolling_any(shift(ign_bar.astype(np.float32), 3, 0.0) > 0.5, 20)

    # Up-day vs down-day amount ratio over 20d
    up_amt20 = rolling_sum(np.where(ret1 > 0, A, 0.0), 20)
    dn_amt20 = rolling_sum(np.where(ret1 < 0, A, 0.0), 20)
    up_dn_ratio = up_amt20 / np.maximum(dn_amt20, eps)

    # No heavy distribution bar in past 10 days
    upper_sh = (H - np.maximum(O, C)) / np.maximum(shift(C, 1), eps)
    dist_bar = (vol_ratio >= 2.2) & ((ret1 <= -0.035) | ((upper_sh >= 0.045) & (C < O)))
    mf_no_dist = ~rolling_any(dist_bar, 10)

    # Not late-stage climax
    not_climax = (ret60 >= -0.05) & (ret60 <= 0.45)

    mf_core = mf_ign & mf_no_dist & not_climax

    # --- Pillar 2: Sufficient Consolidation / Pullback Digestion ---
    min_vol5_prev = shift(rolling_min(V, 5), 1)
    con_dry = min_vol5_prev <= 0.65 * vol_ma20

    bias20 = C / np.maximum(ma20, eps) - 1.0
    bias5 = C / np.maximum(ma5, eps) - 1.0
    con_low_bias = (bias20 >= 0.0) & (bias20 <= 0.09) & (bias5 <= 0.04)

    prev5_h = shift(rolling_max(H, 5), 1)
    prev5_l = shift(rolling_min(L, 5), 1)
    prev5_rng = prev5_h / np.maximum(prev5_l, eps) - 1.0
    con_tight = prev5_rng <= 0.11

    # Mode A: Mild turnaround bar after dry-up
    con_turn = (C > O) & (ret1 >= 0.005) & (ret1 <= 0.065) & (V > shift(V, 1)) & (vol_ratio <= 2.5)
    # Mode B: Quiet dip / low-volume pullback near MA5
    con_dip = (bias5 >= -0.01) & (bias5 <= 0.025) & (vol_ratio <= 0.85) & (ret1 >= -0.02) & (ret1 <= 0.03)
    # Mode C: Union of Mode A & Mode B (either quiet dip or mild turnaround)
    con_either = con_turn | con_dip

    con_base = con_dry & con_low_bias & con_tight

    # --- Pillar 4: Sector & Theme Capital Inflow ---
    ind_sc = b["s_ind_score"]
    gn_sc = b["s_gn_best_score"]
    ind_bull = b["s_ind_ma_bull"] == 1.0
    gn_bull = b["s_gn_best_ma_bull"] == 1.0
    ind_ar = b["s_ind_amt_ratio"]
    gn_ar = b["s_gn_best_amt_ratio"]

    flow_inflow = ((ind_sc > 0.20) | (gn_sc > 0.30)) & (ind_sc > -0.20)
    flow_strong = ((ind_sc > 0.25) & ind_bull) | ((gn_sc > 0.35) & gn_bull & (ind_sc > -0.10))
    flow_dual = (ind_sc > 0.15) & (gn_sc > 0.25) & (ind_bull | gn_bull)
    flow_outflow = (ind_sc < -0.15) & (np.nan_to_num(gn_sc, -1.0) < 0.0)

    # Universe eligibility (on signal day t)
    universe = (
        np.isfinite(C) & np.isfinite(O) & (V > 0)
        & (~is_st) & (~is_lu) & (~is_ld)
        & (valid_days >= 120) & (amt_ma20 >= 5e7)
    )

    # Composite Ranking Score (for picking top-K stocks when multiple signals occur)
    # Higher = stronger sector/theme inflow + tighter consolidation + healthier up/down vol + lower 60d gain
    rank_flow = np.nan_to_num(np.maximum(np.nan_to_num(ind_sc, -1.0), np.nan_to_num(gn_sc, -1.0)), 0.0)
    rank_tight = np.clip((0.12 - np.nan_to_num(prev5_rng, 0.12)) / 0.06, -1.0, 2.0)
    rank_updn = np.clip((np.nan_to_num(up_dn_ratio, 1.0) - 1.0) / 1.0, -1.0, 2.0)
    rank_pos = np.clip((0.30 - np.nan_to_num(ret60, 0.30)) / 0.30, -1.0, 1.5)
    rank_score = (0.40 * rank_flow + 0.25 * rank_tight + 0.20 * rank_updn + 0.15 * rank_pos).astype(np.float32)

    return {
        "O": O, "H": H, "L": L, "C": C, "V": V, "A": A,
        "is_lu": is_lu, "is_ld": is_ld, "is_st": is_st,
        "ma5": ma5, "ma10": ma10, "ma20": ma20, "ma60": ma60,
        "ret1": ret1, "ret60": ret60, "prev5_rng": prev5_rng,
        "mkt_ok": mkt_ok, "mkt_breadth20": mkt_breadth20,
        "universe": universe,
        "ma_bull_3": ma_bull_3,
        "tier1_strict4": tier1_strict4,
        "tier2a_c_gt60": tier2a_c_gt60,
        "tier2b_c_le60": tier2b_c_le60,
        "tier_1_2a": tier_1_2a,
        "mf_core": mf_core,
        "con_base": con_base,
        "con_turn": con_turn,
        "con_dip": con_dip,
        "con_either": con_either,
        "flow_inflow": flow_inflow,
        "flow_strong": flow_strong,
        "flow_dual": flow_dual,
        "flow_outflow": flow_outflow,
        "rank_score": rank_score,
        "ind_sc": ind_sc,
        "gn_sc": gn_sc,
    }


def run_backtest(
    dates: np.ndarray,
    feat: dict,
    signal_mask: np.ndarray,
    start_date: int,
    end_date: int,
    entry_mode: str = "next_open",  # 'next_open' or 'close'
    max_pos: int = 5,
    stop_loss: float = -0.07,       # hard stop-loss from entry
    trail_trigger: float = 0.12,    # activate trailing stop after +12% peak
    trail_dd: float = 0.06,         # trail 6% from peak
    ma_exit: str = "ma10",          # 'ma10', 'ma20', 'ma5_10', 'none'
    max_hold: int = 20,             # max holding trading days
    use_mkt_filter: bool = True,
    buy_cost: float = 0.0010,
    sell_cost: float = 0.0015,
    return_details: bool = False,
):
    O = feat["O"]
    H = feat["H"]
    L = feat["L"]
    C = feat["C"]
    V = feat["V"]
    is_lu = feat["is_lu"]
    is_ld = feat["is_ld"]
    ma5 = feat["ma5"]
    ma10 = feat["ma10"]
    ma20 = feat["ma20"]
    mkt_ok = feat["mkt_ok"]
    rank_score = feat["rank_score"]

    t_start = int(np.searchsorted(dates, start_date))
    t_end = int(np.searchsorted(dates, end_date, side="right")) - 1

    cash = 1.0
    # positions: list of dicts {idx, shares, entry_price, entry_t, peak_price, pending_sell}
    positions = []
    trades = []
    nav_list = []
    nav_dates = []
    pending_buys = []  # for next_open mode: list of stock idx queued from t-1

    for t in range(t_start, t_end + 1):
        # ---------------------------------------------------------------------
        # 1. Execute OPEN-of-day actions (for 'next_open' mode: sells queued or buys queued)
        # ---------------------------------------------------------------------
        if entry_mode == "next_open":
            # Execute pending sells at today's open (if not suspended / not limit-down)
            still_held = []
            for p in positions:
                i = p["idx"]
                if p["pending_sell"] and t > p["entry_t"]:
                    px = O[t, i]
                    tradable = np.isfinite(px) and (V[t, i] > 0) and (not is_ld[t, i])
                    if tradable:
                        proceeds = p["shares"] * px * (1.0 - sell_cost)
                        cash += proceeds
                        ret = (px * (1.0 - sell_cost)) / (p["entry_price"] * (1.0 + buy_cost)) - 1.0
                        trades.append({
                            "idx": i, "entry_t": p["entry_t"], "exit_t": t,
                            "entry_date": int(dates[p["entry_t"]]), "exit_date": int(dates[t]),
                            "entry_price": float(p["entry_price"]), "exit_price": float(px),
                            "ret": float(ret), "hold_days": t - p["entry_t"],
                            "reason": p["sell_reason"],
                        })
                        continue
                still_held.append(p)
            positions = still_held

            # Execute pending buys at today's open
            if pending_buys and len(positions) < max_pos:
                held_set = {p["idx"] for p in positions}
                # Compute current equity for slot sizing
                eq_now = cash + sum(
                    p["shares"] * (O[t, p["idx"]] if np.isfinite(O[t, p["idx"]]) else p["last_price"])
                    for p in positions
                )
                slot_val = eq_now / max_pos
                for i in pending_buys:
                    if len(positions) >= max_pos:
                        break
                    if i in held_set:
                        continue
                    px = O[t, i]
                    prev_c = C[t - 1, i] if t > 0 else np.nan
                    # Cannot buy if suspended, NaN, or opening near limit-up (>= +9.5%)
                    if (not np.isfinite(px)) or (V[t, i] <= 0) or (not np.isfinite(prev_c)):
                        continue
                    if (px / prev_c - 1.0) >= 0.095 or (is_lu[t, i] and O[t, i] >= H[t, i] * 0.999):
                        continue
                    alloc = min(cash, slot_val)
                    if alloc < eq_now * 0.05:
                        break
                    shares = alloc / (px * (1.0 + buy_cost))
                    cash -= alloc
                    positions.append({
                        "idx": i, "shares": shares, "entry_price": float(px),
                        "entry_t": t, "peak_price": float(px), "last_price": float(px),
                        "pending_sell": False, "sell_reason": "",
                    })
                    held_set.add(i)
            pending_buys = []

        # ---------------------------------------------------------------------
        # 2. End-of-day mark-to-market & exit checks
        # ---------------------------------------------------------------------
        still_held = []
        for p in positions:
            i = p["idx"]
            c_px = C[t, i]
            h_px = H[t, i]
            if np.isfinite(c_px) and V[t, i] > 0:
                p["last_price"] = float(c_px)
                if np.isfinite(h_px):
                    p["peak_price"] = max(p["peak_price"], float(h_px))
                else:
                    p["peak_price"] = max(p["peak_price"], float(c_px))

            # T+1 check: can only trigger exit after entry day
            if t > p["entry_t"] and np.isfinite(c_px) and V[t, i] > 0:
                cur_ret = c_px / p["entry_price"] - 1.0
                peak_ret = p["peak_price"] / p["entry_price"] - 1.0
                dd_from_peak = 1.0 - c_px / p["peak_price"]
                hold_d = t - p["entry_t"]

                reason = ""
                if cur_ret <= stop_loss:
                    reason = "stop_loss"
                elif peak_ret >= trail_trigger and dd_from_peak >= trail_dd:
                    reason = "trail_stop"
                elif ma_exit == "ma10" and np.isfinite(ma10[t, i]) and c_px < ma10[t, i]:
                    reason = "below_ma10"
                elif ma_exit == "ma20" and np.isfinite(ma20[t, i]) and c_px < ma20[t, i]:
                    reason = "below_ma20"
                elif ma_exit == "ma5_10" and np.isfinite(ma5[t, i]) and np.isfinite(ma10[t, i]) and (ma5[t, i] < ma10[t, i]):
                    reason = "ma5_cross_ma10"
                elif hold_d >= max_hold:
                    reason = "max_hold"

                if reason:
                    if entry_mode == "close":
                        # Execute sell at today's close if not limit-down
                        if not is_ld[t, i]:
                            proceeds = p["shares"] * c_px * (1.0 - sell_cost)
                            cash += proceeds
                            ret = (c_px * (1.0 - sell_cost)) / (p["entry_price"] * (1.0 + buy_cost)) - 1.0
                            trades.append({
                                "idx": i, "entry_t": p["entry_t"], "exit_t": t,
                                "entry_date": int(dates[p["entry_t"]]), "exit_date": int(dates[t]),
                                "entry_price": float(p["entry_price"]), "exit_price": float(c_px),
                                "ret": float(ret), "hold_days": hold_d, "reason": reason,
                            })
                            continue
                    else:
                        # Queue sell for tomorrow's open
                        p["pending_sell"] = True
                        p["sell_reason"] = reason
            still_held.append(p)
        positions = still_held

        # ---------------------------------------------------------------------
        # 3. Generate new buy candidates at day t close
        # ---------------------------------------------------------------------
        allow_buy = (not use_mkt_filter) or bool(mkt_ok[t])
        if allow_buy:
            cands = np.where(signal_mask[t])[0]
            if len(cands) > 0:
                scores = rank_score[t, cands]
                order = np.argsort(scores)[::-1]
                ranked_cands = [int(cands[k]) for k in order]

                if entry_mode == "close":
                    held_set = {p["idx"] for p in positions}
                    eq_now = cash + sum(p["shares"] * p["last_price"] for p in positions)
                    slot_val = eq_now / max_pos
                    for i in ranked_cands:
                        if len(positions) >= max_pos:
                            break
                        if i in held_set:
                            continue
                        px = C[t, i]
                        if (not np.isfinite(px)) or (V[t, i] <= 0) or is_lu[t, i]:
                            continue
                        alloc = min(cash, slot_val)
                        if alloc < eq_now * 0.05:
                            break
                        shares = alloc / (px * (1.0 + buy_cost))
                        cash -= alloc
                        positions.append({
                            "idx": i, "shares": shares, "entry_price": float(px),
                            "entry_t": t, "peak_price": float(px), "last_price": float(px),
                            "pending_sell": False, "sell_reason": "",
                        })
                        held_set.add(i)
                else:
                    pending_buys = ranked_cands[: max_pos * 2]

        # Record end-of-day NAV
        nav = cash + sum(p["shares"] * p["last_price"] for p in positions)
        nav_list.append(float(nav))
        nav_dates.append(int(dates[t]))

    # Compute performance metrics
    nav_arr = np.array(nav_list, dtype=np.float64)
    daily_ret = np.zeros_like(nav_arr)
    daily_ret[1:] = nav_arr[1:] / nav_arr[:-1] - 1.0
    n_days = len(nav_arr)
    tot_ret = nav_arr[-1] / nav_arr[0] - 1.0
    cagr = (nav_arr[-1] / nav_arr[0]) ** (242.0 / max(n_days, 1)) - 1.0
    vol = np.std(daily_ret) * np.sqrt(242.0)
    sharpe = (np.mean(daily_ret) * 242.0) / max(vol, 1e-8)
    peak = np.maximum.accumulate(nav_arr)
    dd = nav_arr / peak - 1.0
    max_dd = float(np.min(dd))
    calmar = cagr / max(abs(max_dd), 1e-8)

    n_trades = len(trades)
    if n_trades > 0:
        t_rets = np.array([tr["ret"] for tr in trades])
        win_rate = float(np.mean(t_rets > 0))
        avg_ret = float(np.mean(t_rets))
        pos = np.sum(t_rets[t_rets > 0])
        neg = -np.sum(t_rets[t_rets < 0])
        pf = float(pos / max(neg, 1e-8))
        avg_hold = float(np.mean([tr["hold_days"] for tr in trades]))
    else:
        win_rate = avg_ret = pf = avg_hold = 0.0

    res = {
        "tot_ret": tot_ret, "cagr": cagr, "sharpe": sharpe, "max_dd": max_dd,
        "calmar": calmar, "n_trades": n_trades, "win_rate": win_rate,
        "avg_ret": avg_ret, "pf": pf, "avg_hold": avg_hold,
    }
    if return_details:
        res["nav"] = nav_arr
        res["dates"] = np.array(nav_dates)
        res["trades"] = trades
    return res


def fmt_row(label: str, r_is: dict, r_oos: dict):
    print(
        f"{label:38s} | "
        f"IS: CAGR={r_is['cagr']*100:+6.1f}% Sh={r_is['sharpe']:+5.2f} DD={r_is['max_dd']*100:+6.1f}% "
        f"WR={r_is['win_rate']*100:4.1f}% PF={r_is['pf']:4.2f} Tr={r_is['n_trades']:3d} || "
        f"OOS: CAGR={r_oos['cagr']*100:+6.1f}% Sh={r_oos['sharpe']:+5.2f} DD={r_oos['max_dd']*100:+6.1f}% "
        f"WR={r_oos['win_rate']*100:4.1f}% PF={r_oos['pf']:4.2f} Tr={r_oos['n_trades']:3d}"
    )


def main():
    print("Loading data & computing features...")
    z, b, meta, bmeta = load_data()
    dates = z["dates"]
    feat = precompute_features(z, b)

    IS_S, IS_E = 20220104, 20241231
    OOS_S, OOS_E = 20250102, 20261130

    # Benchmark: CSI 1000 & CSI 300
    for name, key in [("Benchmark CSI 300", "idx_sh000300"), ("Benchmark CSI 1000", "idx_sh000852")]:
        arr = z[key]
        for sp, s, e in [("IS", IS_S, IS_E), ("OOS", OOS_S, OOS_E)]:
            i0 = int(np.searchsorted(dates, s))
            i1 = int(np.searchsorted(dates, e, side="right")) - 1
            sub = arr[i0 : i1 + 1]
            cagr = (sub[-1] / sub[0]) ** (242.0 / len(sub)) - 1.0
            dd = np.min(sub / np.maximum.accumulate(sub) - 1.0)
            print(f"  {name:20s} [{sp:3s}]: Total={(sub[-1]/sub[0]-1)*100:+6.1f}%, CAGR={cagr*100:+6.1f}%, MaxDD={dd*100:+6.1f}%")

    # Base 4-pillar signals (Mode A: turnaround, Mode B: dip, Mode C: union)
    base_4p_A = feat["universe"] & feat["tier_1_2a"] & feat["mf_core"] & feat["con_base"] & feat["con_turn"] & feat["flow_inflow"]
    base_4p_B = feat["universe"] & feat["tier_1_2a"] & feat["mf_core"] & feat["con_base"] & feat["con_dip"] & feat["flow_inflow"]
    base_4p_C = feat["universe"] & feat["tier_1_2a"] & feat["mf_core"] & feat["con_base"] & feat["con_either"] & feat["flow_inflow"]

    print("\n" + "=" * 145)
    print("EXPERIMENT 1: BUY-POINT MODES & EXIT RULE COMPARISON (Next-Day Open Entry, max_pos=5, MktFilter=ON)")
    print("=" * 145)
    for label, sig, ma_ex, mh in [
        ("Mode A (温和转强) | Exit=MA10, H=20", base_4p_A, "ma10", 20),
        ("Mode A (温和转强) | Exit=MA20, H=25", base_4p_A, "ma20", 25),
        ("Mode B (缩量低吸) | Exit=MA10, H=20", base_4p_B, "ma10", 20),
        ("Mode B (缩量低吸) | Exit=MA20, H=25", base_4p_B, "ma20", 25),
        ("Mode C (A+B联合)  | Exit=MA10, H=20", base_4p_C, "ma10", 20),
        ("Mode C (A+B联合)  | Exit=MA20, H=25", base_4p_C, "ma20", 25),
        ("Mode C (A+B联合)  | Exit=MA5<10, H=25", base_4p_C, "ma5_10", 25),
    ]:
        r_is = run_backtest(dates, feat, sig, IS_S, IS_E, entry_mode="next_open", ma_exit=ma_ex, max_hold=mh)
        r_oos = run_backtest(dates, feat, sig, OOS_S, OOS_E, entry_mode="next_open", ma_exit=ma_ex, max_hold=mh)
        fmt_row(label, r_is, r_oos)

    print("\n" + "=" * 145)
    print("EXPERIMENT 2: MA60 STRATIFICATION (Using Mode C + Exit=MA10, H=20, Next-Day Open)")
    print("=" * 145)
    for label, ma_m in [
        ("Tier 1 Only: 5>10>20>60 (严格四线)", feat["tier1_strict4"]),
        ("Tier 2a Only: 5>10>20,20<=60,C>60", feat["tier2a_c_gt60"]),
        ("Tier 1 + 2a: 5>10>20 & C>MA60 (推荐)", feat["tier_1_2a"]),
        ("Tier 2b Only: 5>10>20 & C<=MA60", feat["tier2b_c_le60"]),
        ("All 3-MA (不看MA60)", feat["ma_bull_3"]),
    ]:
        sig = feat["universe"] & ma_m & feat["mf_core"] & feat["con_base"] & feat["con_either"] & feat["flow_inflow"]
        r_is = run_backtest(dates, feat, sig, IS_S, IS_E, entry_mode="next_open", ma_exit="ma10", max_hold=20)
        r_oos = run_backtest(dates, feat, sig, OOS_S, OOS_E, entry_mode="next_open", ma_exit="ma10", max_hold=20)
        fmt_row(label, r_is, r_oos)

    print("\n" + "=" * 145)
    print("EXPERIMENT 3: SECTOR/THEME CAPITAL INFLOW ABLATION (Mode C, Tier 1+2a, Exit=MA10, Next-Day Open)")
    print("=" * 145)
    for label, fl_m in [
        ("Control: Outflow Sector/Theme (流出)", feat["flow_outflow"]),
        ("Ablation: No Sector Filter (不限板块)", np.ones_like(feat["flow_inflow"])),
        ("Inflow Standard (行业或题材流入)", feat["flow_inflow"]),
        ("Inflow Strong (流入+板块多头)", feat["flow_strong"]),
        ("Inflow Dual (行业+题材双共振)", feat["flow_dual"]),
    ]:
        sig = feat["universe"] & feat["tier_1_2a"] & feat["mf_core"] & feat["con_base"] & feat["con_either"] & fl_m
        r_is = run_backtest(dates, feat, sig, IS_S, IS_E, entry_mode="next_open", ma_exit="ma10", max_hold=20)
        r_oos = run_backtest(dates, feat, sig, OOS_S, OOS_E, entry_mode="next_open", ma_exit="ma10", max_hold=20)
        fmt_row(label, r_is, r_oos)

    print("\n" + "=" * 145)
    print("EXPERIMENT 4: ENTRY MODE (Next-Open vs 14:50 Close) & MARKET REGIME FILTER")
    print("=" * 145)
    for label, sig, em, mf in [
        ("Mode C StrongFlow | NextOpen | MktON", feat["universe"] & feat["tier_1_2a"] & feat["mf_core"] & feat["con_base"] & feat["con_either"] & feat["flow_strong"], "next_open", True),
        ("Mode C StrongFlow | NextOpen | MktOFF", feat["universe"] & feat["tier_1_2a"] & feat["mf_core"] & feat["con_base"] & feat["con_either"] & feat["flow_strong"], "next_open", False),
        ("Mode C StrongFlow | 14:50Cls | MktON", feat["universe"] & feat["tier_1_2a"] & feat["mf_core"] & feat["con_base"] & feat["con_either"] & feat["flow_strong"], "close", True),
        ("Mode B StrongFlow | NextOpen | MktON", feat["universe"] & feat["tier_1_2a"] & feat["mf_core"] & feat["con_base"] & feat["con_dip"] & feat["flow_strong"], "next_open", True),
        ("Mode B StrongFlow | 14:50Cls | MktON", feat["universe"] & feat["tier_1_2a"] & feat["mf_core"] & feat["con_base"] & feat["con_dip"] & feat["flow_strong"], "close", True),
    ]:
        r_is = run_backtest(dates, feat, sig, IS_S, IS_E, entry_mode=em, ma_exit="ma10", max_hold=20, use_mkt_filter=mf)
        r_oos = run_backtest(dates, feat, sig, OOS_S, OOS_E, entry_mode=em, ma_exit="ma10", max_hold=20, use_mkt_filter=mf)
        fmt_row(label, r_is, r_oos)


if __name__ == "__main__":
    main()
