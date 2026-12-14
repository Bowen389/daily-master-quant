"""
Deep-Dive on Swing Exit Rules at 0.03% (万三) Total Round-Trip Cost
(buy_cost=0.00015, sell_cost=0.00015).

Compares:
  1. Current Champion Exit (SL -10% + Trail +14%/6% + MaxHold 10d) at 0.03% cost
  2. Exit breakdown by reason (how many trades hit stop_loss / trail_stop / max_hold)
  3. Smart Swing Exits (all tested IS 2022-2024 & OOS 2025-2026):
     - E1: 2-Day Close < MA10 (防单日洗盘)
     - E2: 2-Day Close < MA20
     - E3: Main-Force Distribution Bar Exit (放量滞涨/巨量阴线派发)
     - E4: Overextended / Blow-off Take Profit (加速远离MA5乖离>=9%止盈)
     - E5: Sector/Theme Capital Outflow Exit (板块资金转流出离场)
     - E6: Adaptive Trailing Stop (盈利>=8%后收破MA5锁利, 盈利>=15%回撤5%止盈)
     - E7: Longer Wave (MaxHold=20/25) + Smart Exit combos
"""

import os
from collections import Counter
import numpy as np
from backtest_swing import load_data, precompute_features, fmt_row, rolling_mean, shift

IS_S, IS_E = 20220104, 20241231
OOS_S, OOS_E = 20250102, 20261130
FULL_S, FULL_E = 20220104, 20261130

BUY_COST = 0.00015   # 万1.5
SELL_COST = 0.00015  # 万1.5 -> 双边总计万3 (0.03%)


def run_exit_test(
    dates: np.ndarray,
    feat: dict,
    extra: dict,
    stock_ind_pos: np.ndarray,
    signal_mask: np.ndarray,
    rank_score: np.ndarray,
    start_date: int,
    end_date: int,
    max_pos: int = 8,
    max_per_ind: int = 2,
    stop_loss: float = -0.10,
    trail_trigger: float = 0.14,
    trail_dd: float = 0.06,
    max_hold: int = 10,
    use_ma10_2d: bool = False,
    use_ma20_2d: bool = False,
    use_dist_exit: bool = False,
    use_blowoff: bool = False,
    use_flow_exit: bool = False,
    profit_ma5_thr: float = 0.99,  # e.g. 0.08 -> once peak_ret >= 8%, C < MA5 exits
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
    breadth = feat["mkt_breadth20"]

    below_ma10_2d = extra["below_ma10_2d"]
    below_ma20_2d = extra["below_ma20_2d"]
    dist_bar = extra["dist_bar"]
    blowoff_bar = extra["blowoff_bar"]
    flow_turn_out = extra["flow_turn_out"]

    t_start = int(np.searchsorted(dates, start_date))
    t_end = int(np.searchsorted(dates, end_date, side="right")) - 1

    cash = 1.0
    positions = []
    trades = []
    nav_list = []
    nav_dates = []
    pending_buys = []

    for t in range(t_start, t_end + 1):
        cur_max_pos = max_pos if (mkt_ok[t] and breadth[t] >= 0.42) else 0

        # 1. Execute OPEN-of-day sells & buys
        still_held = []
        for p in positions:
            i = p["idx"]
            if p["pending_sell"] and t > p["entry_t"]:
                px = O[t, i]
                if np.isfinite(px) and (V[t, i] > 0) and (not is_ld[t, i]):
                    cash += p["shares"] * px * (1.0 - SELL_COST)
                    ret = (px * (1.0 - SELL_COST)) / (p["entry_price"] * (1.0 + BUY_COST)) - 1.0
                    trades.append({
                        "idx": i, "entry_t": p["entry_t"], "exit_t": t,
                        "entry_date": int(dates[p["entry_t"]]), "exit_date": int(dates[t]),
                        "ret": float(ret), "hold_days": t - p["entry_t"],
                        "reason": p["sell_reason"],
                    })
                    continue
            still_held.append(p)
        positions = still_held

        if pending_buys and len(positions) < cur_max_pos:
            held_set = {p["idx"] for p in positions}
            ind_cnt = {}
            for p in positions:
                ip = int(stock_ind_pos[p["idx"]])
                ind_cnt[ip] = ind_cnt.get(ip, 0) + 1
            eq_now = cash + sum(
                p["shares"] * (O[t, p["idx"]] if np.isfinite(O[t, p["idx"]]) else p["last_price"])
                for p in positions
            )
            slot_val = eq_now / max_pos
            for i in pending_buys:
                if len(positions) >= cur_max_pos:
                    break
                if i in held_set:
                    continue
                ip = int(stock_ind_pos[i])
                if max_per_ind > 0 and ip >= 0 and ind_cnt.get(ip, 0) >= max_per_ind:
                    continue
                px = O[t, i]
                prev_c = C[t - 1, i] if t > 0 else np.nan
                if (not np.isfinite(px)) or (V[t, i] <= 0) or (not np.isfinite(prev_c)):
                    continue
                if (px / prev_c - 1.0) >= 0.095 or (is_lu[t, i] and O[t, i] >= H[t, i] * 0.999):
                    continue
                alloc = min(cash, slot_val)
                if alloc < eq_now * 0.05:
                    break
                shares = alloc / (px * (1.0 + BUY_COST))
                cash -= alloc
                positions.append({
                    "idx": i, "shares": shares, "entry_price": float(px),
                    "entry_t": t, "peak_price": float(px), "last_price": float(px),
                    "pending_sell": False, "sell_reason": "",
                })
                held_set.add(i)
                if ip >= 0:
                    ind_cnt[ip] = ind_cnt.get(ip, 0) + 1
        pending_buys = []

        # 2. End-of-day exit checks
        still_held = []
        for p in positions:
            i = p["idx"]
            c_px = C[t, i]
            h_px = H[t, i]
            if np.isfinite(c_px) and V[t, i] > 0:
                p["last_price"] = float(c_px)
                p["peak_price"] = max(p["peak_price"], float(h_px) if np.isfinite(h_px) else float(c_px))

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
                elif profit_ma5_thr < 0.90 and peak_ret >= profit_ma5_thr and np.isfinite(ma5[t, i]) and (c_px < ma5[t, i]):
                    reason = "profit_ma5"
                elif use_blowoff and blowoff_bar[t, i] and cur_ret >= 0.05:
                    reason = "blowoff"
                elif use_dist_exit and dist_bar[t, i] and hold_d >= 2:
                    reason = "dist_bar"
                elif use_ma10_2d and hold_d >= 3 and below_ma10_2d[t, i]:
                    reason = "ma10_2d"
                elif use_ma20_2d and hold_d >= 3 and below_ma20_2d[t, i]:
                    reason = "ma20_2d"
                elif use_flow_exit and hold_d >= 3 and flow_turn_out[t, i]:
                    reason = "flow_out"
                elif hold_d >= max_hold:
                    reason = "max_hold"

                if reason:
                    p["pending_sell"] = True
                    p["sell_reason"] = reason
            still_held.append(p)
        positions = still_held

        # 3. Buy candidates at close
        if cur_max_pos > 0:
            cands = np.where(signal_mask[t])[0]
            if len(cands) > 0:
                order = np.argsort(rank_score[t, cands])[::-1]
                pending_buys = [int(cands[k]) for k in order[: max_pos * 4]]

        nav = cash + sum(p["shares"] * p["last_price"] for p in positions)
        nav_list.append(float(nav))
        nav_dates.append(int(dates[t]))

    nav_arr = np.array(nav_list, dtype=np.float64)
    daily_ret = np.zeros_like(nav_arr)
    daily_ret[1:] = nav_arr[1:] / nav_arr[:-1] - 1.0
    n_days = len(nav_arr)
    tot_ret = nav_arr[-1] / nav_arr[0] - 1.0
    cagr = (nav_arr[-1] / nav_arr[0]) ** (242.0 / max(n_days, 1)) - 1.0
    vol = np.std(daily_ret) * np.sqrt(242.0)
    sharpe = (np.mean(daily_ret) * 242.0) / max(vol, 1e-8)
    max_dd = float(np.min(nav_arr / np.maximum.accumulate(nav_arr) - 1.0))

    n_trades = len(trades)
    if n_trades > 0:
        t_rets = np.array([tr["ret"] for tr in trades])
        win_rate = float(np.mean(t_rets > 0))
        pos = np.sum(t_rets[t_rets > 0])
        neg = -np.sum(t_rets[t_rets < 0])
        pf = float(pos / max(neg, 1e-8))
        avg_hold = float(np.mean([tr["hold_days"] for tr in trades]))
    else:
        win_rate = pf = avg_hold = 0.0

    res = {
        "tot_ret": tot_ret, "cagr": cagr, "sharpe": sharpe, "max_dd": max_dd,
        "n_trades": n_trades, "win_rate": win_rate, "pf": pf, "avg_hold": avg_hold,
        "reasons": Counter(tr["reason"] for tr in trades),
    }
    if return_details:
        res["trades"] = trades
    return res


def main():
    z, b, meta, bmeta = load_data()
    dates = z["dates"]
    feat = precompute_features(z, b)
    stock_ind_pos = b["stock_ind_pos"]

    C, O, H, L, V = feat["C"], feat["O"], feat["H"], feat["L"], feat["V"]
    eps = 1e-8
    vol_ma20 = rolling_mean(V, 20)
    vol_ratio = V / np.maximum(vol_ma20, eps)
    ret1 = feat["ret1"]
    upper_sh = (H - np.maximum(O, C)) / np.maximum(shift(C, 1), eps)

    # Precompute smart exit signals
    b10 = C < feat["ma10"]
    b20 = C < feat["ma20"]
    extra = {
        "below_ma10_2d": b10 & (shift(b10.astype(np.float32), 1, 0.0) > 0.5),
        "below_ma20_2d": b20 & (shift(b20.astype(np.float32), 1, 0.0) > 0.5),
        # Distribution bar: huge vol >= 2.2*ma20 & (bearish close or long upper shadow >= 4.5%)
        "dist_bar": (vol_ratio >= 2.2) & ((C < O) | (upper_sh >= 0.045)),
        # Blow-off / overextended: bias to MA5 >= 8.5%
        "blowoff_bar": (C / np.maximum(feat["ma5"], eps) - 1.0) >= 0.085,
        # Sector & theme both turning negative
        "flow_turn_out": (np.nan_to_num(feat["ind_sc"], 0.0) < -0.20) & (np.nan_to_num(feat["gn_sc"], 0.0) < -0.10),
    }

    ind_sc = np.nan_to_num(feat["ind_sc"], 0.0)
    gn_sc = np.nan_to_num(feat["gn_sc"], 0.0)
    tight = np.clip((0.12 - np.nan_to_num(feat["prev5_rng"], 0.12)) / 0.05, -1.0, 2.0)
    rank_v2 = (0.45 * ind_sc + 0.35 * gn_sc + 0.20 * tight).astype(np.float32)

    sig_champ = feat["universe"] & feat["tier_1_2a"] & feat["mf_core"] & feat["con_base"] & feat["con_dip"] & feat["flow_dual"]

    print("=" * 145)
    print("EXIT RULE COMPARISON AT 0.03% (万三) ROUND-TRIP COST (Champion Buy: Mode B + Dual Flow + Tier1+2a, max_pos=8)")
    print("=" * 145)
    configs = [
        ("0. Current: SL-10% + Trail(14/6) + H10", dict(stop_loss=-0.10, trail_trigger=0.14, trail_dd=0.06, max_hold=10)),
        ("1. SL-10% + Trail(14/6) + H12",          dict(stop_loss=-0.10, trail_trigger=0.14, trail_dd=0.06, max_hold=12)),
        ("2. + DistBar Exit (放量派发卖出) H12",    dict(stop_loss=-0.10, trail_trigger=0.14, trail_dd=0.06, max_hold=12, use_dist_exit=True)),
        ("3. + Blowoff Exit (乖离MA5>=8.5%) H12",  dict(stop_loss=-0.10, trail_trigger=0.14, trail_dd=0.06, max_hold=12, use_blowoff=True)),
        ("4. + FlowOut Exit (板块转流出卖出) H12",  dict(stop_loss=-0.10, trail_trigger=0.14, trail_dd=0.06, max_hold=12, use_flow_exit=True)),
        ("5. + 2-Day < MA10 (防洗盘破线) H15",      dict(stop_loss=-0.10, trail_trigger=0.14, trail_dd=0.06, max_hold=15, use_ma10_2d=True)),
        ("6. + 2-Day < MA20 (波段破20线) H20",      dict(stop_loss=-0.10, trail_trigger=0.14, trail_dd=0.06, max_hold=20, use_ma20_2d=True)),
        ("7. + ProfitLock (+8%后破MA5) H15",       dict(stop_loss=-0.10, trail_trigger=0.15, trail_dd=0.06, max_hold=15, profit_ma5_thr=0.08)),
        ("8. Combo: Dist + Blowoff + H12",         dict(stop_loss=-0.10, trail_trigger=0.14, trail_dd=0.06, max_hold=12, use_dist_exit=True, use_blowoff=True)),
        ("9. Combo: Dist + 2dMA20 + H20",          dict(stop_loss=-0.10, trail_trigger=0.14, trail_dd=0.06, max_hold=20, use_dist_exit=True, use_ma20_2d=True)),
    ]

    for label, kw in configs:
        r_is = run_exit_test(dates, feat, extra, stock_ind_pos, sig_champ, rank_v2, IS_S, IS_E, **kw)
        r_oos = run_exit_test(dates, feat, extra, stock_ind_pos, sig_champ, rank_v2, OOS_S, OOS_E, **kw)
        fmt_row(label, r_is, r_oos)

    # Full 5-year breakdown & exit reason distribution for #0, #1, #2, #3, #8
    print("\n" + "=" * 125)
    print("FULL 5-YEAR (2022-2026) STATS & EXIT REASON BREAKDOWN AT 0.03% (万三) COST")
    print("=" * 125)
    for idx in [0, 1, 2, 3, 8]:
        label, kw = configs[idx]
        rf = run_exit_test(dates, feat, extra, stock_ind_pos, sig_champ, rank_v2, FULL_S, FULL_E, **kw)
        print(
            f"{label:40s} | Tot={rf['tot_ret']*100:+6.1f}% CAGR={rf['cagr']*100:+5.1f}% "
            f"Sh={rf['sharpe']:+5.2f} DD={rf['max_dd']*100:+6.1f}% WR={rf['win_rate']*100:4.1f}% "
            f"PF={rf['pf']:4.2f} AvgH={rf['avg_hold']:4.1f}d | Reasons={dict(rf['reasons'])}"
        )


if __name__ == "__main__":
    main()
