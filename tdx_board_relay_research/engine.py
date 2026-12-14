import os
import time
import numpy as np
import pandas as pd

PROJ_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(PROJ_DIR, "cache")


def load_data():
    t0 = time.time()
    panel = pd.read_parquet(os.path.join(CACHE_DIR, "panel.parquet"))
    sent = pd.read_parquet(os.path.join(CACHE_DIR, "sentiment.parquet"))
    meta = pd.read_parquet(os.path.join(CACHE_DIR, "meta.parquet"))
    cal = np.load(os.path.join(CACHE_DIR, "calendar.npy"))
    print(f"Loaded panel {panel.shape}, sent {sent.shape} in {time.time() - t0:.2f}s ({cal[0]}..{cal[-1]})")
    return panel, sent, meta, cal


def build_arrays(panel):
    sec_codes = panel["sec_id"].cat.codes.to_numpy(dtype=np.int32)
    d_idx = panel["d_idx"].to_numpy(dtype=np.int32)
    n_sec = len(panel["sec_id"].cat.categories)
    n_days = int(d_idx.max()) + 1

    row_grid = np.full((n_sec, n_days), -1, dtype=np.int32)
    row_grid[sec_codes, d_idx] = np.arange(len(panel), dtype=np.int32)

    return {
        "sec_codes": sec_codes,
        "d_idx": d_idx,
        "date": panel["date"].to_numpy(dtype=np.int32),
        "open": panel["open"].to_numpy(dtype=np.float64),
        "high": panel["high"].to_numpy(dtype=np.float64),
        "low": panel["low"].to_numpy(dtype=np.float64),
        "close": panel["close"].to_numpy(dtype=np.float64),
        "adj_factor": panel["adj_factor"].to_numpy(dtype=np.float64),
        "open_gap": panel["open_gap"].to_numpy(dtype=np.float64),
        "is_lu_open": panel["is_lu_open"].to_numpy(dtype=bool),
        "is_lu_close": panel["is_lu_close"].to_numpy(dtype=bool),
        "is_ld_open": panel["is_ld_open"].to_numpy(dtype=bool),
        "is_ld_close": panel["is_ld_close"].to_numpy(dtype=bool),
        "row_grid": row_grid,
        "n_sec": n_sec,
        "n_days": n_days,
    }


def attach_next_open(panel, arrays):
    """Attach T+1 open_gap and tradability (strictly for 9:25 auction strategies & execution checks)."""
    row_grid = arrays["row_grid"]
    n_days = arrays["n_days"]
    sc = arrays["sec_codes"]
    di = arrays["d_idx"]

    next_d = np.minimum(di + 1, n_days - 1)
    next_row = row_grid[sc, next_d]
    has_next = (di + 1 < n_days) & (next_row >= 0)
    nr_safe = np.maximum(next_row, 0)

    panel["sec_code"] = sc
    panel["next_row"] = np.where(has_next, next_row, -1)
    panel["next_gap"] = np.where(has_next, arrays["open_gap"][nr_safe], np.nan)
    panel["next_lu_open"] = np.where(has_next, arrays["is_lu_open"][nr_safe], True)
    panel["next_ld_open"] = np.where(has_next, arrays["is_ld_open"][nr_safe], True)
    panel["next_tradable"] = has_next & (~panel["next_lu_open"]) & (~panel["next_ld_open"])
    return panel


def calc_net_return(buy_open, buy_adj, exit_close, exit_adj, exit_date, slip=0.001, budget=50000.0):
    """Realistic A-share cost model: 2.5bp comm (min 5), 0.1bp transfer, tiered stamp tax (10bp before 20230828, 5bp after)."""
    buy_fill = buy_open * (1.0 + slip)
    sell_fill = exit_close * (1.0 - slip)
    stamp = 0.001 if exit_date < 20230828 else 0.0005

    gross_buy = budget / (1.0 + 0.00026)
    buy_fee = max(5.0, gross_buy * 0.00025) + gross_buy * 0.00001
    if gross_buy + buy_fee > budget + 1e-6:
        gross_buy = (budget - 5.0) / (1.0 + 0.00001)
        buy_fee = max(5.0, gross_buy * 0.00025) + gross_buy * 0.00001

    adj_ratio = (sell_fill * exit_adj) / (buy_fill * buy_adj)
    gross_sell = gross_buy * adj_ratio
    sell_fee = max(5.0, gross_sell * 0.00025) + gross_sell * 0.00001 + gross_sell * stamp
    net_pnl = gross_sell - sell_fee - (gross_buy + buy_fee)
    return net_pnl / budget


def simulate_signals(
    picks_df,
    arrays,
    slip=0.001,
    hold_days=2,
    exit_mode="hold_lu",
    max_ext=4,
):
    """
    Simulate per-signal trades.
    picks_df must have columns: sec_code, d_idx, date, std_id, score (and optionally tag/extra cols).
    Buy at T+1 open (skip if suspended, lu_open, or ld_open).
    Exit:
      - 'hold_lu': check from T + hold_days close. If closing at limit-up and ext < max_ext, keep holding.
                   If limit-down or suspended, defer until first tradable day (up to T+22).
      - 'fixed': exit at T + hold_days close (defer if limit-down or suspended).
    """
    row_grid = arrays["row_grid"]
    n_days = arrays["n_days"]
    dates = arrays["date"]
    opens = arrays["open"]
    closes = arrays["close"]
    adjs = arrays["adj_factor"]
    gaps = arrays["open_gap"]
    lu_open = arrays["is_lu_open"]
    ld_open = arrays["is_ld_open"]
    lu_close = arrays["is_lu_close"]
    ld_close = arrays["is_ld_close"]

    rows = []
    for rec in picks_df.itertuples(index=False):
        sc = int(rec.sec_code)
        t_idx = int(rec.d_idx)
        b_idx = t_idx + 1
        if b_idx >= n_days:
            continue
        b_row = row_grid[sc, b_idx]
        if b_row < 0 or lu_open[b_row] or ld_open[b_row]:
            continue

        buy_open = opens[b_row]
        buy_adj = adjs[b_row]
        buy_date = int(dates[b_row])
        buy_gap = float(gaps[b_row])

        e_row = -1
        e_idx = -1
        ext_days = 0
        k = t_idx + hold_days
        max_k = min(n_days, t_idx + 23)

        if exit_mode == "fixed":
            while k < max_k:
                r = row_grid[sc, k]
                if r >= 0 and not ld_close[r]:
                    e_row, e_idx = r, k
                    break
                k += 1
        elif exit_mode == "hold_lu":
            while k < max_k:
                r = row_grid[sc, k]
                if r >= 0:
                    if lu_close[r] and ext_days < max_ext:
                        ext_days += 1
                        k += 1
                        continue
                    if not ld_close[r]:
                        e_row, e_idx = r, k
                        break
                k += 1

        if e_row < 0:
            continue

        exit_close = closes[e_row]
        exit_adj = adjs[e_row]
        exit_date = int(dates[e_row])
        net_ret = calc_net_return(buy_open, buy_adj, exit_close, exit_adj, exit_date, slip=slip)

        rows.append(
            {
                "sec_code": sc,
                "std_id": rec.std_id,
                "signal_date": int(rec.date),
                "signal_d_idx": t_idx,
                "buy_date": buy_date,
                "buy_d_idx": b_idx,
                "exit_date": exit_date,
                "exit_d_idx": e_idx,
                "score": float(rec.score),
                "open_gap": buy_gap,
                "buy_open": float(buy_open),
                "buy_adj": float(buy_adj),
                "exit_close": float(exit_close),
                "exit_adj": float(exit_adj),
                "ext_days": ext_days,
                "hold_bars": e_idx - b_idx + 1,
                "net_ret": float(net_ret),
            }
        )

    return pd.DataFrame(rows)


def simulate_portfolio(
    trades_df,
    arrays,
    cal,
    start_date=20211101,
    end_date=20261202,
    max_slots=2,
    max_daily_buy=1,
    init_cap=200000.0,
    compound=True,
    slip=0.001,
    return_curve=False,
):
    """
    Strict slot-constrained daily mark-to-market portfolio simulator.
    - Trades on buy_date are sorted by score descending, taking at most max_daily_buy and free slots.
    - Deduplicates already-held sec_code.
    - Daily MTM uses real close * adj_factor to capture true intra-trade drawdowns.
    """
    cal_mask = (cal >= start_date) & (cal <= end_date)
    cal_sub = cal[cal_mask]
    d_idx_sub = np.where(cal_mask)[0]
    if len(cal_sub) == 0:
        return {}

    if trades_df.empty:
        res = {
            "n": 0, "win%": 0.0, "avg%": 0.0, "med%": 0.0,
            "tot%": 0.0, "cagr%": 0.0, "mdd%": 0.0, "sharpe": 0.0, "calmar": 0.0,
        }
        return (res, pd.DataFrame({"date": cal_sub, "equity": init_cap}), pd.DataFrame()) if return_curve else res

    sub = trades_df[(trades_df["buy_date"] >= start_date) & (trades_df["buy_date"] <= end_date)].copy()
    sub = sub.sort_values(["buy_d_idx", "score", "std_id"], ascending=[True, False, True])

    # Group candidate trades by buy_d_idx
    by_day = {}
    for rec in sub.itertuples(index=False):
        by_day.setdefault(rec.buy_d_idx, []).append(rec)

    row_grid = arrays["row_grid"]
    closes = arrays["close"]
    adjs = arrays["adj_factor"]

    cash = float(init_cap)
    fixed_alloc = init_cap / max_slots
    # active: list of dict(sec_code, exit_d_idx, alloc, buy_eff_adj, net_ret, last_mtm)
    active = []
    filled_rows = []
    eq_list = []

    for di, dt in zip(d_idx_sub, cal_sub):
        # 1. Morning open: buy new positions if slots available
        cands = by_day.get(di, [])
        if cands and len(active) < max_slots:
            held_codes = {p["sec_code"] for p in active}
            bought_today = 0
            for tr in cands:
                if len(active) >= max_slots or bought_today >= max_daily_buy:
                    break
                if tr.sec_code in held_codes:
                    continue
                if compound:
                    free_slots = max_slots - len(active)
                    alloc = cash / free_slots
                else:
                    alloc = min(fixed_alloc, cash)
                if alloc < 5000.0:
                    continue
                cash -= alloc
                buy_eff_adj = tr.buy_open * (1.0 + slip) * tr.buy_adj
                active.append(
                    {
                        "sec_code": tr.sec_code,
                        "exit_d_idx": tr.exit_d_idx,
                        "alloc": alloc,
                        "buy_eff_adj": buy_eff_adj,
                        "net_ret": tr.net_ret,
                        "last_mtm": alloc,
                    }
                )
                held_codes.add(tr.sec_code)
                bought_today += 1
                filled_rows.append(tr)

        # 2. Close of day: settle exiting positions & MTM remaining positions
        still_active = []
        mtm_val = 0.0
        for p in active:
            if p["exit_d_idx"] <= di:
                cash += p["alloc"] * (1.0 + p["net_ret"])
            else:
                r = row_grid[p["sec_code"], di]
                if r >= 0:
                    cur_val = p["alloc"] * (closes[r] * adjs[r]) / p["buy_eff_adj"]
                    p["last_mtm"] = cur_val
                mtm_val += p["last_mtm"]
                still_active.append(p)
        active = still_active
        eq_list.append(cash + mtm_val)

    # Settle any remaining at end
    for p in active:
        cash += p["alloc"] * (1.0 + p["net_ret"])
    if eq_list:
        eq_list[-1] = cash

    eq = np.array(eq_list, dtype=np.float64)
    tot = eq[-1] / init_cap - 1.0
    n_years = len(eq) / 242.0
    cagr = (eq[-1] / init_cap) ** (1.0 / max(n_years, 0.05)) - 1.0 if eq[-1] > 0 else -1.0
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    mdd = float(dd.min())
    dret = np.diff(eq) / np.maximum(eq[:-1], 1e-9)
    sharpe = float(dret.mean() / dret.std() * np.sqrt(242.0)) if (len(dret) > 5 and dret.std() > 1e-12) else 0.0
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-6 else 0.0

    filled_df = pd.DataFrame(filled_rows)
    n_tr = len(filled_df)
    win = float((filled_df["net_ret"] > 0).mean() * 100.0) if n_tr > 0 else 0.0
    avg = float(filled_df["net_ret"].mean() * 100.0) if n_tr > 0 else 0.0
    med = float(filled_df["net_ret"].median() * 100.0) if n_tr > 0 else 0.0

    res = {
        "n": n_tr,
        "win%": round(win, 1),
        "avg%": round(avg, 2),
        "med%": round(med, 2),
        "tot%": round(tot * 100.0, 1),
        "cagr%": round(cagr * 100.0, 1),
        "mdd%": round(mdd * 100.0, 1),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
    }
    if return_curve:
        curve = pd.DataFrame({"date": cal_sub, "d_idx": d_idx_sub, "equity": eq, "dd": dd})
        return res, curve, filled_df
    return res


def evaluate_multi_window(trades_df, arrays, cal, max_slots=2, max_daily_buy=1, slip=0.001):
    """Evaluate Full, W0(Train), W1(OOS), and 2026H2 windows."""
    m_full = simulate_portfolio(trades_df, arrays, cal, 20211101, 20261202, max_slots, max_daily_buy, slip=slip)
    m_w0 = simulate_portfolio(trades_df, arrays, cal, 20211101, 20240531, max_slots, max_daily_buy, slip=slip)
    m_w1 = simulate_portfolio(trades_df, arrays, cal, 20240601, 20261202, max_slots, max_daily_buy, slip=slip)
    m_26h2 = simulate_portfolio(trades_df, arrays, cal, 20260601, 20261202, max_slots, max_daily_buy, slip=slip)
    return {
        "n": m_full["n"],
        "win%": m_full["win%"],
        "avg%": m_full["avg%"],
        "tot%": m_full["tot%"],
        "cagr%": m_full["cagr%"],
        "mdd%": m_full["mdd%"],
        "sh": m_full["sharpe"],
        "cal": m_full["calmar"],
        "w0_sh": m_w0["sharpe"],
        "w0_cagr%": m_w0["cagr%"],
        "w0_mdd%": m_w0["mdd%"],
        "w1_sh": m_w1["sharpe"],
        "w1_cagr%": m_w1["cagr%"],
        "w1_mdd%": m_w1["mdd%"],
        "26h2_tot%": m_26h2["tot%"],
        "26h2_sh": m_26h2["sharpe"],
    }
