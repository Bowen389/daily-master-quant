import os
import sys
import numpy as np
import pandas as pd
from engine import (
    load_data,
    build_arrays,
    attach_next_open,
    calc_net_return,
    simulate_signals,
    simulate_portfolio,
    evaluate_multi_window,
)

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from repo_paths import TDX_HQ_CACHE

TDX_HY_PATH = os.path.join(str(TDX_HQ_CACHE), "tdxhy.cfg")


def load_industry_map():
    """Parse D:\\新建文件夹\\T0002\\hq_cache\\tdxhy.cfg -> {std_id: tdx_ind}."""
    ind_map = {}
    if not os.path.exists(TDX_HY_PATH):
        return ind_map
    with open(TDX_HY_PATH, "r", encoding="gbk", errors="ignore") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) >= 3:
                mkt, code, tdx_hy = parts[0], parts[1], parts[2]
                if mkt == "1":
                    std_id = f"{code}.SH"
                elif mkt == "0":
                    std_id = f"{code}.SZ"
                else:
                    continue
                if tdx_hy:
                    # Use 5-char sub-industry (e.g. T0101)
                    ind_map[std_id] = tdx_hy[:5]
    return ind_map


def simulate_signals_smart_exit(
    picks_df,
    arrays,
    slip=0.001,
    hold_days=2,
    max_ext=4,
    t1_stop_thr=None,   # e.g., -0.05: if T+1 close/buy_open - 1 <= thr, sell at T+2 OPEN!
    t2_open_stop=None,  # e.g., -0.04: if T+2 open/T+1 close - 1 <= thr, sell at T+2 OPEN!
):
    """Enhanced simulator supporting T+2 open early stop-loss on T+1 big loss or T+2 gap-down."""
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
        t1_intraday_ret = closes[b_row] / buy_open - 1.0

        # Check early exit at T+2 open
        early_open_exit = False
        e_row = -1
        e_idx = -1
        ext_days = 0
        exit_price = np.nan

        k2 = t_idx + hold_days
        if k2 < n_days:
            r2 = row_grid[sc, k2]
            if r2 >= 0 and not ld_open[r2]:
                trig = False
                if t1_stop_thr is not None and t1_intraday_ret <= t1_stop_thr:
                    trig = True
                if t2_open_stop is not None and gaps[r2] <= t2_open_stop and not lu_close[b_row]:
                    trig = True
                if trig:
                    e_row, e_idx = r2, k2
                    exit_price = opens[r2]
                    early_open_exit = True

        if not early_open_exit:
            k = k2
            max_k = min(n_days, t_idx + 23)
            while k < max_k:
                r = row_grid[sc, k]
                if r >= 0:
                    if lu_close[r] and ext_days < max_ext:
                        ext_days += 1
                        k += 1
                        continue
                    if not ld_close[r]:
                        e_row, e_idx = r, k
                        exit_price = closes[r]
                        break
                k += 1

        if e_row < 0:
            continue

        exit_adj = adjs[e_row]
        exit_date = int(dates[e_row])
        net_ret = calc_net_return(buy_open, buy_adj, exit_price, exit_adj, exit_date, slip=slip)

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
                "exit_close": float(exit_price),
                "exit_adj": float(exit_adj),
                "ext_days": ext_days,
                "hold_bars": e_idx - b_idx + 1,
                "net_ret": float(net_ret),
            }
        )
    return pd.DataFrame(rows)


def main():
    panel, sent, meta, cal = load_data()
    arrays = build_arrays(panel)
    panel = attach_next_open(panel, arrays)

    ind_map = load_industry_map()
    panel["ind"] = panel["std_id"].astype(str).map(ind_map).fillna("UNK")

    # Compute daily sector limit-up count (strictly known at T close)
    lu_by_ind = (
        panel[panel["is_lu_close"] & (~panel["is_st_now"])]
        .groupby(["d_idx", "ind"])
        .size()
        .rename("ind_lu_cnt")
        .reset_index()
    )
    panel = panel.merge(lu_by_ind, on=["d_idx", "ind"], how="left")
    panel["ind_lu_cnt"] = panel["ind_lu_cnt"].fillna(0).astype(np.int16)
    panel["ind_lu_others"] = np.maximum(panel["ind_lu_cnt"] - panel["is_lu_close"].astype(np.int16), 0)

    sent_cols = [
        "d_idx", "sh_above_ma20", "sh_ret", "lu_cnt", "zb_rate",
        "ld_cnt", "max_lb", "max_lb_3d_max", "lb2_cnt", "breadth",
        "zt_prem_ret", "zt_prem_3d", "zt_promo_rate", "lb2_prem_ret", "lb2_promo_rate",
    ]
    p = panel.merge(sent[sent_cols], on="d_idx", how="left")
    base = (~p["is_st_now"]) & (p["hist81_ok"]) & (p["close"] >= 3.0) & (p["avg_amt_20"] >= 3e7)
    p = p[base].copy()
    p["is_max_lb"] = p["consec_lu"] >= p["max_lb"]
    p["lb_rising"] = p["max_lb"] >= p["max_lb_3d_max"]
    p["is_yang"] = p["close"] >= p["open"] - 1e-6

    # Build baseline pools
    fb_base = p[
        p["is_lu_close"]
        & (p["consec_lu_prev"] == 0)
        & (~p["is_yzb"])
        & (p["n1_reclaim"])
        & (p["vol_ratio20"] >= 1.2) & (p["vol_ratio20"] < 3.0)
        & (p["amount"] >= 3e8) & (p["amount"] < 10e8)
        & (p["pos60_prev"] < 0.20)
    ].copy()
    m60 = fb_base["ma60_dist"]
    s_m60 = np.where(m60 < 0.0, 100, np.where(m60 < 0.05, 75, np.where(m60 < 0.15, 40, 10)))
    s_vr = np.where(fb_base["vol_ratio20"] < 2.0, 100, 80)
    s_box = np.where(fb_base["box20"], 100, 40)
    fb_base["score"] = 35 + 0.20 * s_m60 + 0.15 * s_vr + 8 + 0.10 * s_box + 1e-12 * fb_base["amount"]
    fb_top1 = fb_base.sort_values(["d_idx", "score", "std_id"], ascending=[True, False, True]).drop_duplicates("d_idx", keep="first")

    rl_base = p[
        p["is_lu_close"]
        & (~p["is_yzb"])
        & (p["consec_lu"] >= 3)
        & (p["is_max_lb"])
        & (p["lb_rising"])
        & (p["turnover"] < 0.25)
        & (p["ld_cnt"] < 20)
        & (p["lb2_promo_rate"].fillna(0.3) < 0.50)
    ].copy()
    rl_base["score"] = rl_base["consec_lu"] * 10.0 - rl_base["trn_ma5"].fillna(0.5) * 20.0
    rl_top1 = rl_base.sort_values(["d_idx", "score", "std_id"], ascending=[True, False, True]).drop_duplicates("d_idx", keep="first")

    # =========================================================================
    # TEST 1: SECTOR RESONANCE + GAP FLOOR ON FB-Pro & RL-Dragon
    # =========================================================================
    print("\n================ [OPT 1] FB-Pro: SECTOR RESONANCE & GAP FLOOR & MICROSTRUCTURE ================")
    fb_tests = {
        "Baseline FB-Pro (gap<=+2%)": fb_top1[fb_top1["next_gap"] <= 0.02],
        "FB + gap in [-5%, +2%]": fb_top1[(fb_top1["next_gap"] >= -0.05) & (fb_top1["next_gap"] <= 0.02)],
        "FB + gap in [-4%, +2%]": fb_top1[(fb_top1["next_gap"] >= -0.04) & (fb_top1["next_gap"] <= 0.02)],
        "FB + gap in [-3%, +2%]": fb_top1[(fb_top1["next_gap"] >= -0.03) & (fb_top1["next_gap"] <= 0.02)],
        "FB + ind_lu_others >= 1 (板块助攻)": fb_top1[(fb_top1["next_gap"] <= 0.02) & (fb_top1["ind_lu_others"] >= 1)],
        "FB + ind_lu_others == 0 (独狼)": fb_top1[(fb_top1["next_gap"] <= 0.02) & (fb_top1["ind_lu_others"] == 0)],
        "FB + rank boost by ind_lu": fb_base.assign(score=fb_base["score"] + np.minimum(fb_base["ind_lu_others"], 5) * 3.0)
            .sort_values(["d_idx", "score", "std_id"], ascending=[True, False, True]).drop_duplicates("d_idx", keep="first")
            .query("next_gap <= 0.02"),
        "FB + vwap_ret < 0.085 (去一字偷袭)": fb_top1[(fb_top1["next_gap"] <= 0.02) & (fb_top1["vwap_ret"] < 0.085)],
        "FB + ret5_prev < 0.05 (去提前拉升)": fb_top1[(fb_top1["next_gap"] <= 0.02) & (fb_top1["ret5_prev"] < 0.05)],
    }
    rows = []
    for nm, df_c in fb_tests.items():
        tr = simulate_signals(df_c[["sec_code", "d_idx", "date", "std_id", "score"]], arrays, slip=0.001, hold_days=2, exit_mode="hold_lu", max_ext=4)
        m = evaluate_multi_window(tr, arrays, cal, 2, 1, slip=0.001)
        m["name"] = nm
        rows.append(m)
    print(pd.DataFrame(rows)[["name", "n", "win%", "avg%", "cagr%", "mdd%", "sh", "cal", "w0_sh", "w1_sh", "26h2_tot%"]].to_string(index=False))

    print("\n================ [OPT 2] RL-Dragon: SECTOR RESONANCE, GAP FLOOR & TIER-2 EXPANSION ================")
    # Tier-2 expansion: highest board (priority 100) + 2nd-highest board (priority 0, stricter trn<0.18, consec>=3)
    rl_tier = p[
        p["is_lu_close"]
        & (~p["is_yzb"])
        & (p["consec_lu"] >= 3)
        & (p["consec_lu"] >= p["max_lb"] - 1)
        & (p["lb_rising"])
        & (p["ld_cnt"] < 20)
        & (p["lb2_promo_rate"].fillna(0.3) < 0.50)
        & ((p["is_max_lb"] & (p["turnover"] < 0.25)) | ((~p["is_max_lb"]) & (p["turnover"] < 0.18) & (p["ind_lu_others"] >= 1)))
    ].copy()
    rl_tier["score"] = np.where(rl_tier["is_max_lb"], 100.0, 0.0) + rl_tier["consec_lu"] * 5.0 - rl_tier["trn_ma5"].fillna(0.5) * 20.0
    rl_tier_top1 = rl_tier.sort_values(["d_idx", "score", "std_id"], ascending=[True, False, True]).drop_duplicates("d_idx", keep="first")

    rl_tests = {
        "Baseline RL-Dragon (EOD)": rl_top1,
        "RL-Dragon-Cap7 (gap<=+7%)": rl_top1[rl_top1["next_gap"] <= 0.07],
        "RL + gap in [-3%, +7%]": rl_top1[(rl_top1["next_gap"] >= -0.03) & (rl_top1["next_gap"] <= 0.07)],
        "RL + gap in [-2%, +7%]": rl_top1[(rl_top1["next_gap"] >= -0.02) & (rl_top1["next_gap"] <= 0.07)],
        "RL + gap in [0%, +7%]": rl_top1[(rl_top1["next_gap"] >= 0.0) & (rl_top1["next_gap"] <= 0.07)],
        "RL + ind_lu_others >= 1 (板块助攻)": rl_top1[rl_top1["ind_lu_others"] >= 1],
        "RL + ind_lu_others == 0 (独狼)": rl_top1[rl_top1["ind_lu_others"] == 0],
        "RL + Tier2补位 (EOD)": rl_tier_top1,
        "RL + Tier2补位 (gap in [-3%,+7%])": rl_tier_top1[(rl_tier_top1["next_gap"] >= -0.03) & (rl_tier_top1["next_gap"] <= 0.07)],
    }
    rows = []
    for nm, df_c in rl_tests.items():
        tr = simulate_signals(df_c[["sec_code", "d_idx", "date", "std_id", "score"]], arrays, slip=0.001, hold_days=2, exit_mode="hold_lu", max_ext=4)
        m = evaluate_multi_window(tr, arrays, cal, 2, 1, slip=0.001)
        m["name"] = nm
        rows.append(m)
    print(pd.DataFrame(rows)[["name", "n", "win%", "avg%", "cagr%", "mdd%", "sh", "cal", "w0_sh", "w1_sh", "26h2_tot%"]].to_string(index=False))

    # =========================================================================
    # TEST 3: SMART EXIT (T+1 big loss -> T+2 open stop, T+2 gap-down stop)
    # =========================================================================
    print("\n================ [OPT 3] SMART EXIT / EARLY STOP-LOSS TESTS ================")
    exit_rows = []
    for strat_nm, df_s in [("FB-Pro", fb_top1[fb_top1["next_gap"] <= 0.02]), ("RL-Dragon-Cap7", rl_top1[rl_top1["next_gap"] <= 0.07])]:
        for label, t1s, t2s in [
            ("Standard T+2 Close", None, None),
            ("T+1 intraday <= -5% -> T+2 Open", -0.05, None),
            ("T+1 intraday <= -7% -> T+2 Open", -0.07, None),
            ("T+2 open gap <= -4% -> T+2 Open", None, -0.04),
            ("T+2 open gap <= -6% -> T+2 Open", None, -0.06),
            ("Both (-6% / -5%)", -0.06, -0.05),
        ]:
            tr = simulate_signals_smart_exit(
                df_s[["sec_code", "d_idx", "date", "std_id", "score"]],
                arrays, slip=0.001, hold_days=2, max_ext=4, t1_stop_thr=t1s, t2_open_stop=t2s
            )
            m = evaluate_multi_window(tr, arrays, cal, 2, 1, slip=0.001)
            m["name"] = f"{strat_nm} | {label}"
            exit_rows.append(m)
    print(pd.DataFrame(exit_rows)[["name", "n", "win%", "avg%", "cagr%", "mdd%", "sh", "cal", "w0_sh", "w1_sh"]].to_string(index=False))


if __name__ == "__main__":
    main()
