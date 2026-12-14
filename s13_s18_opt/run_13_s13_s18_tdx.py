# -*- coding: utf-8 -*-
"""
#13 S13 / S18 / S18b 市场温度计短线策略 — 本机 TDX 5年全周期验证与优化
同时测试：V3 严格可执行版（t+1看gap → t+2开盘限价买 → t+3收盘卖）& 回测口径（t+1开盘买 → t+2收盘卖）
数据源：D:\新建文件夹\vipdoc（3,195 只主板标的，2021-08-02 ~ 2026-11-26，真实成本 ~30bp 往返）
"""
import os, sys, math, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "v42_backtest_opt", "v42_package"))
sys.path.insert(0, os.path.join(_REPO_ROOT, "v42_backtest_opt"))
import strategy_core as sc
from run_v42_tdx_opt import load_tdx_mainboard


def build_s18_matrices(SG):
    O, H, C, U, DN, A, valid, ST, S = SG["O"], SG["H"], SG["C"], SG["U"], SG["down_limit"], SG["A"], SG["valid"], SG["ST"], SG["S"]
    T, N = C.shape
    prev_C = np.vstack([np.full((1, N), np.nan), C[:-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        r1 = C / prev_C - 1.0
        gap = O / prev_C - 1.0

    lc = (np.abs(C - U) < 1e-3) & valid
    prev_lc = np.vstack([np.zeros((1, N), bool), lc[:-1]])
    yizi = (np.abs(O - U) < 1e-3) & valid

    # 连板数 streak
    streak = np.zeros((T, N), dtype=np.int16)
    for t in range(T):
        if t == 0:
            streak[t] = lc[t].astype(np.int16)
        else:
            streak[t] = np.where(lc[t], streak[t - 1] + 1, 0)

    # 60日收盘中位数（含前收）
    med60 = pd.DataFrame(np.where(valid, C, np.nan)).rolling(60, min_periods=40).median().to_numpy()
    prev_med60 = np.vstack([np.full((1, N), np.nan), med60[:-1]])

    # 市场温度计（t 日收盘后全市场可观测）
    # 1. PREM: 昨日涨停股今日平均涨跌幅
    with np.errstate(invalid="ignore"):
        prem_num = np.nansum(np.where(prev_lc & valid, r1, np.nan), axis=1)
        prem_cnt = np.sum(prev_lc & valid & np.isfinite(r1), axis=1)
        prem = np.where(prem_cnt > 0, prem_num / np.maximum(prem_cnt, 1), 0.0)

    # 2. M_DN_ALL / M_DN (池=20日均额>=3000万)
    n_valid = np.maximum(np.sum(valid, axis=1), 1)
    m_dn_all = np.sum(DN & valid, axis=1) / n_valid
    pool_m = valid & (S >= 3e7) & (ST == 0)
    m_dn = np.sum(DN & pool_m, axis=1) / np.maximum(np.sum(pool_m, axis=1), 1)

    # 3. ICE & RUN
    ice = (prem <= -0.01) | (m_dn_all >= 0.01)
    run = np.zeros(T, dtype=np.int16)
    for t in range(T):
        run[t] = (run[t - 1] + 1) if (t > 0 and ice[t]) else int(ice[t])

    # 4. 等权全市场净值 / MA20 - 1
    r_c = np.clip(np.where(valid, r1, np.nan), -0.11, 0.11)
    mkt_ret = np.nanmean(r_c, axis=1)
    mkt_nav = np.cumprod(1.0 + np.nan_to_num(mkt_ret))
    mkt_ma20 = pd.Series(mkt_nav).rolling(20, min_periods=20).mean().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        ma20_dev = mkt_nav / mkt_ma20 - 1.0

    # 大盘门控
    deep = ice & ((run >= 2) | (ma20_dev <= -0.04))
    deep_r2 = ice & (run >= 2)
    fb_ok = (ma20_dev < 0.0) & (m_dn < 0.03)
    lb_ok = (m_dn < 0.03)

    # 个股条件（t 日收盘后算）
    age60 = np.cumsum(valid.astype(np.int32), axis=0) >= 60
    base_ok = valid & (ST == 0) & age60 & (C <= 190.0) & (C >= 2.0) & (S >= 3e7)
    fb = base_ok & lc & (~prev_lc) & (~yizi) & np.isfinite(prev_med60) & (prev_C < prev_med60)
    lb = base_ok & lc & (streak >= 2) & (~yizi)
    gd = base_ok & (~lc) & (~DN)

    return dict(
        O=O, C=C, U=U, DN=DN, valid=valid, ST=ST, S=S, gap=gap,
        fb=fb, lb=lb, gd=gd,
        fb_ok=fb_ok, lb_ok=lb_ok, deep=deep, deep_r2=deep_r2,
        ice=ice, run=run, ma20_dev=ma20_dev,
    )


def run_s18(M, dates, codes, start, end,
            strat="S18b",          # S13 | S18b | S18
            exec_ver="V3_t2",      # V3_t2 (可执行: t+1看gap→t+2开盘买→t+3收盘卖) | BT_t1 (回测: t+1开盘买→t+2收盘卖)
            limit_cap=1.02,        # V3 限价上限 (t+1收盘 * limit_cap)
            max_pos=2,
            max_ext=0,             # 卖出日涨停是否顺延
            slip=0.001,            # 单边滑点 10bp (往返总成本 ~27-32bp)
            s_min=3e7,
            init_cash=100000.0):
    O, C, U, DN, valid, ST, S, gap = M["O"], M["C"], M["U"], M["DN"], M["valid"], M["ST"], M["S"], M["gap"]
    fb, lb, gd = M["fb"], M["lb"], M["gd"]
    fb_ok, lb_ok, deep, deep_r2 = M["fb_ok"], M["lb_ok"], M["deep"], M["deep_r2"]

    d0 = int(np.searchsorted(dates, np.datetime64(start)))
    d1 = int(np.searchsorted(dates, np.datetime64(end), side="right")) - 1

    cash = init_cash
    pos = {}
    last_px = {}
    trades = []
    eq_log = []
    pending_v3 = []  # V3 模式：t+1 早盘定好名单，t+2 开盘无条件限价买
    comm, trans = 0.0001, 0.00001
    bs, ss = 1.0 + slip, 1.0 - slip

    def select_at_t1(sig_t, obs_t):
        """在 obs_t=sig_t+1 观察开盘 gap，按组件优先级 → gap 升序返回前 2 只 (j, comp)。"""
        cands = []
        # 组件 0: FB_dip
        if fb_ok[sig_t]:
            js = np.flatnonzero(fb[sig_t] & (S[sig_t] >= s_min))
            for j in js:
                if not valid[obs_t, j] or ST[obs_t, j] == 1 or not np.isfinite(O[obs_t, j]): continue
                if np.isfinite(U[obs_t, j]) and O[obs_t, j] >= U[obs_t, j] - 1e-3: continue
                g = gap[obs_t, j]
                if np.isfinite(g) and (-0.07 <= g <= -0.02):
                    cands.append((0, g, codes[j], j, "FB"))
        # 组件 1: LB (仅 S18)
        if strat == "S18" and lb_ok[sig_t]:
            js = np.flatnonzero(lb[sig_t] & (S[sig_t] >= s_min))
            for j in js:
                if not valid[obs_t, j] or ST[obs_t, j] == 1 or not np.isfinite(O[obs_t, j]): continue
                if np.isfinite(U[obs_t, j]) and O[obs_t, j] >= U[obs_t, j] - 1e-3: continue
                g = gap[obs_t, j]
                if np.isfinite(g) and (-0.04 <= g <= -0.02):
                    cands.append((1, g, codes[j], j, "LB"))
        # 组件 2: DEEP_R2 (S18b) / DEEP (S18)
        if (strat == "S18b" and deep_r2[sig_t]) or (strat == "S18" and deep[sig_t]):
            js = np.flatnonzero(gd[sig_t] & (S[sig_t] >= s_min))
            for j in js:
                if not valid[obs_t, j] or ST[obs_t, j] == 1 or not np.isfinite(O[obs_t, j]): continue
                if np.isfinite(U[obs_t, j]) and O[obs_t, j] >= U[obs_t, j] - 1e-3: continue
                g = gap[obs_t, j]
                if np.isfinite(g) and (-0.09 <= g <= -0.03):
                    cands.append((2, g, codes[j], j, "DEEP"))
        cands.sort(key=lambda x: (x[0], x[1], x[2]))
        seen, out = set(), []
        for _, g, c, j, comp in cands:
            if j in seen: continue
            seen.add(j)
            out.append((j, comp))
            if len(out) >= 2: break
        return out

    for t in range(d0, d1 + 1):
        day = str(dates[t])
        stamp = 0.001 if day < "2023-08-28" else 0.0005

        # 1. 开盘买入
        if exec_ver == "V3_t2":
            # 执行昨日（t-1=obs_t）定好的名单
            if pending_v3 and len(pos) < max_pos:
                avail_cash = cash
                per_budget = avail_cash * 0.5  # 选1只也只投50%，留一半现金
                for j, comp in pending_v3:
                    if len(pos) >= max_pos: break
                    if j in pos: continue
                    if not valid[t, j] or ST[t, j] == 1 or not np.isfinite(O[t, j]) or O[t, j] <= 0: continue
                    if np.isfinite(U[t, j]) and O[t, j] >= U[t, j] - 1e-3: continue
                    if O[t, j] > 190.0: continue
                    # 限价挡异常高开
                    if np.isfinite(C[t - 1, j]) and O[t, j] > C[t - 1, j] * limit_cap: continue
                    px = O[t, j] * bs
                    b = min(per_budget, cash)
                    sh = int(b // (px * (1 + comm + trans)) // 100) * 100
                    if sh < 100: continue
                    gross = sh * px
                    fee = max(5.0, gross * comm) + gross * trans
                    if gross + fee > cash + 1e-9: continue
                    cash -= (gross + fee)
                    pos[j] = dict(bt=t, sh=sh, buy_px=px, cost=gross + fee, comp=comp, ext=0)
            pending_v3 = select_at_t1(t - 1, t) if t > d0 else []
        else:
            # 回测口径：t 直接作为 obs_t 开盘买入
            if t > d0 and len(pos) < max_pos:
                picks = select_at_t1(t - 1, t)
                if picks:
                    per_budget = cash * 0.5
                    for j, comp in picks:
                        if len(pos) >= max_pos: break
                        if j in pos: continue
                        if O[t, j] > 190.0: continue
                        px = O[t, j] * bs
                        b = min(per_budget, cash)
                        sh = int(b // (px * (1 + comm + trans)) // 100) * 100
                        if sh < 100: continue
                        gross = sh * px
                        fee = max(5.0, gross * comm) + gross * trans
                        if gross + fee > cash + 1e-9: continue
                        cash -= (gross + fee)
                        pos[j] = dict(bt=t, sh=sh, buy_px=px, cost=gross + fee, comp=comp, ext=0)

        # 2. 收盘卖出（买入次日收盘）
        for j in list(pos.keys()):
            p = pos[j]
            if t <= p["bt"]: continue
            if not valid[t, j] or not np.isfinite(C[t, j]) or DN[t, j]: continue
            is_lu = np.isfinite(U[t, j]) and abs(C[t, j] - U[t, j]) < 1e-3
            if is_lu and p["ext"] < max_ext:
                p["ext"] += 1
                continue
            px = C[t, j] * ss
            gross = p["sh"] * px
            fee = max(5.0, gross * comm) + gross * (trans + stamp)
            net = gross - fee
            cash += net
            pnl = net - p["cost"]
            trades.append(dict(code=codes[j], comp=p["comp"], pnl=pnl, ret=pnl / p["cost"] * 100))
            del pos[j]

        # 3. 估值
        mv = 0.0
        for j, p in pos.items():
            px = C[t, j] if (valid[t, j] and np.isfinite(C[t, j])) else last_px.get(j, p["buy_px"])
            last_px[j] = px
            mv += p["sh"] * px
        eq_log.append(cash + mv)

    eq = np.array(eq_log, dtype=float)
    ret = np.diff(eq) / eq[:-1]
    cum = eq[-1] / init_cash - 1
    ann = (1 + cum) ** (252 / max(len(eq) - 1, 1)) - 1
    peak = np.maximum.accumulate(np.concatenate([[init_cash], eq]))[1:]
    mdd = float(((eq - peak) / peak).min())
    sd = ret.std(ddof=1)
    sh = float(ret.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan
    wr = float(np.mean([x["pnl"] > 0 for x in trades]) * 100) if trades else np.nan
    avg_r = float(np.mean([x["ret"] for x in trades])) if trades else np.nan
    return dict(cum=cum * 100, ann=ann * 100, mdd=mdd * 100, sh=sh, n=len(trades), wr=wr, avg_r=avg_r)


def main():
    t0 = time.time()
    P, F, ST, TS, dates, codes, names, ipo_dates = load_tdx_mainboard()
    SG = sc.build_signals(P, F, dates, codes, ipo_dates, ST=ST, TS=TS)
    M = build_s18_matrices(SG)
    last_date = str(dates[-1])

    cfgs = [
        ("S13_V3可执行(t+2买)",    dict(strat="S13",  exec_ver="V3_t2", max_ext=0)),
        ("S18b_V3可执行(t+2买)",   dict(strat="S18b", exec_ver="V3_t2", max_ext=0)),
        ("S18_V3可执行(t+2买)",    dict(strat="S18",  exec_ver="V3_t2", max_ext=0)),
        ("S13_回测口径(t+1买)",    dict(strat="S13",  exec_ver="BT_t1", max_ext=0)),
        ("S18b_回测口径(t+1买)",   dict(strat="S18b", exec_ver="BT_t1", max_ext=0)),
        ("S18_回测口径(t+1买)",    dict(strat="S18",  exec_ver="BT_t1", max_ext=0)),
        ("O1_S18b_V3+涨停顺延3",   dict(strat="S18b", exec_ver="V3_t2", max_ext=3)),
        ("O2_S18_V3+涨停顺延3",    dict(strat="S18",  exec_ver="V3_t2", max_ext=3)),
        ("O3_S18b_V3+均额1亿",     dict(strat="S18b", exec_ver="V3_t2", max_ext=0, s_min=1e8)),
        ("O4_S18_V3+均额1亿+顺3",  dict(strat="S18",  exec_ver="V3_t2", max_ext=3, s_min=1e8)),
        ("O5_S13_V3+涨停顺延3",    dict(strat="S13",  exec_ver="V3_t2", max_ext=3)),
    ]

    wins = [
        ("W0a", "2021-11-01", "2023-05-31"),
        ("W0b", "2023-06-01", "2024-12-31"),
        ("W1",  "2025-01-02", last_date),
        ("5Y",  "2021-11-01", last_date),
    ]

    print(f"\n=== #13 S13/S18/S18b 5年 TDX 全周期验证与优化 (真实分段印花 + 0.1%双边滑点) ===")
    print(f"{'Name':24s} | {'W0a_Sh':>6s} {'W0b_Sh':>6s} {'W1_Sh':>6s} | {'MinSh':>6s} | {'5Y_Cum':>8s} {'5Y_Ann':>7s} {'5Y_MDD':>7s} {'5Y_Sh':>6s} {'WR%':>5s} {'N':>4s}")
    print("-" * 112)
    res = []
    for name, ov in cfgs:
        ms = {wn: run_s18(M, dates, codes, s, e, slip=0.001, **ov) for wn, s, e in wins}
        shs = [ms["W0a"]["sh"], ms["W0b"]["sh"], ms["W1"]["sh"]]
        res.append((min(shs), name, shs, ms["5Y"]))
    for min_sh, name, shs, m5 in sorted(res, key=lambda x: -x[0]):
        print(f"{name:24s} | {shs[0]:6.3f} {shs[1]:6.3f} {shs[2]:6.3f} | {min_sh:6.3f} | {m5['cum']:+7.1f}% {m5['ann']:+6.1f}% {m5['mdd']:+6.1f}% {m5['sh']:6.3f} {m5['wr']:5.1f} {m5['n']:4d}")
    print(f"\nDone in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
