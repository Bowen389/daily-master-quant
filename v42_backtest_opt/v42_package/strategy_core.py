# -*- coding: utf-8 -*-
"""
A实体反包策略 —— 全流程回测引擎
数据：新浪财经历史日线（不复权）+ 精确后复权因子（data/daily, data/factor）
规则严格按给定定义实现，未修改任何信号或排序公式。
"""
import os, math
import numpy as np
import pandas as pd

# ============================================================
# 0. 参数
# ============================================================
INIT_CASH   = 200_000.0
MAX_POS     = 2
MAX_NEW     = 1
SLOT_BUDGET = 100_000.0
LOT         = 100
PRICE_EPS   = 0.001
MIN_BARS    = 60
MIN_AMT_20  = 3_000.0 * 1e4      # 3000万元
ST_LIMIT_SWITCH = '2026-07-06'   # 主板ST涨跌幅 5%->10% 的生效日
MAIN_PREFIX = ("sh.600", "sh.601", "sh.603", "sh.605",
               "sz.000", "sz.001", "sz.002", "sz.003")

PERIODS = {
    "A_旧研究区间": ("2025-10-28", "2026-10-27"),
    "B_最近两年":   ("2024-11-01", "2026-10-30"),
}

CALIBERS = {
    "基准": dict(buy_slip=1.0005, sell_slip=0.9995, commission=1e-4,
                 comm_min=5.0, transfer=1e-5, stamp=1e-4),
    "真实": dict(buy_slip=1.0, sell_slip=1.0, commission=1e-4,
                 comm_min=5.0, transfer=1e-5, stamp=5e-4),
}


def round_half_up(x, nd=2):
    p = 10 ** nd
    return np.floor(x * p + 0.5 + 1e-9) / p


def shift(a, k):
    out = np.full_like(a, np.nan)
    if k > 0:
        out[k:] = a[:-k]
    elif k < 0:
        out[:k] = a[-k:]
    else:
        out = a.copy()
    return out


# ============================================================
# 1. 数据装载
# ============================================================
def load_panel(data_dir="data"):
    frames = []
    for fn in sorted(os.listdir(f"{data_dir}/daily")):
        sym = fn.split(".")[0]
        code = sym[:2] + "." + sym[2:]
        df = pd.read_csv(f"{data_dir}/daily/{fn}")
        df["code"] = code
        frames.append(df)
    px = pd.concat(frames, ignore_index=True)
    del frames
    px["date"] = pd.to_datetime(px["date"])
    for c in ("open", "high", "low", "close", "volume", "amount"):
        px[c] = pd.to_numeric(px[c], errors="coerce")

    dates = np.sort(px["date"].unique())
    codes = np.sort(px["code"].unique())
    di = {d: i for i, d in enumerate(dates)}
    ci = {c: i for i, c in enumerate(codes)}
    dd = px["date"].map(di).to_numpy()
    cc = px["code"].map(ci).to_numpy()
    T, N = len(dates), len(codes)
    P = {}
    for col in ("open", "high", "low", "close", "volume", "amount"):
        a = np.full((T, N), np.nan, dtype=np.float64)      # 必须 float64，float32 会在涨跌停价
        a[dd, cc] = px[col].to_numpy(dtype=np.float64)     # 的 0.005 进位边界上产生 1 分钱误差
        P[col] = a
    del px
    return P, dates, codes


def load_st_matrix(data_dir, dates, codes):
    """Baostock 逐日历史 isST / tradestatus -> (T×N) 矩阵；缺失按 0/1 处理并单独统计"""
    rows, have = [], set()
    d = f"{data_dir}/st"
    if os.path.isdir(d):
        for fn in sorted(os.listdir(d)):
            sym = fn.split(".")[0]
            code = sym[:2] + "." + sym[2:]
            t = pd.read_csv(f"{d}/{fn}")
            t["code"] = code
            rows.append(t)
            have.add(code)
    T, N = len(dates), len(codes)
    ST = np.zeros((T, N), dtype=np.int8)
    TS = np.ones((T, N), dtype=np.int8)
    if rows:
        st = pd.concat(rows, ignore_index=True)
        st["date"] = pd.to_datetime(st["date"])
        di = {pd.Timestamp(x): i for i, x in enumerate(dates)}
        ci = {c: i for i, c in enumerate(codes)}
        m = st["date"].isin(di) & st["code"].isin(ci)
        st = st[m]
        ii = st["date"].map(di).to_numpy()
        jj = st["code"].map(ci).to_numpy()
        ST[ii, jj] = st["isST"].astype(np.int8).to_numpy()
        TS[ii, jj] = st["tradestatus"].astype(np.int8).to_numpy()
        cov = np.zeros(N, dtype=bool)
        for j, c in enumerate(codes):
            cov[j] = c in have
    else:
        cov = np.zeros(N, dtype=bool)
    return ST, TS, cov


def load_factor_matrix(data_dir, dates, codes):
    rows = []
    for fn in sorted(os.listdir(f"{data_dir}/factor")):
        sym = fn.split(".")[0]
        f = pd.read_csv(f"{data_dir}/factor/{fn}")
        f["code"] = sym[:2] + "." + sym[2:]
        rows.append(f)
    fac = pd.concat(rows, ignore_index=True)
    fac["date"] = pd.to_datetime(fac["date"])
    wide = fac.pivot_table(index="date", columns="code", values="hfq_factor", aggfunc="last")
    wide = wide.reindex(columns=list(codes))
    wide = wide.reindex(pd.DatetimeIndex(dates)).ffill().bfill()
    out = wide.to_numpy(dtype=np.float64)
    # 因子缺失（个别退市股无因子记录）置 1.0，但仍要求价格完整
    out[~np.isfinite(out)] = 1.0
    return out


# ============================================================
# 2. 信号（严格按规则向量化）
# ============================================================
def build_signals(P, F, dates, codes, ipo_dates, ST=None, TS=None, st_cov=None):
    O, H, C = P["open"].astype(np.float64), P["high"].astype(np.float64), P["close"].astype(np.float64)
    V, A = P["volume"].astype(np.float64), P["amount"].astype(np.float64)
    T, N = C.shape
    if ST is None:
        ST = np.zeros((T, N), dtype=np.int8)

    valid = np.isfinite(C) & np.isfinite(O) & np.isfinite(V) & (V > 0)
    C = np.where(valid, C, np.nan)
    O = np.where(valid, O, np.nan)
    H = np.where(valid, H, np.nan)
    A = np.where(valid, A, np.nan)

    # 前收盘（除权基准价）：要求复权价连续 => preclose(t)*F(t) = C(t-1)*F(t-1)
    C_prev, F_prev = shift(C, 1), shift(F, 1)
    preclose = C_prev * F_prev / F

    # 主板涨跌幅：普通股 ±10%；ST/*ST 在 2026-07-06 前为 ±5%，之后为 ±10%
    # （该制度切换点由全样本历史日涨幅分布定位，见报告第2节）
    st5 = (ST == 1) & (dates[:, None] < np.datetime64(ST_LIMIT_SWITCH))
    # 涨跌停价用"整数分"运算，避免浮点在 x.xx5 边界上少进 1 分：
    #   U = round_half_up(preclose × mult)  =>  (pc分 × mult + 50) // 100
    pc_c = np.rint(preclose * 100.0)                      # 前收盘（分）
    with np.errstate(invalid="ignore"):
        U = np.where(st5, np.floor((pc_c * 105 + 50) / 100) / 100,
                          np.floor((pc_c * 110 + 50) / 100) / 100)
        D = np.where(st5, np.floor((pc_c *  95 + 50) / 100) / 100,
                          np.floor((pc_c *  90 + 50) / 100) / 100)
        U[~np.isfinite(pc_c)] = np.nan
        D[~np.isfinite(pc_c)] = np.nan

    with np.errstate(invalid="ignore"):
        limit_close = (np.abs(C - U) < PRICE_EPS) & valid
        touch       = (np.abs(H - U) < PRICE_EPS) & valid
        down_limit  = (np.abs(C - D) < PRICE_EPS) & valid

    # 条件1：T日收盘涨停
    c1 = limit_close
    # 条件2：T-1 收阴 或 (触板且未封)
    bear = shift((C < O) & valid, 1)
    touch_no_seal = shift(touch & ~limit_close, 1)
    c2 = np.nan_to_num(bear.astype(float)) + np.nan_to_num(touch_no_seal.astype(float)) > 0
    # 条件3：T-6..T-2 至少一天收盘涨停（不含T-1、T）
    lc = np.nan_to_num(limit_close.astype(float))
    c3 = sum(shift(lc, k) for k in range(2, 7)) > 0
    # 条件4：复权收盘价严格高于 T-1 实体上沿
    adjC  = C * F
    adjO1 = shift(O * F, 1)
    adjC1 = shift(C * F, 1)
    with np.errstate(invalid="ignore"):
        c4 = adjC > np.fmax(adjO1, adjC1)

    # 基础过滤
    f60 = np.cumsum(np.nan_to_num(valid.astype(float)), axis=0) >= MIN_BARS
    for j, code in enumerate(codes):
        ipo = ipo_dates.get(code)
        if ipo is not None and ipo < pd.Timestamp(dates[0]):
            f60[:, j] = True           # 区间前已上市，有效日线必然远超60根
    f3  = C >= 3.0
    fv  = valid
    fst = (ST != 1)                              # 严格版：按历史当日状态排除 ST/*ST

    # 20日平均成交额（T-20..T-1，不含T，要求20天数据齐全）
    Aw  = np.zeros_like(A)
    cnt = np.zeros_like(A)
    for k in range(1, 21):
        a = shift(A, k)
        Aw += np.nan_to_num(a)
        cnt += np.isfinite(a)
    with np.errstate(invalid="ignore"):
        A20 = np.where(cnt == 20, Aw / 20.0, np.nan)
    famt = A20 >= MIN_AMT_20

    sig = (c1 & c2 & c3 & np.nan_to_num(c4) & f60 & f3 & fv & famt & fst)
    sig_nost = (c1 & c2 & c3 & np.nan_to_num(c4) & f60 & f3 & fv & famt)

    diag = dict(
        n_c1=int(c1.sum()), n_c1_c2=int((c1 & c2).sum()),
        n_c1_c2_c3=int((c1 & c2 & c3).sum()), n_c1234=int((c1 & c2 & c3 & np.nan_to_num(c4)).sum()),
        n_sig_no_st=float(sig_nost.sum()), n_sig=int(sig.sum()),
        n_excluded_st=int((sig_nost & ~fst).sum()),
        n_fail_amt=int(((c1 & c2 & c3 & np.nan_to_num(c4) & f60 & f3 & fv & fst) & ~famt).sum()),
        n_fail_60=int(((c1 & c2 & c3) & ~f60).sum()),
        n_fail_p3=int(((c1 & c2 & c3 & f60) & ~f3).sum()),
        st_signal_days=int((sig_nost & (ST == 1)).sum()),
    )
    return dict(sig=sig, S=A20, U=U, D=D, down_limit=down_limit, preclose=preclose,
                valid=valid, C=C, O=O, H=H, A=A, V=V, F=F, ST=ST, diag=diag)


# ============================================================
# 3. 回测主循环
# ============================================================
def run_backtest(SG, dates, codes, names, start, end, caliber="基准"):
    O, C = SG["O"], SG["C"]
    U, DN, preclose = SG["U"], SG["down_limit"], SG["preclose"]
    valid, sig, S = SG["valid"], SG["sig"], SG["S"]
    F = SG["F"]
    fe = CALIBERS[caliber]
    buyslip, sellslip = fe["buy_slip"], fe["sell_slip"]
    comm, comm_min, trans, stamp = fe["commission"], fe["comm_min"], fe["transfer"], fe["stamp"]
    jmap = {c: j for j, c in enumerate(codes)}

    d0 = int(np.searchsorted(dates, np.datetime64(start)))
    d1 = int(np.searchsorted(dates, np.datetime64(end), side="right")) - 1

    cash, pos = INIT_CASH, {}
    last_px, trades, skips, cand_log, eq_log = {}, [], [], [], []
    n_sig_seen = 0

    for t in range(d0, d1 + 1):
        day = pd.Timestamp(dates[t])

        # ---------- ① 早盘买入（依据 T-1 收盘确定的名单） ----------
        if t > d0:
            prev = t - 1
            js = np.where(sig[prev])[0]
            if len(js):
                js = sorted(js, key=lambda j: (-S[prev, j], codes[j]))
                ranked = [(codes[j], float(S[prev, j]), k + 1) for k, j in enumerate(js)]
                n_sig_seen += len(ranked)
                def logc(code, sv, rk, res):
                    cand_log.append(dict(信号日=pd.Timestamp(dates[prev]).strftime("%Y-%m-%d"),
                                         执行日=day.strftime("%Y-%m-%d"), 排名=rk, 代码=code,
                                         名称=names.get(code, ""),
                                         S_20日均额万元=round(sv / 1e4, 2),
                                         当日候选数=len(ranked),
                                         T日收盘价=round(float(C[prev, jmap[code]]), 3),
                                         决策=res))
                if len(pos) >= MAX_POS:
                    for code, sv, rk in ranked:
                        logc(code, sv, rk, "跳过：已满2只持仓（早盘仓位被占用）")
                else:
                    bought = 0
                    for code, sv, rk in ranked:
                        if bought >= MAX_NEW:
                            break
                        j = jmap[code]
                        if code in pos:
                            logc(code, sv, rk, "跳过：已持有该股"); continue
                        if not np.isfinite(O[t, j]) or O[t, j] <= 0 or not valid[t, j]:
                            logc(code, sv, rk, "跳过：停牌/无有效开盘报价"); continue
                        if np.isfinite(U[t, j]) and O[t, j] >= U[t, j] - PRICE_EPS:
                            logc(code, sv, rk, "跳过：开盘涨停"); continue
                        budget = min(cash, SLOT_BUDGET)
                        px = O[t, j] * buyslip
                        sh = int(math.floor(budget / (px * LOT))) * LOT
                        while sh > 0:
                            gross = sh * px
                            fee = max(comm_min, gross * comm) + gross * trans
                            if gross + fee <= budget + 1e-9:
                                break
                            sh -= LOT
                        if sh < LOT:
                            logc(code, sv, rk, "跳过：预算不足一手"); continue
                        gross = sh * px
                        fee_buy = max(comm_min, gross * comm) + gross * trans
                        cash -= (gross + fee_buy)
                        rec = dict(代码=code, 名称=names.get(code, ""),
                                   信号日=pd.Timestamp(dates[prev]).strftime("%Y-%m-%d"),
                                   买入日=day.strftime("%Y-%m-%d"), 买入价=round(px, 4), 股数=sh,
                                   买入金额=round(gross, 2), 买入费用=round(fee_buy, 2),
                                   信号排名=rk, S20日均额万元=round(sv / 1e4, 2))
                        trades.append(rec)
                        pos[code] = dict(shares=sh, bt=t, buy_px=px, buy_gross=gross,
                                         buy_fee=fee_buy, j=j, rec=rec, div=0.0, delay=0)
                        logc(code, sv, rk, f"买入：{sh}股@{px:.4f}")
                        for c2, sv2, rk2 in ranked[rk:]:
                            if c2 != code:
                                logc(c2, sv2, rk2, "未尝试：已买到1只即停止")
                        bought += 1
                        break

        # ---------- ② 收盘：除权除息入账 ----------
        if t > 0:
            for code, p in pos.items():
                j = p["j"]
                if F[t, j] > F[t - 1, j] * (1 + 1e-9) and np.isfinite(C[t - 1, j]) \
                        and np.isfinite(preclose[t, j]):
                    div = p["shares"] * (C[t - 1, j] - preclose[t, j])
                    if div > 1e-6:
                        cash += div
                        p["div"] += div

        # ---------- ③ 收盘：T+2 卖出 ----------
        for code in list(pos.keys()):
            p = pos[code]
            j = p["j"]
            held = t - p["bt"]
            if held < 1:
                continue                                   # 买入当日不卖
            if not np.isfinite(C[t, j]) or not valid[t, j]:
                p["delay"] += 1
                continue                                   # 停牌
            if DN[t, j]:
                p["delay"] += 1
                continue                                   # 收盘跌停，无法退出
            px = C[t, j] * sellslip
            gross = p["shares"] * px
            fee_sell = max(comm_min, gross * comm) + gross * trans + gross * stamp
            net = gross - fee_sell
            cash += net
            cost = p["buy_gross"] + p["buy_fee"]
            p["rec"].update({"卖出日": day.strftime("%Y-%m-%d"), "卖出价": round(px, 4),
                             "卖出金额": round(gross, 2), "卖出费用": round(fee_sell, 2),
                             "印花税": round(gross * stamp, 2),
                             "净盈亏": round(net + p["div"] - cost, 2),
                             "收益率%": round((net + p["div"] - cost) / cost * 100, 3),
                             "持有交易日": held + 1, "延期退出天数": p["delay"],
                             "期间分红": round(p["div"], 2)})
            del pos[code]

        # ---------- ④ 收盘估值 ----------
        mv = 0.0
        for code, p in pos.items():
            j = p["j"]
            px = C[t, j] if np.isfinite(C[t, j]) else last_px.get(code, p["buy_px"])
            last_px[code] = px
            mv += p["shares"] * px
        eq_log.append(dict(日期=day.strftime("%Y-%m-%d"), 现金=round(cash, 2),
                           持仓市值=round(mv, 2), 总权益=round(cash + mv, 2),
                           持仓数=len(pos), 持仓明细=";".join(
                               f"{c}({p['shares']}股)" for c, p in pos.items()) or "空仓"))

    # 期末未平仓
    for code, p in pos.items():
        p["rec"]["卖出日"] = "未平仓(期末)"
        p["rec"]["净盈亏"] = round(p["shares"] * last_px.get(code, p["buy_px"]) + p["div"]
                                   - p["buy_gross"] - p["buy_fee"], 2)

    return dict(trades=trades, skips=skips, equity=pd.DataFrame(eq_log),
                cand=cand_log, n_sig=n_sig_seen, open_pos=len(pos))


# ============================================================
# 4. 绩效
# ============================================================
def metrics(eq_df, trades, init_cash=INIT_CASH):
    e = eq_df["总权益"].to_numpy(dtype=float)
    ret = np.diff(e) / e[:-1]
    n = len(e)
    cum = e[-1] / init_cash - 1
    ann = (1 + cum) ** (252 / max(n - 1, 1)) - 1
    peak = np.maximum.accumulate(np.concatenate([[init_cash], e]))[1:]
    dd = (e - peak) / peak
    mdd = float(dd.min())
    sd = ret.std(ddof=1)
    sharpe = float(ret.mean() / sd * np.sqrt(252)) if sd and sd > 0 else np.nan
    closed = [t for t in trades if isinstance(t.get("净盈亏"), (int, float)) and t.get("卖出日") != "未平仓(期末)"]
    pnl = np.array([t["净盈亏"] for t in closed], dtype=float) if closed else np.array([])
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    fees = sum(t.get("买入费用", 0) + t.get("卖出费用", 0) for t in trades)
    return {
        "初始资金": init_cash, "期末权益": round(float(e[-1]), 2),
        "累计收益率%": round(cum * 100, 3),
        "年化收益率%": round(ann * 100, 3),
        "最大回撤%": round(mdd * 100, 3),
        "夏普比率": round(sharpe, 3) if np.isfinite(sharpe) else None,
        "交易次数(已平仓)": len(closed), "未平仓": len(trades) - len(closed),
        "胜率%": round(len(wins) / len(pnl) * 100, 2) if len(pnl) else None,
        "每笔平均净收益": round(float(pnl.mean()), 2) if len(pnl) else None,
        "盈亏比": round(float(wins.mean() / abs(losses.mean())), 3) if len(wins) and len(losses) else None,
        "平均盈利": round(float(wins.mean()), 2) if len(wins) else None,
        "平均亏损": round(float(losses.mean()), 2) if len(losses) else None,
        "总费用": round(float(fees), 2),
    }
