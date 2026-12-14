# -*- coding: utf-8 -*-
"""可插拔的风控/执行层变体引擎（信号与排序公式本身不改，只在“买不买/买谁/怎么退出”上加层）。"""
import math
import numpy as np
import pandas as pd

from strategy_core import (INIT_CASH, MAX_POS, MAX_NEW, SLOT_BUDGET, LOT, PRICE_EPS,
                           CALIBERS, metrics)

DEFAULTS = dict(max_pos=MAX_POS, max_new=MAX_NEW, slot_budget=SLOT_BUDGET,
                gap_cap=None,          # 隔夜缺口上限（开盘涨幅），超过则放弃该股并顺延
                gap_floor=None,        # 隔夜缺口下限，低于则放弃
                pick_min_gap_topN=0,   # >0：在 S 排名前 N 的合格候选里选缺口最小的
                s_min=None,            # 额外的 20 日均额下限（元）
                rev_max=None,          # 反包幅度上限（复权收盘/T-1实体上沿-1）
                exclude_touch=False,   # 剔除“T-1 触板未封”分支（只保留收阴反包）
                exclude_yizi=False,    # 剔除 T 日一字板
                breadth_min=None, breadth_max=None,   # 市场涨停家数区间（收盘后可观测）
                ma20_min=None,         # 指数/MA20 下限
                stop_t1=None,          # 买入当日收盘若浮亏超过该阈值则当日收盘卖出（-0.05 = -5%）
                exit_mode='t2_close',  # t2_close(原规则) / t1_close(买入当日收盘卖) / t2_open(次日开盘卖)
                dd_pause=None,         # 权益回撤（相对历史峰值）超过该比例时暂停开新仓，0.15 = -15%
                eq_ma=None,            # 权益高于自身 N 日均线才开新仓（如 20）
                dd_cool=20,            # 回撤熔断后冷静期（交易日）
                panic_max=None,        # 跌停家数上限（超过=恐慌日，不开新仓）
                vol_max=None,          # 指数 20 日波动率上限
                trail=None,            # 未使用（预留）
                ztwin_max=None,        # 窗口(T-6..T-2)收盘涨停天数上限；1 = 只要“恰好1天”
                ztwin_min=None,        # 窗口涨停天数下限（默认 1，即原规则）
                extend_limit=False,    # 计划卖出日收盘涨停则顺延（上传手册的“配置1”）
                max_extend=3,          # 最多顺延次数
                size_mode='fixed',     # fixed = 固定单仓预算；equity_frac = 按“当前权益×slot_pct”下单
                slot_pct=None,         # equity_frac 模式下的单仓比例（如 0.25 = 四分之一仓）
                max_hold_days=None,    # 兜底：最长持有交易日（含延期），超过无条件卖出
                extend_profit=None,    # 浮盈超过该比例也顺延（与涨停顺延共用 max_extend）
                extra_slip=None,       # 额外滑点（买入上浮/卖出下压各 x%），用于算盈亏平衡滑点
                journal=None,          # 可选：传入 list 收集“每日门控日志”（不影响任何交易决策）
                # ---- 每日买入只数计划 ----
                buy_plan='fixed',      # fixed=固定 max_new 只；fill=补满空位（最多 max_new）；tier=按信号强度分档
                max_new_weak=None,     # tier 模式下“模糊”日买几只（默认 1）；可为 0
                tier_idx=0.0,          # 强度判据1：指数/MA20-1 ≥ 该值
                tier_npass=1,          # 强度判据2：当日通过全部过滤的候选数 ≥ 该值
                tier_zero_npass=None,  # 极弱日：候选数 < 该值
                tier_zero_idx=None,    # 且 指数/MA20-1 < 该值 → 当日不买
                sizing_split=False,    # True=当日 k 只平分单仓预算（equity_frac 时生效）
                # ---- 试探仓（指数跌破 MA20 时的半仓前置）----
                probe_dev=None,        # 允许试探的最低偏离（-0.02 = 指数不低于 MA20×0.98）
                probe_confirm=None,    # 确认条件：'dev_up' 偏离收窄 / 'ma5' 站上5日线 / 'ret20_up' 20日跌幅收窄
                probe_pct=0.5,         # 试探仓单仓比例（相对正常单仓的倍数）
                probe_max_new=1,       # 试探日最多买几只
                probe_min_cand=None,    # 试探日要求的候选数下限（个股足够强才试探）
                # ---- 卖出/仓位细化 ----
                exit_px_mode='close',  # 计划卖出日的成交价：close=收盘 / open=开盘
                stop_open=False,       # T+1 开盘就跌破止损价 → 开盘卖（不等收盘）
                gap_size=False,        # 缺口大则减仓：gap>gap_size_cut 时单仓 × gap_size_frac
                gap_size_cut=0.04,
                gap_size_frac=0.5,
                rank_w=None,           # 双开时的排名权重，如 (0.6, 0.4)；None=等分
                boost_dev=None,        # 强市加码：指数/MA20-1 ≥ 该值时
                boost_pos=None,        #   席位上限提升到该值
                boost_pct=1.0,         #   单仓比例乘以该系数
                allow_codes=None,      # 只允许这些代码入选（用于“快照股票池”对照实验）
                )


def _prep(SG):
    O, C, U, D, S = SG["O"], SG["C"], SG["U"], SG["D"], SG["S"]
    F = SG["F"]
    N = C.shape[1]
    prev = lambda a: np.vstack([np.full((1, N), np.nan), a[:-1]])
    adjC = C * F
    body = np.fmax(prev(O * F), prev(C * F))
    with np.errstate(invalid="ignore"):
        pct_rev = adjC / body - 1.0
        touch = (np.abs(SG["H"] - U) < PRICE_EPS) & SG["valid"]
        limit_close = (np.abs(C - U) < PRICE_EPS) & SG["valid"]
        touch_no_seal_prev = prev(touch & ~limit_close)
        yizi = (np.abs(O - U) < PRICE_EPS) & SG["valid"]
        gap = O / prev(C) - 1.0
        lc = np.nan_to_num(limit_close.astype(float))
    ztwin = np.zeros(C.shape, dtype=np.int16)
    for k in range(2, 7):                      # T-6 ~ T-2
        sh = np.zeros_like(lc)
        sh[k:] = lc[:-k]
        ztwin += sh.astype(np.int16)
    return dict(pct_rev=pct_rev, touch_ns_prev=np.nan_to_num(touch_no_seal_prev.astype(float)) > 0,
                yizi=yizi, gap=gap, ztwin=ztwin, limit_close=limit_close)


def run_variant(SG, dates, codes, names, start, end, caliber="基准", mf=None, P=None, **kw):
    p = dict(DEFAULTS)
    p.update(kw)
    if P is None:
        P = _prep(SG)
    O, C = SG["O"], SG["C"]
    U, DN = SG["U"], SG["down_limit"]
    valid, sig, S = SG["valid"], SG["sig"], SG["S"]
    gap, pct_rev = P["gap"], P["pct_rev"]
    fe = CALIBERS[caliber]
    bs, ss = fe["buy_slip"], fe["sell_slip"]
    _xs = float(p.get("extra_slip") or 0.0)
    bs = bs * (1.0 + _xs)
    ss = ss * (1.0 - _xs)
    comm, cmin, trans, stamp = fe["commission"], fe["comm_min"], fe["transfer"], fe["stamp"]
    jmap = {c: j for j, c in enumerate(codes)}
    d0 = int(np.searchsorted(dates, np.datetime64(start)))
    d1 = int(np.searchsorted(dates, np.datetime64(end), side="right")) - 1

    cash, pos = INIT_CASH, {}
    last_px, trades, dec, eq_log = {}, [], [], []
    skipped = {"满仓": 0, "开盘涨停": 0, "缺口过滤": 0, "其他过滤": 0, "预算不足": 0, "停牌": 0, "无候选": 0}
    days_no_trade = 0

    state = {"peak": INIT_CASH, "paused_until": -1}

    def equity_ok():
        if p["dd_pause"] is None and p["eq_ma"] is None:
            return True
        if not eq_log:
            return True
        eqs = [e["总权益"] for e in eq_log]
        cur = eqs[-1]
        if p["dd_pause"] is not None:
            state["peak"] = max(state["peak"], cur)
            if len(eqs) - 1 <= state["paused_until"]:
                return False
            if cur < state["peak"] * (1 - p["dd_pause"]):
                state["paused_until"] = len(eqs) - 1 + p["dd_cool"]
                state["peak"] = cur
                return False
        if p["eq_ma"] is not None and len(eqs) >= p["eq_ma"]:
            if cur < np.mean(eqs[-p["eq_ma"]:]):
                return False
        return True

    def _ma5(t):
        if t < 4:
            return np.nan
        return float(np.mean(mf["idx"][t - 4:t + 1]))

    def _ret20(t, k=0):
        if t - 20 - k < 0:
            return np.nan
        return mf["idx"][t - k] / mf["idx"][t - 20 - k] - 1.0

    def regime_state(t):
        """normal / probe / blocked"""
        if not regime_ok(t, check_ma=False):
            return "blocked"
        if p["ma20_min"] is None:
            return "normal"
        ma = mf["ma20"][t]
        if not np.isfinite(ma) or ma <= 0:
            return "blocked"
        dev = mf["idx"][t] / ma - 1.0
        if dev >= p["ma20_min"]:
            return "normal"
        if p["probe_dev"] is None or dev < p["probe_dev"]:
            return "blocked"
        c = p["probe_confirm"]
        if c == "dev_up":
            pm = mf["ma20"][t - 1]
            if not (np.isfinite(pm) and pm > 0 and dev > mf["idx"][t - 1] / pm - 1.0):
                return "blocked"
        elif c == "ma5":
            m5 = _ma5(t)
            if not (np.isfinite(m5) and mf["idx"][t] > m5):
                return "blocked"
        elif c == "ret20_up":
            r0, r1 = _ret20(t), _ret20(t, 1)
            if not (np.isfinite(r0) and np.isfinite(r1) and r0 > r1):
                return "blocked"
        elif c == "all":
            m5 = _ma5(t)
            r0, r1 = _ret20(t), _ret20(t, 1)
            if not (np.isfinite(m5) and mf["idx"][t] > m5):
                return "blocked"
            if not (np.isfinite(r0) and np.isfinite(r1) and r0 > r1):
                return "blocked"
        return "probe"

    def regime_ok(t, check_ma=True):
        if mf is None:
            return True
        b = mf["breadth"][t]
        if p["breadth_min"] is not None and not (b >= p["breadth_min"]):
            return False
        if p["breadth_max"] is not None and not (b <= p["breadth_max"]):
            return False
        if p["panic_max"] is not None and mf["down_lim"][t] > p["panic_max"]:
            return False
        if p["vol_max"] is not None and np.isfinite(mf["vol20"][t]) and mf["vol20"][t] > p["vol_max"]:
            return False
        if check_ma and p["ma20_min"] is not None:
            if not np.isfinite(mf["ma20"][t]) or mf["idx"][t] / mf["ma20"][t] - 1 < p["ma20_min"]:
                return False
        return True

    for t in range(d0, d1 + 1):
        day = pd.Timestamp(dates[t])
        # ---------- 早盘买入 ----------
        _jrec = {}
        if t > d0:
            prev = t - 1
            js = list(np.where(sig[prev])[0])
            _jrec["信号日"] = pd.Timestamp(dates[prev]).strftime("%Y-%m-%d")
            _jrec["原始候选数"] = len(js)
            acted = False
            if js:
                js = sorted(js, key=lambda j: (-S[prev, j], codes[j]))
                _rs = regime_state(prev) if equity_ok() else "blocked"
                _jrec["市场档位"] = _rs
                if _rs == "blocked":
                    for k, j in enumerate(js, 1):
                        dec.append(dict(信号日=pd.Timestamp(dates[prev]).strftime("%Y-%m-%d"),
                                        执行日=day.strftime("%Y-%m-%d"), 排名=k, 代码=codes[j],
                                        名称=names.get(codes[j], ""), 分数=round(float(S[prev, j]), 4),
                                        决策="跳过：市场状态过滤" + ("(试探日未触发)" if p["probe_dev"] is not None else "")))
                    skipped["市场状态过滤"] = skipped.get("市场状态过滤", 0) + len(js)
                elif len(pos) >= p["max_pos"]:
                    for k, j in enumerate(js, 1):
                        dec.append(dict(信号日=pd.Timestamp(dates[prev]).strftime("%Y-%m-%d"),
                                        执行日=day.strftime("%Y-%m-%d"), 排名=k, 代码=codes[j],
                                        名称=names.get(codes[j], ""), 分数=round(float(S[prev, j]), 4), 决策="跳过：已满仓"))
                    skipped["满仓"] += len(js)
                else:
                    # 先判定每个候选是否“可买”（用于 pick_min_gap_topN）
                    ok = []
                    for k, j in enumerate(js, 1):
                        code = codes[j]
                        if code in pos:
                            continue
                        if not np.isfinite(O[t, j]) or O[t, j] <= 0 or not valid[t, j]:
                            ok.append((k, j, "停牌")); continue
                        if np.isfinite(U[t, j]) and O[t, j] >= U[t, j] - PRICE_EPS:
                            ok.append((k, j, "开盘涨停")); continue
                        g = gap[t, j]
                        if p["gap_cap"] is not None and np.isfinite(g) and g > p["gap_cap"]:
                            ok.append((k, j, "缺口过滤")); continue
                        if p["gap_floor"] is not None and np.isfinite(g) and g < p["gap_floor"]:
                            ok.append((k, j, "缺口过滤")); continue
                        if p["s_min"] is not None and not (S[prev, j] >= p["s_min"]):
                            ok.append((k, j, "20日均额不足")); continue
                        if p["rev_max"] is not None and np.isfinite(pct_rev[prev, j]) \
                                and pct_rev[prev, j] > p["rev_max"]:
                            ok.append((k, j, "反包幅度过大")); continue
                        if p["exclude_touch"] and P["touch_ns_prev"][prev, j]:
                            ok.append((k, j, "T-1触板未封")); continue
                        if p["allow_codes"] is not None and code not in p["allow_codes"]:
                            ok.append((k, j, "池外")); continue
                        if p["ztwin_max"] is not None and P["ztwin"][prev, j] > p["ztwin_max"]:
                            ok.append((k, j, "窗口涨停过多")); continue
                        if p["ztwin_min"] is not None and P["ztwin"][prev, j] < p["ztwin_min"]:
                            ok.append((k, j, "窗口涨停不足")); continue
                        if p["exclude_yizi"] and P["yizi"][prev, j]:
                            ok.append((k, j, "一字板剔除")); continue
                        ok.append((k, j, None))
                    buys = [(k, j) for k, j, why in ok if why is None]
                    if p["pick_min_gap_topN"]:
                        top = [x for x in buys if x[0] <= p["pick_min_gap_topN"]]
                        if top:
                            buys = [min(top, key=lambda x: gap[t, x[1]])]
                    # ---------- 当日买入只数 k ----------
                    n_pass = len(buys)
                    _jrec["可买数"] = n_pass
                    _ma = mf["ma20"][prev]
                    _dev = (mf["idx"][prev] / _ma - 1.0) if np.isfinite(_ma) and _ma > 0 else -9.0
                    if p["buy_plan"] == "tier":
                        _zero = (p["tier_zero_npass"] is not None and n_pass < p["tier_zero_npass"]
                                 and p["tier_zero_idx"] is not None and _dev < p["tier_zero_idx"])
                        if _zero:
                            k_buy = 0
                        else:
                            _strong = (_dev >= p["tier_idx"]) and (n_pass >= p["tier_npass"])
                            k_buy = p["max_new"] if _strong else (
                                p["max_new"] if p["max_new_weak"] is None else p["max_new_weak"])
                    else:
                        k_buy = p["max_new"]
                    if _rs == "probe":
                        if p["probe_min_cand"] is not None and n_pass < p["probe_min_cand"]:
                            k_buy = 0
                        else:
                            k_buy = min(k_buy, p["probe_max_new"])
                    _mp = p["max_pos"]
                    if p["boost_dev"] is not None and np.isfinite(_ma) and _ma > 0 \
                            and (_dev >= p["boost_dev"]) and p["boost_pos"]:
                        _mp = max(_mp, p["boost_pos"])
                    k_buy = max(0, min(k_buy, _mp - len(pos)))
                    _jrec["计划买入只数"] = k_buy
                    if k_buy == 0 and buys:
                        dec.append(dict(信号日=pd.Timestamp(dates[prev]).strftime("%Y-%m-%d"),
                                        执行日=day.strftime("%Y-%m-%d"), 排名=buys[0][0], 代码=codes[buys[0][1]],
                                        名称=names.get(codes[buys[0][1]], ""), 决策="跳过：信号强度档=不买"))
                    bought = 0
                    for k, j, why in ok:
                        if why is not None:
                            skipped[why] = skipped.get(why, 0) + 1
                            dec.append(dict(信号日=pd.Timestamp(dates[prev]).strftime("%Y-%m-%d"),
                                            执行日=day.strftime("%Y-%m-%d"), 排名=k, 代码=codes[j],
                                            名称=names.get(codes[j], ""), 分数=round(float(S[prev, j]), 4), 决策="跳过：" + why))
                    for k, j in buys:
                        if bought >= k_buy or len(pos) >= _mp:
                            dec.append(dict(信号日=pd.Timestamp(dates[prev]).strftime("%Y-%m-%d"),
                                            执行日=day.strftime("%Y-%m-%d"), 排名=k, 代码=codes[j],
                                            名称=names.get(codes[j], ""), 分数=round(float(S[prev, j]), 4), 决策="未尝试：当日只数已满"))
                            continue
                        if p["size_mode"] == "equity_frac" and p["slot_pct"]:
                            eq_now = eq_log[-1]["总权益"] if eq_log else INIT_CASH
                            _pct = p["slot_pct"] / k_buy if (p["sizing_split"] and k_buy > 0) else p["slot_pct"]
                            if p["rank_w"] is not None and k_buy == 2 and bought == 0:
                                _pct = p["slot_pct"] * p["rank_w"][0]
                            elif p["rank_w"] is not None and k_buy == 2 and bought == 1:
                                _pct = p["slot_pct"] * p["rank_w"][1]
                            if p["gap_size"] and np.isfinite(gap[t, j]) and gap[t, j] > p["gap_size_cut"]:
                                _pct *= p["gap_size_frac"]
                            if p["boost_dev"] is not None and np.isfinite(_ma) and _ma > 0 \
                                    and _dev >= p["boost_dev"]:
                                _pct *= p["boost_pct"]
                            if _rs == "probe":
                                _pct *= p["probe_pct"]
                            budget = min(cash, eq_now * _pct)
                        else:
                            budget = min(cash, p["slot_budget"])
                        px = O[t, j] * bs
                        sh = int(math.floor(budget / (px * LOT))) * LOT
                        while sh > 0:
                            gross = sh * px
                            fee = max(cmin, gross * comm) + gross * trans
                            if gross + fee <= budget + 1e-9:
                                break
                            sh -= LOT
                        if sh < LOT:
                            skipped["预算不足"] += 1
                            dec.append(dict(信号日=pd.Timestamp(dates[prev]).strftime("%Y-%m-%d"),
                                            执行日=day.strftime("%Y-%m-%d"), 排名=k, 代码=codes[j],
                                            名称=names.get(codes[j], ""), 分数=round(float(S[prev, j]), 4), 决策="跳过：预算不足一手"))
                            continue
                        gross = sh * px
                        fee_buy = max(cmin, gross * comm) + gross * trans
                        cash -= (gross + fee_buy)
                        rec = dict(代码=codes[j], 名称=names.get(codes[j], ""), 分数=round(float(S[prev, j]), 4),
                                   信号日=pd.Timestamp(dates[prev]).strftime("%Y-%m-%d"),
                                   买入日=day.strftime("%Y-%m-%d"), 买入价=round(px, 4), 股数=sh,
                                   买入金额=round(gross, 2), 买入费用=round(fee_buy, 2),
                                   信号排名=k, S20日均额万元=round(float(S[prev, j]) / 1e4, 2))
                        rec["缺口%"] = round(float(gap[t, j]) * 100, 2)
                        rec["试探仓"] = 1 if _rs == "probe" else 0
                        trades.append(rec)
                        pos[codes[j]] = dict(shares=sh, bt=t, buy_px=px, buy_gross=gross,
                                             buy_fee=fee_buy, j=j, rec=rec, div=0.0, delay=0)
                        dec.append(dict(信号日=pd.Timestamp(dates[prev]).strftime("%Y-%m-%d"),
                                        执行日=day.strftime("%Y-%m-%d"), 排名=k, 代码=codes[j],
                                        名称=names.get(codes[j], ""), 分数=round(float(S[prev, j]), 4), 决策=f"买入：{sh}股@{px:.4f}"))
                        bought += 1
                        acted = True
                        if bought >= k_buy:
                            break
                    if not acted and buys:
                        days_no_trade += 1
            if not js:
                skipped["无候选"] += 1

        # ---------- 每日门控日志（可选，只读） ----------
        if p.get("journal") is not None:
            _ma = mf["ma20"][t] if mf is not None else np.nan
            _ix = mf["idx"][t] if mf is not None else np.nan
            p["journal"].append(dict(
                执行日=day.strftime("%Y-%m-%d"),
                信号日=_jrec.get("信号日", ""),
                指数=round(float(_ix), 4) if np.isfinite(_ix) else None,
                MA20=round(float(_ma), 4) if np.isfinite(_ma) else None,
                偏离MA20=round(float(_ix / _ma - 1), 5) if (np.isfinite(_ix) and np.isfinite(_ma) and _ma > 0) else None,
                市场档位={"blocked": "禁止开仓", "probe": "试探档", "normal": "正常档"}.get(_jrec.get("市场档位"), "未触发"),
                原始候选数=_jrec.get("原始候选数", 0),
                可买候选数=_jrec.get("可买数", 0),
                计划买入只数=_jrec.get("计划买入只数", 0),
                当日持仓数=len(pos),
                现金=round(cash, 2),
            ))

        # ---------- 收盘：分红 ----------
        if t > 0:
            for code, q in pos.items():
                j = q["j"]
                if SG["F"][t, j] > SG["F"][t - 1, j] * (1 + 1e-9) and np.isfinite(C[t - 1, j]) \
                        and np.isfinite(SG["preclose"][t, j]):
                    dv = q["shares"] * (C[t - 1, j] - SG["preclose"][t, j])
                    if dv > 1e-6:
                        cash += dv
                        q["div"] += dv

        # ---------- 收盘：卖出 ----------
        for code in list(pos.keys()):
            q = pos[code]
            j = q["j"]
            held = t - q["bt"]
            if p["exit_mode"] == "t1_close" and held == 0:
                if np.isfinite(C[t, j]) and valid[t, j] and not DN[t, j]:
                    px = C[t, j] * ss
                    gross = q["shares"] * px
                    fee_sell = max(cmin, gross * comm) + gross * trans + gross * stamp
                    cash += gross - fee_sell
                    cost = q["buy_gross"] + q["buy_fee"]
                    q["rec"].update({"卖出日": day.strftime("%Y-%m-%d"), "卖出价": round(px, 4),
                                     "卖出金额": round(gross, 2), "卖出费用": round(fee_sell, 2),
                                     "印花税": round(gross * stamp, 2),
                                     "净盈亏": round(gross - fee_sell + q["div"] - cost, 2),
                                     "收益率%": round((gross - fee_sell + q["div"] - cost) / cost * 100, 3),
                                     "持有交易日": 1, "延期退出天数": 0, "期间分红": round(q["div"], 2)})
                    del pos[code]
                continue
            if p["exit_mode"] == "t2_open" and held == 1:
                if np.isfinite(O[t, j]) and valid[t, j] and not (np.isfinite(U[t, j]) and O[t, j] >= U[t, j] - PRICE_EPS) and not (np.isfinite(DN[t, j]) and O[t, j] <= (SG["preclose"][t, j] * 0.9) + 1e-3):
                    px = O[t, j] * ss
                    gross = q["shares"] * px
                    fee_sell = max(cmin, gross * comm) + gross * trans + gross * stamp
                    cash += gross - fee_sell
                    cost = q["buy_gross"] + q["buy_fee"]
                    q["rec"].update({"卖出日": day.strftime("%Y-%m-%d"), "卖出价": round(px, 4),
                                     "卖出金额": round(gross, 2), "卖出费用": round(fee_sell, 2),
                                     "印花税": round(gross * stamp, 2),
                                     "净盈亏": round(gross - fee_sell + q["div"] - cost, 2),
                                     "收益率%": round((gross - fee_sell + q["div"] - cost) / cost * 100, 3),
                                     "持有交易日": 2, "延期退出天数": 0, "期间分红": round(q["div"], 2)})
                    del pos[code]
                continue
            if held < 1:
                if p["stop_open"] and p["stop_t1"] is not None and np.isfinite(O[t, j]) and O[t, j] > 0 \
                        and not DN[t, j] and O[t, j] / q["buy_px"] - 1.0 < p["stop_t1"]:
                    px = O[t, j] * ss
                    gross = q["shares"] * px
                    fee_sell = max(cmin, gross * comm) + gross * trans + gross * stamp
                    cash += gross - fee_sell
                    cost = q["buy_gross"] + q["buy_fee"]
                    q["rec"].update({"卖出日": day.strftime("%Y-%m-%d"), "卖出价": round(px, 4),
                                     "卖出金额": round(gross, 2), "卖出费用": round(fee_sell, 2),
                                     "印花税": round(gross * stamp, 2),
                                     "净盈亏": round(gross - fee_sell + q["div"] - cost, 2),
                                     "收益率%": round((gross - fee_sell + q["div"] - cost) / cost * 100, 3),
                                     "持有交易日": 1, "延期退出天数": q["delay"], "期间分红": round(q["div"], 2),
                                     "止损": "T+1开盘止损"})
                    del pos[code]
                    continue
                # 可选：买入当日收盘止损
                if p["stop_t1"] is not None and np.isfinite(C[t, j]) and not DN[t, j]:
                    r = C[t, j] / q["buy_px"] - 1.0
                    if r < p["stop_t1"]:
                        px = C[t, j] * ss
                        gross = q["shares"] * px
                        fee_sell = max(cmin, gross * comm) + gross * trans + gross * stamp
                        cash += gross - fee_sell
                        cost = q["buy_gross"] + q["buy_fee"]
                        q["rec"].update({"卖出日": day.strftime("%Y-%m-%d"), "卖出价": round(px, 4),
                                         "卖出金额": round(gross, 2), "卖出费用": round(fee_sell, 2),
                                         "印花税": round(gross * stamp, 2),
                                         "净盈亏": round(gross - fee_sell + q["div"] - cost, 2),
                                         "收益率%": round((gross - fee_sell + q["div"] - cost) / cost * 100, 3),
                                         "持有交易日": 1, "延期退出天数": 0, "期间分红": round(q["div"], 2),
                                         "止损": "T+1收盘止损"})
                        del pos[code]
                continue
            if not np.isfinite(C[t, j]) or not valid[t, j]:
                q["delay"] += 1
                continue
            if DN[t, j]:
                q["delay"] += 1
                continue
            # 上传手册「配置1」：计划卖出日收盘涨停 → 不卖，顺延（默认最多 3 次）
            can_ext = (p["max_hold_days"] is None) or (held + 1 < p["max_hold_days"])
            at_limit = np.isfinite(U[t, j]) and abs(C[t, j] - U[t, j]) < PRICE_EPS
            big_win = (p["extend_profit"] is not None) and (C[t, j] / q["buy_px"] - 1.0 > p["extend_profit"])
            if p["extend_limit"] and can_ext and q.get("ext", 0) < p["max_extend"] \
                    and (at_limit or big_win):
                q["ext"] = q.get("ext", 0) + 1
                continue
            if p["exit_px_mode"] == "open" and np.isfinite(O[t, j]) and O[t, j] > 0:
                px = O[t, j] * ss
            else:
                px = C[t, j] * ss
            gross = q["shares"] * px
            fee_sell = max(cmin, gross * comm) + gross * trans + gross * stamp
            cash += gross - fee_sell
            cost = q["buy_gross"] + q["buy_fee"]
            q["rec"].update({"卖出日": day.strftime("%Y-%m-%d"), "卖出价": round(px, 4),
                             "卖出金额": round(gross, 2), "卖出费用": round(fee_sell, 2),
                             "印花税": round(gross * stamp, 2),
                             "净盈亏": round(gross - fee_sell + q["div"] - cost, 2),
                             "收益率%": round((gross - fee_sell + q["div"] - cost) / cost * 100, 3),
                             "持有交易日": held + 1, "延期退出天数": q["delay"],
                             "涨停顺延次数": q.get("ext", 0), "期间分红": round(q["div"], 2)})
            del pos[code]

        # ---------- 估值 ----------
        mv = 0.0
        for code, q in pos.items():
            j = q["j"]
            px = C[t, j] if np.isfinite(C[t, j]) else last_px.get(code, q["buy_px"])
            last_px[code] = px
            mv += q["shares"] * px
        eq_log.append(dict(日期=day.strftime("%Y-%m-%d"), 现金=round(cash, 2),
                           持仓市值=round(mv, 2), 总权益=round(cash + mv, 2), 持仓数=len(pos)))

    for code, q in pos.items():
        q["rec"]["卖出日"] = "未平仓(期末)"
        q["rec"]["净盈亏"] = round(q["shares"] * last_px.get(code, q["buy_px"]) + q["div"]
                                   - q["buy_gross"] - q["buy_fee"], 2)
    eq = pd.DataFrame(eq_log)
    m = metrics(eq, trades)
    m["跳过统计"] = skipped
    return dict(trades=pd.DataFrame(trades), equity=eq, metrics=m, dec=pd.DataFrame(dec))
