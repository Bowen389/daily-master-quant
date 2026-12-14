# -*- coding: utf-8 -*-
"""V4.2 一键复现脚本
------------------------------------------------------------------
用法:
    python run_v42.py                 # 用 ./data 下的原始数据复现
    python run_v42.py --data DIR      # 指定数据目录
    python run_v42.py --rebuild       # 强制从原始 CSV 重建面板缓存（首次会自动触发）

输出目录 output/（不存在则创建）:
    01_逐笔交易_基准.csv      461 笔，基准费用口径
    02_逐笔交易_真实.csv      461 笔，真实费用口径
    03_每日净值_基准.csv      827 行
    04_每日净值_真实.csv      827 行
    05_每日候选与门控_明细.csv 逐候选：分数 / 排名 / 决策
    06_每日门控汇总.csv        逐日：指数、MA20、档位、候选数、下单数
    07_绩效指标.json          两种口径的全部指标 + 跳过统计
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import diag_core as dc          # noqa: E402
import variant_engine as ve     # noqa: E402

START, END = "2023-06-01", "2026-10-30"

# >>>>>>>>>>>>>>>>>>>> V4.2 基准配置（唯一权威副本） <<<<<<<<<<<<<<<<<<<<
V42_PARAMS = dict(
    gap_cap=0.08,            # 隔夜缺口上限 8%
    s_min=2e8,               # 20 日均额下限 2 亿元
    exclude_touch=True,      # 剔除 T-1 触板未封
    stop_t1=-0.05,           # T+1 收盘浮亏 -5% 止损
    ma20_min=0.0,            # 指数须站上 MA20
    extend_limit=True,       # 计划卖出日收盘涨停则顺延
    max_extend=3,            # 最多顺延 3 次
    size_mode="equity_frac", # 按当前权益比例下单
    sizing_split=True,       # 当日多只平分单仓预算
    buy_plan="tier",         # 按信号强度分档决定买几只
    tier_idx=-9,             # 强市判据 1：指数/MA20-1 >= -9%（恒真，留给后续调参）
    tier_npass=5,            # 强市判据 2：可买候选数 >= 5
    max_new=2,               # 强档每日最多买 2 只
    max_new_weak=1,          # 弱档每日最多买 1 只
    max_pos=3,               # 最多同时持仓 3 只
    slot_pct=0.4,            # 单仓 = 权益的 40%
    probe_dev=-0.02,         # 试探档：指数不低于 MA20×0.98
    probe_confirm=None,      # 试探档不设额外确认
    probe_pct=0.5,           # 试探仓 = 正常单仓的 50%
    probe_max_new=1,         # 试探日最多买 1 只
    probe_min_cand=3,        # 试探日要求可买候选 >= 3
)
# <<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<


def derive_exit_reason(df):
    """把引擎的退出字段翻译成人类可读的退出原因。"""
    def one(r):
        if isinstance(r.get("止损"), str) and r["止损"].strip():
            return "止损：" + r["止损"].strip()
        ext = int(r.get("涨停顺延次数") or 0)
        dly = int(r.get("延期退出天数") or 0)
        if ext > 0 and dly > 0:
            return f"计划到期（涨停顺延 {ext} 次 + 停牌/跌停顺延 {dly} 天）"
        if ext > 0:
            return f"计划到期（涨停顺延 {ext} 次）"
        if dly > 0:
            return f"计划到期（停牌/跌停顺延 {dly} 天）"
        return "计划到期（T+2 收盘）"
    df = df.copy()
    df.insert(df.columns.get_loc("止损") + 1, "退出原因", df.apply(one, axis=1))
    return df


def add_nav_curve(eq):
    eq = eq.copy()
    eq["净值"] = eq["总权益"] / eq["总权益"].iloc[0]
    eq["回撤%"] = (eq["净值"] / eq["净值"].cummax() - 1) * 100
    return eq


def to_jsonable(o):
    if isinstance(o, dict):
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--output", default=os.path.join(HERE, "output"))
    ap.add_argument("--rebuild", action="store_true", help="强制从原始 CSV 重建面板缓存")
    a = ap.parse_args()
    os.makedirs(a.output, exist_ok=True)

    print("[1/4] 载入行情与信号面板 ...")
    SG, dates, codes, names, uni = dc.get_all(a.data, rebuild=a.rebuild)
    mf_path = os.path.join(HERE, ".cache", "mf.npz")
    if os.path.exists(mf_path):
        mf = dict(np.load(mf_path))
    else:
        print("      市场特征缓存缺失，现算 ...")
        mf = dc.market_features(SG, dates)
        os.makedirs(os.path.dirname(mf_path), exist_ok=True)
        np.savez(mf_path, **mf)
    P = ve._prep(SG)
    print(f"      交易日 {len(dates)} 个 · 标的 {(SG['sig'] > 0).any(axis=0).sum()} 只有信号 · "
          f"区间 {str(pd.Timestamp(dates[0]))[:10]} ~ {str(pd.Timestamp(dates[-1]))[:10]}")

    out, journal = {}, {}
    for caliber in ("基准", "真实"):
        print(f"[2/4] 运行 V4.2（{caliber}费用口径）...")
        J = []
        r = ve.run_variant(SG, dates, codes, names, START, END, caliber,
                           mf=mf, P=P, journal=J, **V42_PARAMS)
        out[caliber] = r
        journal[caliber] = J
        m = r["metrics"]
        print(f"      收益 {m['累计收益率%']:.3f}% · 回撤 {m['最大回撤%']:.3f}% · "
              f"Sharpe {m['夏普比率']:.3f} · 交易 {m['交易次数(已平仓)']} 笔")

    print("[3/4] 落盘 ...")
    for caliber in ("基准", "真实"):
        r = out[caliber]
        tr = derive_exit_reason(pd.DataFrame(r["trades"]))
        tr.to_csv(os.path.join(a.output, f"0{1 if caliber == '基准' else 2}_逐笔交易_{caliber}.csv"),
                  index=False, encoding="utf-8-sig")
        eq = add_nav_curve(pd.DataFrame(r["equity"]))
        eq.to_csv(os.path.join(a.output, f"0{3 if caliber == '基准' else 4}_每日净值_{caliber}.csv"),
                  index=False, encoding="utf-8-sig")
        if caliber == "基准":
            dec = pd.DataFrame(r["dec"])
            dec["排名"] = dec["排名"].astype(int)
            dec.insert(dec.columns.get_loc("决策"), "决策类型", dec["决策"].str.split("：").str[0])
            dec.to_csv(os.path.join(a.output, "05_每日候选与门控_明细.csv"),
                       index=False, encoding="utf-8-sig")
            pd.DataFrame(journal["基准"]).to_csv(
                os.path.join(a.output, "06_每日门控汇总.csv"), index=False, encoding="utf-8-sig")

    print("[4/4] 写绩效指标 ...")
    metrics = {}
    for caliber in ("基准", "真实"):
        m = to_jsonable(out[caliber]["metrics"])
        metrics[caliber] = m
    metrics["配置"] = {k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
                      for k, v in V42_PARAMS.items()}
    metrics["区间"] = [START, END]
    with open(os.path.join(a.output, "07_绩效指标.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("\n完成。输出目录:", a.output)
    print("校验基准: 累计收益应 = 609.058%  最大回撤应 = -23.124%  Sharpe 应 = 1.891  交易 461 笔")


if __name__ == "__main__":
    main()
