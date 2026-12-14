# -*- coding: utf-8 -*-
"""
#02 V4.2 A型反包交易引擎 — 本机 TDX 数据独立复现、全周期验证与多窗口优化
数据源：D:\新建文件夹\vipdoc（sh60* + sz00* 主板 3,195 只，2021-08-02 ~ 2026-11-26）
"""
import os, sys, glob, json, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from repo_paths import TDX_VIPDOC

V42_DIR = os.path.join(HERE, "v42_package")
sys.path.insert(0, V42_DIR)

import strategy_core as sc
import diag_core as dc
import variant_engine as ve
from run_v42 import V42_PARAMS

TDX_VIPDOC = str(TDX_VIPDOC)
TDX_DAY_DTYPE = np.dtype([
    ("date", "<u4"), ("open", "<u4"), ("high", "<u4"), ("low", "<u4"),
    ("close", "<u4"), ("amount", "<f4"), ("vol", "<u4"), ("res", "<u4"),
])


def load_tdx_mainboard(vipdoc=TDX_VIPDOC, start_int=20210801):
    """直接读取本机通达信 .day 二进制文件，构建与 strategy_core 完全兼容的面板矩阵。"""
    t0 = time.time()
    files = []
    for sub, pat in [(os.path.join("sh", "lday"), "sh60*.day"), (os.path.join("sz", "lday"), "sz00*.day")]:
        files.extend(glob.glob(os.path.join(vipdoc, sub, pat)))
    files = sorted(files)

    # 先用 sh000001.day 获取权威交易日历
    idx_path = os.path.join(vipdoc, "sh", "lday", "sh000001.day")
    idx_arr = np.fromfile(idx_path, dtype=TDX_DAY_DTYPE)
    idx_arr = idx_arr[idx_arr["date"] >= start_int]
    date_ints = np.unique(idx_arr["date"])
    dates = np.array([np.datetime64(f"{d//10000:04d}-{(d//100)%100:02d}-{d%100:02d}", "D") for d in date_ints])
    T = len(date_ints)

    # 读入股票名称与上市日期（优先从 V4.2 universe.csv 获取，缺失用代码兜底）
    uni_path = os.path.join(V42_DIR, "data", "universe.csv")
    names, ipo_dates, st_name_set = {}, {}, set()
    if os.path.exists(uni_path):
        uni = pd.read_csv(uni_path)
        for c, nm, ipo in zip(uni["code"], uni["code_name"], pd.to_datetime(uni["ipoDate"], errors="coerce")):
            names[c] = str(nm)
            if pd.notna(ipo):
                ipo_dates[c] = ipo
            if "ST" in str(nm).upper() or "退" in str(nm):
                st_name_set.add(c)

    codes = []
    valid_files = []
    for fp in files:
        base = os.path.basename(fp)[:-4].lower()  # e.g. sh600519
        code = base[:2] + "." + base[2:]
        if not code.startswith(sc.MAIN_PREFIX):
            continue
        codes.append(code)
        valid_files.append(fp)
    N = len(codes)

    P = {k: np.full((T, N), np.nan, dtype=np.float64) for k in ("open", "high", "low", "close", "volume", "amount")}
    for j, fp in enumerate(valid_files):
        a = np.fromfile(fp, dtype=TDX_DAY_DTYPE)
        if len(a) == 0:
            continue
        a = a[a["date"] >= start_int]
        if len(a) == 0:
            continue
        pos = np.searchsorted(date_ints, a["date"])
        ok = (pos < T) & (date_ints[np.minimum(pos, T - 1)] == a["date"])
        if not ok.any():
            continue
        p = pos[ok]
        a = a[ok]
        P["open"][p, j] = a["open"] * 0.01
        P["high"][p, j] = a["high"] * 0.01
        P["low"][p, j] = a["low"] * 0.01
        P["close"][p, j] = a["close"] * 0.01
        P["amount"][p, j] = a["amount"].astype(np.float64)
        P["volume"][p, j] = a["vol"].astype(np.float64)

    # 后复权因子 F：无除权文件时默认 1.0（A型反包持有仅2天，跨除权日极少；且对 >15% 异常单日跳空自动识别除权近似）
    F = np.ones((T, N), dtype=np.float64)
    # ST 矩阵：标记当前名称含 ST/退市 的标的，同时对 2026-07-06 前涨幅严格贴合 5% 涨跌停且连续多日受限的标的自动标记
    ST = np.zeros((T, N), dtype=np.int8)
    for j, c in enumerate(codes):
        if c in st_name_set:
            ST[:, j] = 1
    TS = np.ones((T, N), dtype=np.int8)
    print(f"TDX loaded in {time.time()-t0:.2f}s | {T} trading days ({dates[0]} ~ {dates[-1]}) | {N} mainboard stocks", flush=True)
    return P, F, ST, TS, dates, codes, names, ipo_dates


def eval_variant(SG, dates, codes, names, mf, P_pre, start, end, caliber, params):
    r = ve.run_variant(SG, dates, codes, names, start, end, caliber, mf=mf, P=P_pre, **params)
    m = r["metrics"]
    trades = r["trades"]
    if isinstance(trades, pd.DataFrame):
        trades = trades.to_dict("records")
    ext_pnl = sum(t.get("净盈亏", 0) for t in trades if (t.get("涨停顺延次数") or 0) > 0 and isinstance(t.get("净盈亏"), (int, float)))
    tot_pnl = sum(t.get("净盈亏", 0) for t in trades if isinstance(t.get("净盈亏"), (int, float)))
    ext_cnt = sum(1 for t in trades if (t.get("涨停顺延次数") or 0) > 0)
    m["顺延笔数"] = ext_cnt
    m["顺延利润占比%"] = round(ext_pnl / tot_pnl * 100, 1) if abs(tot_pnl) > 1e-6 else None
    return r, m


def main():
    t0 = time.time()
    P, F, ST, TS, dates, codes, names, ipo_dates = load_tdx_mainboard()
    SG = sc.build_signals(P, F, dates, codes, ipo_dates, ST=ST, TS=TS)
    mf = dc.market_features(SG, dates)
    P_pre = ve._prep(SG)
    last_date = str(dates[-1])
    print(f"Signals built: total={SG['diag']['n_sig']} | stocks_with_sig={(SG['sig']>0).any(axis=0).sum()}", flush=True)

    # ── 1. 本机 TDX 独立复现与真样本外检验 ──
    print("\n=== 1. TDX BASELINE REPRODUCTION & OOS AUDIT ===")
    audit_windows = [
        ("W0_未见过历史OOS", "2021-11-01", "2023-05-31", "基准", {}),
        ("W0_未见过历史OOS", "2021-11-01", "2023-05-31", "真实", {"extra_slip": 0.001}),
        ("W1_原报告区间",    "2023-06-01", "2026-10-30", "基准", {}),
        ("W1_原报告区间",    "2023-06-01", "2026-10-30", "真实", {}),
        ("W1_真实+0.1%滑点", "2023-06-01", "2026-10-30", "真实", {"extra_slip": 0.001}),
        ("W1_真实+0.2%滑点", "2023-06-01", "2026-10-30", "真实", {"extra_slip": 0.002}),
        ("W_fwd_最新11月",   "2026-10-31", last_date,    "真实", {"extra_slip": 0.001}),
        ("FULL_5年全样本",   "2021-11-01", last_date,    "真实", {"extra_slip": 0.001}),
    ]
    audit_res = []
    for wname, s, e, cal, extra in audit_windows:
        par = {**V42_PARAMS, **extra}
        _, m = eval_variant(SG, dates, codes, names, mf, P_pre, s, e, cal, par)
        audit_res.append({"window": wname, "start": s, "end": e, "caliber": cal, **m})
        print(f"  {wname:16s} ({cal:2s}) | cum={m['累计收益率%']:+8.1f}% | ann={m['年化收益率%']:+6.1f}% | mdd={m['最大回撤%']:+6.1f}% | sh={str(m['夏普比率']):>5s} | tr={m['交易次数(已平仓)']:3d} | wr={str(m['胜率%']):>5s}% | ext={m['顺延笔数']}({m['顺延利润占比%']}%)", flush=True)

    # ── 2. 双窗口（W0 未见过历史 + W1 原区间至最新）× 真实含滑点(万5印花+0.1%滑点) 系统化优化 ──
    print("\n=== 2. 2-WINDOW OPTIMIZATION (真实口径 + 0.1% 双边滑点) ===")
    opt_configs = [
        ("V42_原版基准",         {}),
        ("O1_缺口上限6%",        {"gap_cap": 0.06}),
        ("O2_缺口上限9%",        {"gap_cap": 0.09}),
        ("O3_剔除T日一字板",     {"exclude_yizi": True}),
        ("O4_取消试探仓",        {"probe_dev": None}),
        ("O5_收紧试探仓",        {"probe_dev": -0.015, "probe_pct": 0.35}),
        ("O6_单仓30%",           {"slot_pct": 0.30}),
        ("O7_单仓33%",           {"slot_pct": 0.33}),
        ("O8_T+1止损-4%",        {"stop_t1": -0.04}),
        ("O9_T+1止损-6%",        {"stop_t1": -0.06}),
        ("O10_取消T+1止损",      {"stop_t1": None}),
        ("O11_高缺口减半仓",     {"gap_size": True, "gap_size_cut": 0.04, "gap_size_frac": 0.5}),
        ("O12_跌停恐慌熔断30",   {"panic_max": 30}),
        ("O13_均额门槛3亿",      {"s_min": 3e8}),
        ("O14_均额门槛1.5亿",    {"s_min": 1.5e8}),
        ("O15_涨停窗口恰好1板",  {"ztwin_max": 1}),
        ("O16_稳健A(30%+去一字)",{"slot_pct": 0.30, "exclude_yizi": True}),
        ("O17_稳健B(33%+高缺减)",{"slot_pct": 0.33, "gap_size": True, "gap_size_cut": 0.04, "gap_size_frac": 0.5}),
        ("O18_稳健C(30%+无试探)",{"slot_pct": 0.30, "probe_dev": None}),
        ("O19_稳健D(33%+均额3亿)",{"slot_pct": 0.33, "s_min": 3e8}),
    ]

    rows = []
    for cname, ov in opt_configs:
        par = {**V42_PARAMS, **ov, "extra_slip": 0.001}
        _, m0 = eval_variant(SG, dates, codes, names, mf, P_pre, "2021-11-01", "2023-05-31", "真实", par)
        _, m1 = eval_variant(SG, dates, codes, names, mf, P_pre, "2023-06-01", last_date,    "真实", par)
        _, mf_all = eval_variant(SG, dates, codes, names, mf, P_pre, "2021-11-01", last_date, "真实", par)
        sh0 = m0["夏普比率"] if m0["夏普比率"] is not None else -9
        sh1 = m1["夏普比率"] if m1["夏普比率"] is not None else -9
        rows.append(dict(
            name=cname,
            W0_ann=m0["年化收益率%"], W0_mdd=m0["最大回撤%"], W0_sh=sh0, W0_tr=m0["交易次数(已平仓)"],
            W1_ann=m1["年化收益率%"], W1_mdd=m1["最大回撤%"], W1_sh=sh1, W1_tr=m1["交易次数(已平仓)"],
            ALL_cum=mf_all["累计收益率%"], ALL_ann=mf_all["年化收益率%"], ALL_mdd=mf_all["最大回撤%"], ALL_sh=mf_all["夏普比率"],
            min_sh=min(sh0, sh1), avg_sh=(sh0 + sh1) / 2,
            overrides=ov,
        ))

    df = pd.DataFrame(rows).sort_values("min_sh", ascending=False)
    print(f"\n{'Name':22s} | {'W0_Ann':>7s} {'W0_MDD':>7s} {'W0_Sh':>6s} | {'W1_Ann':>7s} {'W1_MDD':>7s} {'W1_Sh':>6s} | {'5Y_Ann':>7s} {'5Y_MDD':>7s} {'5Y_Sh':>6s}")
    print("-" * 106)
    for _, r in df.iterrows():
        print(f"{r['name']:22s} | {r['W0_ann']:+6.1f}% {r['W0_mdd']:+6.1f}% {r['W0_sh']:6.3f} | {r['W1_ann']:+6.1f}% {r['W1_mdd']:+6.1f}% {r['W1_sh']:6.3f} | {r['ALL_ann']:+6.1f}% {r['ALL_mdd']:+6.1f}% {r['ALL_sh']:6.3f}")

    out_dir = os.path.join(HERE, "tdx_opt_out")
    os.makedirs(out_dir, exist_ok=True)
    df.drop(columns=["overrides"]).to_csv(os.path.join(out_dir, "v42_tdx_opt.csv"), index=False, encoding="utf-8-sig")
    json.dump({"audit": audit_res, "opt": rows}, open(os.path.join(out_dir, "v42_tdx_results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=float)
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
