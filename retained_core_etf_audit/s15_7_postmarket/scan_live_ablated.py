# -*- coding: utf-8 -*-
"""
Universal Daily Post-Market Live Scanner (Ablated 10cm MB-Alpha Pro 21F + 20cm IC-Alpha Pro +vr60)
Auto-detects latest trading date from local TDX (or accepts YYYY-MM-DD arg).
Also checks prior-day candidates' actual open/close fill & intraday PnL if provided.
"""
import os, sys, json, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

OUT_DIR  = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(OUT_DIR))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from repo_paths import TDX_VIPDOC

TDX_BASE = str(TDX_VIPDOC)
MB_DIR   = os.path.join(REPO_ROOT, "mb_alpha_new")
IC_JSON  = os.path.join(REPO_ROOT, "ic_alpha_new", "ic_alpha_pro_results.json")

sys.path.insert(0, os.path.join(REPO_ROOT, "v42_backtest_opt"))
from run_v42_tdx_opt import load_tdx_mainboard

TDX_DTYPE = np.dtype([
    ("date", "<u4"), ("open", "<u4"), ("high", "<u4"), ("low", "<u4"),
    ("close", "<u4"), ("amount", "<f4"), ("vol", "<u4"), ("res", "<u4"),
])

def load_tdx_day(c6):
    mkt = "sh" if c6.startswith(("6", "5")) else "sz"
    fp = os.path.join(TDX_BASE, mkt, "lday", f"{mkt}{c6}.day")
    if not os.path.exists(fp): return None
    a = np.fromfile(fp, dtype=TDX_DTYPE)
    if len(a) < 65: return None
    c = a["close"] / 100.0
    o = a["open"] / 100.0
    h = a["high"] / 100.0
    l = a["low"] / 100.0
    amt = a["amount"].astype(np.float64)
    vol = a["vol"].astype(np.float64)
    # Auto-normalize TDX volume unit anomalies (e.g. STAR 688x switching shares/lots or overflow):
    # If implied VWAP = amt / vol deviates >30% from close, normalize vol using amt / close!
    vwap_raw = np.where(vol > 0, amt / vol, np.nan)
    bad_v = (~np.isfinite(vwap_raw)) | (vwap_raw < c * 0.7) | (vwap_raw > c * 1.3)
    # Try *100 (lots -> shares) first
    vwap_100 = np.where(vol > 0, amt / (vol * 100.0), np.nan)
    is_lots = bad_v & np.isfinite(vwap_100) & (vwap_100 >= c * 0.7) & (vwap_100 <= c * 1.3)
    vol_clean = np.where(is_lots, vol * 100.0, np.where(bad_v & (c > 0), amt / c, vol))
    return pd.DataFrame({
        "date": [f"{d//10000:04d}-{(d//100)%100:02d}-{d%100:02d}" for d in a["date"]],
        "o": o, "h": h, "l": l, "c": c, "a": amt, "v": vol_clean,
    })

def idx_info(rel):
    raw = open(os.path.join(TDX_BASE, rel), "rb").read()
    a = np.frombuffer(raw[:(len(raw)//32)*32], dtype="<i4").reshape(-1, 8)
    dts = [f"{d//10000:04d}-{(d//100)%100:02d}-{d%100:02d}" for d in a[:, 0]]
    c = a[:, 4] / 100.0
    ma20 = pd.Series(c).rolling(20).mean().values
    chg = (c[-1] / c[-2] - 1.0) * 100
    return dts[-1], c[-1], ma20[-1], (c[-1] / ma20[-1] - 1.0) * 100, chg

d_zz, c_zz, m_zz, b_zz, chg_zz = idx_info(os.path.join("sh", "lday", "sh000852.day"))
d_sh, c_sh, m_sh, b_sh, chg_sh = idx_info(os.path.join("sh", "lday", "sh000001.day"))
TODAY = sys.argv[1] if len(sys.argv) > 1 else d_zz
TODAY_COMPACT = TODAY.replace("-", "")

print(f"=== 0. 指数门控状态 ({TODAY} 收盘) ===")
print(f"  中证1000 (sh000852): {c_zz:.2f} ({chg_zz:+.2f}%) vs MA20={m_zz:.2f} ({b_zz:+.2f}%) -> {'OPEN (门控开启)' if c_zz>=m_zz else 'CLOSED (门控关闭)'}")
print(f"  上证指数 (sh000001): {c_sh:.2f} ({chg_sh:+.2f}%) vs MA20={m_sh:.2f} ({b_sh:+.2f}%) -> {'OPEN (门控开启)' if c_sh>=m_sh else 'CLOSED (门控关闭)'}")

# Quick recap of yesterday's (2026-12-01) picks on today (2026-12-02)
if TODAY == "2026-12-02":
    print("\n=== 昨日 (12-01) 入选标的今日 (12-02) 实际走势复核 ===")
    for c6, nm, rule in [
        ("002976", "瑞玛精密", "10cm限价<=14.61"),
        ("603918", "金桥信息", "10cm限价<=8.83"),
        ("688195", "腾景科技", "20cm开盘买"),
        ("688592", "司南导航", "20cm开盘买"),
    ]:
        dfk = load_tdx_day(c6)
        if dfk is not None and dfk["date"].iloc[-1] == "2026-12-02":
            prev_c = dfk["c"].iloc[-2]
            o, h, l, c = dfk["o"].iloc[-1], dfk["h"].iloc[-1], dfk["l"].iloc[-1], dfk["c"].iloc[-1]
            ogap = (o / prev_c - 1) * 100
            oc_r = (c / o - 1) * 100
            chg = (c / prev_c - 1) * 100
            fill = "✓成交" if ("20cm" in rule or o <= prev_c + 1e-6) else "✗高开未成交"
            print(f"  {c6} {nm:6s} [{rule:14s}] -> 开={o:6.2f}({ogap:+5.2f}%) 收={c:6.2f}({chg:+5.2f}%) | 开->收={oc_r:+5.2f}% | {fill}")

# ==============================================================================
# 1. 10cm MB-Alpha Pro (21F Ablated vs 19F Baseline)
# ==============================================================================
P, F, ST, TS, dates_np, codes, names, ipo_dates = load_tdx_mainboard()
date_strs = [str(d) for d in dates_np]
T, N = P["close"].shape
t_today = date_strs.index(TODAY)

xs_meta = json.load(open(os.path.join(MB_DIR, "mb_xs_5y_results.json"), "r", encoding="utf-8"))
w_xs_19 = xs_meta["w_xs"]

O, H, L, C, V, A = P["open"], P["high"], P["low"], P["close"], P["volume"], P["amount"]
prev_C = np.vstack([np.full((1, N), np.nan), C[:-1]])
ret = C / prev_C - 1.0
is_zt = (ret >= 0.098) & (C >= H - 0.005) & (ST == 0)
is_dt = (ret <= -0.098) & (C <= L + 0.005)
prev_zt = np.vstack([np.zeros((1, N), dtype=bool), is_zt[:-1]])
prev2_zt = np.vstack([np.zeros((2, N), dtype=bool), is_zt[:-2]])
prev3_zt = np.vstack([np.zeros((3, N), dtype=bool), is_zt[:-3]])

c_df, h_df, l_df, v_df, a_df, r_df = pd.DataFrame(C), pd.DataFrame(H), pd.DataFrame(L), pd.DataFrame(V), pd.DataFrame(A), pd.DataFrame(ret)
ma20 = c_df.rolling(20, min_periods=15).mean().values
ma60 = c_df.rolling(60, min_periods=45).mean().values
lo60 = l_df.rolling(60, min_periods=45).min().values
hi60 = h_df.rolling(60, min_periods=45).max().values
a_ma20 = a_df.rolling(20, min_periods=15).mean().values
v_ma60 = v_df.rolling(60, min_periods=30).mean().values
oc_ret = np.where(O > 0, C / O - 1.0, np.nan)
amp = np.where(prev_C > 0, (H - L) / prev_C, np.nan)
vwap = np.where(V > 0, A / V, np.nan)

FACTORS = {
    "log_amt": np.log1p(np.maximum(A, 0)/1e8),
    "max20": r_df.rolling(20, min_periods=15).max().values,
    "vol5": r_df.rolling(5, min_periods=4).std().values,
    "amp": amp,
    "amp20": pd.DataFrame(amp).rolling(20, min_periods=15).mean().values,
    "bias60": np.where(ma60>0, C/ma60-1.0, np.nan),
    "log_amt20": np.log1p(np.maximum(a_ma20, 0)/1e8),
    "vol20": r_df.rolling(20, min_periods=15).std().values,
    "bias20": np.where(ma20>0, C/ma20-1.0, np.nan),
    "id5": pd.DataFrame(oc_ret).rolling(5, min_periods=4).sum().values,
    "ret20": (c_df/c_df.shift(20)-1.0).values,
    "ret10": (c_df/c_df.shift(10)-1.0).values,
    "ret60": (c_df/c_df.shift(60)-1.0).values,
    "pos60": np.where(hi60>lo60, (C-lo60)/(hi60-lo60), np.nan),
    "log_px": np.log(np.maximum(C, 0.1)),
    "ret5": (c_df/c_df.shift(5)-1.0).values,
    "ret_pos_vol": pd.DataFrame(np.where(ret>0, A, -A)).rolling(10, min_periods=8).sum().values / np.maximum(a_df.rolling(10, min_periods=8).sum().values, 1.0),
    "min20": r_df.rolling(20, min_periods=15).min().values,
    "oc_ret": oc_ret,
    "vwap_bias": np.where(vwap > 0, C / vwap - 1.0, np.nan),
    "vr60": np.where(v_ma60 > 0, V / v_ma60, np.nan),
}

orig_abs_sum = sum(abs(v) for v in w_xs_19.values())
avg_orig_w = orig_abs_sum / len(w_xs_19)
w_xs_21 = dict(w_xs_19)
w_xs_21["vwap_bias"] = -1.0 * avg_orig_w * (0.204 / 0.3)
w_xs_21["vr60"]      = -1.0 * avg_orig_w * (0.236 / 0.3)
s21 = sum(abs(v) for v in w_xs_21.values())
w_xs_21 = {k: v * (orig_abs_sum / s21) for k, v in w_xs_21.items()}

mk = (ST[t_today] == 0) & (C[t_today] >= 3.0) & (A[t_today] >= 5e7) & (~np.isnan(C[t_today]))
sc19_day = np.full(N, np.nan)
sc21_day = np.full(N, np.nan)
s19_v = np.zeros(mk.sum()); s21_v = np.zeros(mk.sum())
for fn, w in w_xs_19.items():
    s19_v += w * (pd.Series(FACTORS[fn][t_today, mk]).rank(pct=True).fillna(0.5).values - 0.5)
for fn, w in w_xs_21.items():
    s21_v += w * (pd.Series(FACTORS[fn][t_today, mk]).rank(pct=True).fillna(0.5).values - 0.5)
sc19_day[mk] = s19_v
sc21_day[mk] = s21_v

is_w1 = prev_zt[t_today] & (~prev2_zt[t_today]) & (~is_zt[t_today]) & (~is_dt[t_today]) & (ST[t_today] == 0) & (C[t_today] >= 3.0) & (A[t_today] >= 5e7) & np.isfinite(ret[t_today]) & (np.abs(ret[t_today]) < 0.14)
is_w2 = prev2_zt[t_today] & (~prev3_zt[t_today]) & (~prev_zt[t_today]) & (~is_zt[t_today]) & (~is_dt[t_today]) & (ST[t_today] == 0) & (C[t_today] >= 3.0) & (A[t_today] >= 5e7) & np.isfinite(ret[t_today]) & (np.abs(ret[t_today]) < 0.14)

mb_rows = []
for pid, mask in [(1, is_w1), (2, is_w2)]:
    for j in np.where(mask)[0]:
        mb_rows.append(dict(
            code=codes[j], name=names.get(codes[j], codes[j]), pool=pid,
            close=float(C[t_today, j]), ret_pct=float(ret[t_today, j])*100,
            amt_yi=float(A[t_today, j]/1e8),
            sc21=float(sc21_day[j]), sc19=float(sc19_day[j]),
            vb_pct=float(FACTORS["vwap_bias"][t_today, j])*100,
            vr60=float(FACTORS["vr60"][t_today, j]),
            pos60=float(FACTORS["pos60"][t_today, j])*100,
        ))
mb_df = pd.DataFrame(mb_rows).sort_values("sc21", ascending=False) if mb_rows else pd.DataFrame()
n_pass = int((mb_df["sc21"] >= 0.08).sum()) if len(mb_df) else 0
print(f"\n=== 1. [10cm 系统] MB-Alpha Pro 消融升级版 ({TODAY} | 21F | 门槛 sc21>=0.08 | 明日静态限价 <= 今收) ===")
print(f"  今日主板洗盘池共 {len(mb_df)} 只，达到 sc21 >= 0.08 正式入选：{n_pass} 只")
if len(mb_df):
    for rk, (_, r) in enumerate(mb_df.head(10).iterrows(), 1):
        flag = "★正式入选" if r["sc21"] >= 0.08 else "  (未达0.08)"
        print(f"  #{rk:2d} {flag} {r['code']} {r['name']:6s} [洗{r['pool']}日] | sc21={r['sc21']:+.3f} (原19F={r['sc19']:+.3f}) | 今收={r['close']:6.2f} (明日限价<={r['close']:.2f}) | 今涨={r['ret_pct']:+5.2f}% 额={r['amt_yi']:5.2f}亿 | VWAP乖离={r['vb_pct']:+5.2f}% VR60={r['vr60']:.2f}x")

# ==============================================================================
# 2. 20cm IC-Alpha Pro (+vr60 Ablated vs Original)
# ==============================================================================
print(f"\n=== 2. [20cm 系统] IC-Alpha Pro 消融升级版 ({TODAY} | 纯20cm去毒龙虎榜 +vr60 | 不设低开上限) ===")
lhb_path = os.path.join(OUT_DIR, f"lhb_{TODAY_COMPACT}.json")
if not os.path.exists(lhb_path):
    print(f"  [WARN] {lhb_path} not found!")
else:
    lhb_raw = json.load(open(lhb_path, encoding="utf-8"))
    ev_rows, by_rows, sl_rows = lhb_raw["events"], lhb_raw["buy"], lhb_raw["sell"]
    print(f"  {TODAY} 龙虎榜数据: events={len(ev_rows)}, buy={len(by_rows)}, sell={len(sl_rows)}")
    if ev_rows and by_rows:
        ev_df = pd.DataFrame(ev_rows)
        ev_df["c6"] = ev_df["SECURITY_CODE"].astype(str).str.zfill(6)
        ev_df["is_multi"] = ev_df["EXPLANATION"].astype(str).str.contains("连续三个交易日|三个交易日", na=False)
        ev_agg = ev_df.groupby("c6", as_index=False).agg(
            name=("SECURITY_NAME_ABBR", "first"),
            chg=("CHANGE_RATE", lambda x: pd.to_numeric(x, errors="coerce").max()),
            to=("TURNOVERRATE", lambda x: pd.to_numeric(x, errors="coerce").max()),
            has_single=("is_multi", lambda x: float((~x).any())),
        )
        by_df = pd.DataFrame(by_rows)
        by_df["c6"] = by_df["SECURITY_CODE"].astype(str).str.zfill(6)
        by_df["buy"] = pd.to_numeric(by_df["BUY"], errors="coerce").fillna(0.0)
        by_df["sell"] = pd.to_numeric(by_df["SELL"], errors="coerce").fillna(0.0)
        by_df = by_df.drop_duplicates(subset=["c6", "OPERATEDEPT_NAME", "buy"])
        by_df["is_inst"]  = by_df["OPERATEDEPT_NAME"].astype(str).str.contains("机构专用", na=False)
        by_df["is_north"] = by_df["OPERATEDEPT_NAME"].astype(str).str.contains("深股通|沪股通", na=False)
        by_df["is_lhasa"] = by_df["OPERATEDEPT_NAME"].astype(str).str.contains("拉萨", na=False)
        by_df["inst_b"]  = np.where(by_df["is_inst"], by_df["buy"], 0.0)
        by_df["inst_s"]  = np.where(by_df["is_inst"], by_df["sell"], 0.0)
        by_df["north_b"] = np.where(by_df["is_north"], by_df["buy"], 0.0)
        by_df["b2"]      = by_df["buy"] ** 2
        by_agg = by_df.groupby("c6", as_index=False).agg(
            tot_buy5=("buy","sum"), tot_sell5_b=("sell","sum"), sum_b2=("b2","sum"), max_b1=("buy","max"),
            inst_cnt_b=("is_inst","sum"), inst_buy=("inst_b","sum"), inst_sell_b=("inst_s","sum"),
            north_buy=("north_b","sum"), lhasa_cnt=("is_lhasa","sum")
        )
        sl_df = pd.DataFrame(sl_rows) if sl_rows else pd.DataFrame(columns=["SECURITY_CODE","OPERATEDEPT_NAME","SELL"])
        if len(sl_df):
            sl_df["c6"] = sl_df["SECURITY_CODE"].astype(str).str.zfill(6)
            sl_df["sell"] = pd.to_numeric(sl_df["SELL"], errors="coerce").fillna(0.0)
            sl_df = sl_df.drop_duplicates(subset=["c6", "OPERATEDEPT_NAME", "sell"])
            sl_df["is_inst"] = sl_df["OPERATEDEPT_NAME"].astype(str).str.contains("机构专用", na=False)
            sl_df["inst_s"] = np.where(sl_df["is_inst"], sl_df["sell"], 0.0)
            sl_agg = sl_df.groupby("c6", as_index=False).agg(inst_cnt_s=("is_inst","sum"), inst_sell_s=("inst_s","sum"))
        else:
            sl_agg = pd.DataFrame(columns=["c6","inst_cnt_s","inst_sell_s"])

        lhb = ev_agg.merge(by_agg, on="c6", how="inner").merge(sl_agg, on="c6", how="left")
        lhb["inst_cnt_s"] = lhb["inst_cnt_s"].fillna(0).astype(int)
        lhb["inst_sell_s"] = lhb["inst_sell_s"].fillna(0.0)
        lhb = lhb[~lhb["name"].astype(str).str.contains("ST|退", na=False)]

        ic_meta = json.load(open(IC_JSON, "r", encoding="utf-8"))
        w_map_orig = dict(ic_meta["w_map"])
        orig_sum = sum(abs(v) for v in w_map_orig.values())
        avg_w = orig_sum / len(w_map_orig)
        w_map_vr = dict(w_map_orig)
        w_map_vr["f_vr60"] = -avg_w * (0.0555 / 0.04)
        s_vr = sum(abs(v) for v in w_map_vr.values())
        w_map_vr = {k: v * (orig_sum / s_vr) for k, v in w_map_vr.items()}

        w_map_2f = dict(w_map_orig)
        w_map_2f["f_vr60"] = -avg_w * (0.0555 / 0.04)
        w_map_2f["f_vwap_bias"] = -avg_w * (0.0445 / 0.04)
        s_2f = sum(abs(v) for v in w_map_2f.values())
        w_map_2f = {k: v * (orig_sum / s_2f) for k, v in w_map_2f.items()}

        lhb20 = lhb[lhb["c6"].str.startswith(("30", "688")) & (lhb["has_single"] == 1) & (lhb["lhasa_cnt"] == 0)].copy()
        c20_recs = []
        for _, r in lhb20.iterrows():
            dfk = load_tdx_day(r["c6"])
            if dfk is None or dfk["date"].iloc[-1] != TODAY: continue
            c = dfk["c"].values; o = dfk["o"].values; h = dfk["h"].values; l = dfk["l"].values; v = dfk["v"].values; a = dfk["a"].values
            if o[-1] >= h[-1] - 0.005 and l[-1] >= h[-1] - 0.005 and (c[-1]/c[-2]-1) >= 0.19: continue
            lo60 = l[-61:-1].min(); hi60 = h[-61:-1].max()
            pos60 = (c[-2]-lo60)/(hi60-lo60) if hi60 > lo60 else 0.5
            ma60 = c[-60:].mean(); ma60_bias = c[-1]/ma60 - 1.0
            ret5_pre = c[-2]/c[-7] - 1.0; ret20 = c[-1]/c[-21] - 1.0; ret60 = c[-1]/c[-61] - 1.0
            vr20 = v[-1] / v[-21:-1].mean() if v[-21:-1].mean() > 0 else 1.0
            vr60 = v[-1] / v[-60:].mean() if v[-60:].mean() > 0 else 1.0
            vwap_cur = a[-1] / v[-1] if v[-1] > 0 else c[-1]
            vwap_bias = c[-1] / vwap_cur - 1.0
            amt_rel20 = a[-1] / np.median(a[-21:-1]) if np.median(a[-21:-1]) > 0 else 1.0
            compact = 1.0 - (h[-1]-l[-1])/c[-2]
            is_n1 = float((c[-1] >= h[-2]-0.005) and (c[-2] < h[-2]-0.005))
            bh = 0
            for k in range(1, 6):
                if c[-k]/c[-k-1]-1 >= 0.195 and c[-k] >= h[-k]-0.005: bh += 1
                else: break
            tb = max(r["tot_buy5"], 1.0)
            c20_recs.append(dict(
                code=r["c6"], name=r["name"], close=c[-1], chg=r["chg"], amt_yi=a[-1]/1e8,
                inst_b_wan=r["inst_buy"]/1e4, inst_s_wan=(r["inst_sell_b"]+r["inst_sell_s"])/1e4,
                north_wan=r["north_buy"]/1e4,
                vr60=vr60, vb_pct=vwap_bias*100,
                f_inst_pure=r["inst_buy"]/tb if r["inst_sell_b"]==0 else 0.0,
                f_inst_net=(r["inst_buy"]-r["inst_sell_b"])/tb,
                f_inst_log=np.log1p(r["inst_buy"]/1e7),
                f_north_ratio=r["north_buy"]/tb,
                f_north_log=np.log1p(r["north_buy"]/1e7),
                f_no_lhasa=1.0, f_single_day=1.0,
                f_buy5_hhi=r["sum_b2"]/(tb**2), f_buy1_share=r["max_b1"]/tb,
                f_buy_net=(r["tot_buy5"]-r["tot_sell5_b"])/tb,
                f_to=r["to"], f_chg=r["chg"], f_pos60=pos60, f_ma60_bias=ma60_bias,
                f_ret5_pre=ret5_pre, f_ret20=ret20, f_ret60=ret60, f_vr20=vr20,
                f_vr60=vr60, f_vwap_bias=vwap_bias,
                f_amt_rel20=amt_rel20, f_log_amt=np.log1p(a[-1]/1e8), f_compact=compact,
                f_non_oneword=1.0, f_neg_bh=-float(bh), f_is_n1=is_n1, f_gap=0.0,
            ))

        if c20_recs:
            df20 = pd.DataFrame(c20_recs)
            for col_out, wm in [("sc_orig", w_map_orig), ("sc_vr60", w_map_vr), ("sc_2f", w_map_2f)]:
                s = np.zeros(len(df20))
                for fc, w in wm.items():
                    if fc in df20.columns:
                        s += w * (pd.Series(df20[fc].values).rank(pct=True).fillna(0.5).values - 0.5)
                df20[col_out] = s
            df20 = df20.sort_values("sc_vr60", ascending=False)
            print(f"  今日纯 20cm 去毒龙虎榜共 {len(df20)} 只（按消融升级版 +vr60 排序，Top 2 为明日重点候选）：")
            for rk, (_, r) in enumerate(df20.head(10).iterrows(), 1):
                tag = "★Top2候选" if rk <= 2 else "         "
                print(f"  #{rk:2d} {tag} {r['code']} {r['name']:6s} | +vr60分={r['sc_vr60']:+.3f} (+2F={r['sc_2f']:+.3f}, 原版={r['sc_orig']:+.3f}) | 收={r['close']:6.2f} 涨={r['chg']:+6.2f}% 额={r['amt_yi']:5.2f}亿 | VR60={r['vr60']:4.2f}x VWAP乖离={r['vb_pct']:+5.2f}% | 机构买={r['inst_b_wan']:6.0f}万 卖={r['inst_s_wan']:5.0f}万 北向={r['north_wan']:5.0f}万")
        else:
            print("  今日无 20cm 去毒龙虎榜标的。")
