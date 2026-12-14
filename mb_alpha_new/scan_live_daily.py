# -*- coding: utf-8 -*-
"""
Unified Daily Live Signal Scanner for ALL 7 Portfolio Engines + Yesterday Performance Recap
Usage: python scan_live_daily.py 2026-12-01
"""
import os, sys, json, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

TARGET_DT = sys.argv[1] if len(sys.argv) > 1 else '2026-12-01'
TAG = TARGET_DT.replace('-', '')[4:]  # e.g. '1201'

MB_DIR   = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(MB_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from repo_paths import TDX_VIPDOC

TDX_BASE = str(TDX_VIPDOC)
IC_JSON  = os.path.join(REPO_ROOT, 'ic_alpha_new', 'ic_alpha_pro_results.json')
XS_JSON  = os.path.join(MB_DIR, 'mb_xs_5y_results.json')
ETF_POOL = os.path.join(REPO_ROOT, 's9_backtest_opt', 's9_strategy_20261105', 'static_pool_full.json')

sys.path.insert(0, os.path.join(REPO_ROOT, 'v42_backtest_opt', 'v42_package'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'v42_backtest_opt'))
sys.path.insert(0, os.path.join(REPO_ROOT, 's13_s18_opt'))
import strategy_core as sc
from run_v42_tdx_opt import load_tdx_mainboard
from run_13_s13_s18_tdx import build_s18_matrices

def load_tdx_day(c6):
    mkt = 'sh' if c6.startswith(('6', '5')) else 'sz'
    fp = os.path.join(TDX_BASE, mkt, 'lday', f'{mkt}{c6}.day')
    if not os.path.exists(fp): return None
    raw = open(fp, 'rb').read()
    a = np.frombuffer(raw[:(len(raw)//32)*32], dtype='<i4').reshape(-1, 8)
    if len(a) < 65: return None
    div = 1000.0 if c6.startswith(('5', '1')) else 100.0
    return pd.DataFrame({
        'date': [f'{d//10000:04d}-{(d//100)%100:02d}-{d%100:02d}' for d in a[:, 0]],
        'o': a[:, 1]/div, 'h': a[:, 2]/div, 'l': a[:, 3]/div, 'c': a[:, 4]/div,
        'a': np.frombuffer(raw[:(len(raw)//32)*32], dtype='<f4').reshape(-1, 8)[:, 5].astype(float),
        'v': a[:, 6].astype(float),
    })

def idx_info(rel):
    raw = open(os.path.join(TDX_BASE, rel), 'rb').read()
    a = np.frombuffer(raw[:(len(raw)//32)*32], dtype='<i4').reshape(-1, 8)
    dts = [f'{d//10000:04d}-{(d//100)%100:02d}-{d%100:02d}' for d in a[:, 0]]
    c = a[:, 4]/100.0
    ma20 = pd.Series(c).rolling(20).mean().values
    return dts[-1], c[-1], ma20[-1], (c[-1]/ma20[-1]-1)*100, (c[-1]/c[-2]-1)*100

d_zz, c_zz, m_zz, b_zz, r_zz = idx_info(os.path.join('sh', 'lday', 'sh000852.day'))
d_sh, c_sh, m_sh, b_sh, r_sh = idx_info(os.path.join('sh', 'lday', 'sh000001.day'))
print(f"=== 0. INDEX GATE STATUS ({d_zz}) ===")
print(f"  中证1000 (sh000852): {c_zz:.2f} ({r_zz:+.2f}%) vs MA20={m_zz:.2f} ({b_zz:+.2f}%) -> {'OPEN (门控保持开启!)' if c_zz>=m_zz else 'CLOSED (门控关闭!)'}")
print(f"  上证指数 (sh000001): {c_sh:.2f} ({r_sh:+.2f}%) vs MA20={m_sh:.2f} ({b_sh:+.2f}%) -> {'OPEN' if c_sh>=m_sh else 'CLOSED'}")

# Quick recap of yesterday (11/30) picks on 12/01
print(f"\n=== 0b. 昨日(11/30)候选今日({TARGET_DT})实际开盘与表现复盘 ===")
yest = [
    ('MB-Alpha', '600561', '江西长运'), ('MB-Alpha', '002492', '恒基达鑫'),
    ('IC-20cm#1', '300567', '精测电子'), ('IC-20cm#2', '300115', '长盈精密'),
    ('IC-20cm#3', '301550', '斯菱智驱'), ('IC-20cm#5', '688195', '腾景科技'),
    ('23-B2#1', '603516', '淳中科技'), ('23-B2#2', '600367', '红星发展'), ('23-B2#3', '002902', '铭普光磁'),
]
for tag, c6, nm in yest:
    dfk = load_tdx_day(c6)
    if dfk is None or dfk['date'].iloc[-1] != TARGET_DT: continue
    pc = dfk['c'].iloc[-2]; o = dfk['o'].iloc[-1]; c = dfk['c'].iloc[-1]
    gap = (o/pc - 1)*100; chg = (c/pc - 1)*100; oc = (c/o - 1)*100
    print(f"  [{tag:9s}] {c6} {nm:6s} | 竞价缺口={gap:+6.2f}% | 今日收盘={chg:+6.2f}% | 开盘买日内={oc:+6.2f}%")

# Load LHB JSONs (support multiple pages!)
def load_lhb_pages(prefix):
    rows = []
    for p in ['', '1', '2']:
        fp = os.path.join(MB_DIR, f'lhb_{TAG}_{prefix}{p}.json')
        if not os.path.exists(fp): continue
        try:
            j = json.load(open(fp, 'r', encoding='utf-8-sig'))
            d = j.get('result', {}).get('data', []) if isinstance(j, dict) else []
            if d: rows.extend(d)
        except Exception:
            pass
    return rows

ev_rows = load_lhb_pages('events')
by_rows = load_lhb_pages('buy')
sl_rows = load_lhb_pages('sell')
print(f"\nLoaded {TARGET_DT} LHB: events={len(ev_rows)}, buy_rows={len(by_rows)}, sell_rows={len(sl_rows)}")

ev_df = pd.DataFrame(ev_rows)
ev_df['c6'] = ev_df['SECURITY_CODE'].astype(str).str.zfill(6)
ev_df['is_multi'] = ev_df['EXPLANATION'].astype(str).str.contains('连续三个交易日|三个交易日', na=False)
ev_agg = ev_df.groupby('c6', as_index=False).agg(
    name=('SECURITY_NAME_ABBR', 'first'),
    chg=('CHANGE_RATE', lambda x: pd.to_numeric(x, errors='coerce').max()),
    to=('TURNOVERRATE', lambda x: pd.to_numeric(x, errors='coerce').max()),
    has_single=('is_multi', lambda x: float((~x).any())),
)

by_df = pd.DataFrame(by_rows)
by_df['c6'] = by_df['SECURITY_CODE'].astype(str).str.zfill(6)
by_df['buy'] = pd.to_numeric(by_df['BUY'], errors='coerce').fillna(0.0)
by_df['sell'] = pd.to_numeric(by_df['SELL'], errors='coerce').fillna(0.0)
by_df = by_df.drop_duplicates(subset=['c6', 'OPERATEDEPT_NAME', 'buy'])
by_df['is_inst']  = by_df['OPERATEDEPT_NAME'].astype(str).str.contains('机构专用', na=False)
by_df['is_north'] = by_df['OPERATEDEPT_NAME'].astype(str).str.contains('深股通|沪股通', na=False)
by_df['is_lhasa'] = by_df['OPERATEDEPT_NAME'].astype(str).str.contains('拉萨', na=False)
by_df['inst_b']  = np.where(by_df['is_inst'], by_df['buy'], 0.0)
by_df['inst_s']  = np.where(by_df['is_inst'], by_df['sell'], 0.0)
by_df['north_b'] = np.where(by_df['is_north'], by_df['buy'], 0.0)
by_df['b2']      = by_df['buy'] ** 2
by_agg = by_df.groupby('c6', as_index=False).agg(
    tot_buy5=('buy','sum'), tot_sell5_b=('sell','sum'), sum_b2=('b2','sum'), max_b1=('buy','max'),
    inst_cnt_b=('is_inst','sum'), inst_buy=('inst_b','sum'), inst_sell_b=('inst_s','sum'),
    north_buy=('north_b','sum'), lhasa_cnt=('is_lhasa','sum')
)

sl_df = pd.DataFrame(sl_rows)
sl_df['c6'] = sl_df['SECURITY_CODE'].astype(str).str.zfill(6)
sl_df['sell'] = pd.to_numeric(sl_df['SELL'], errors='coerce').fillna(0.0)
sl_df = sl_df.drop_duplicates(subset=['c6', 'OPERATEDEPT_NAME', 'sell'])
sl_df['is_inst'] = sl_df['OPERATEDEPT_NAME'].astype(str).str.contains('机构专用', na=False)
sl_df['inst_s'] = np.where(sl_df['is_inst'], sl_df['sell'], 0.0)
sl_agg = sl_df.groupby('c6', as_index=False).agg(inst_cnt_s=('is_inst','sum'), inst_sell_s=('inst_s','sum'))

lhb = ev_agg.merge(by_agg, on='c6', how='inner').merge(sl_agg, on='c6', how='left')
lhb['inst_cnt_s'] = lhb['inst_cnt_s'].fillna(0).astype(int)
lhb['inst_sell_s'] = lhb['inst_sell_s'].fillna(0.0)
lhb = lhb[~lhb['name'].astype(str).str.contains('ST|退', na=False)]

# --- 1. IC-Alpha Pro (20cm) ---
print(f"\n=== 1. [20cm 高频进攻] IC-Alpha Pro ({TARGET_DT} 纯20cm去毒池 Top 6) ===")
ic_meta = json.load(open(IC_JSON, 'r', encoding='utf-8'))
w_map = ic_meta['w_map']
lhb20 = lhb[lhb['c6'].str.startswith(('30', '688')) & (lhb['has_single'] == 1) & (lhb['lhasa_cnt'] == 0)].copy()
c20_recs = []
for _, r in lhb20.iterrows():
    dfk = load_tdx_day(r['c6'])
    if dfk is None or dfk['date'].iloc[-1] != TARGET_DT: continue
    c = dfk['c'].values; o = dfk['o'].values; h = dfk['h'].values; l = dfk['l'].values; v = dfk['v'].values; a = dfk['a'].values
    if len(c) < 65: continue
    if o[-1] >= h[-1] - 0.005 and l[-1] >= h[-1] - 0.005 and (c[-1]/c[-2]-1) >= 0.19: continue
    lo60 = l[-61:-1].min(); hi60 = h[-61:-1].max()
    pos60 = (c[-2]-lo60)/(hi60-lo60) if hi60 > lo60 else 0.5
    ma60 = c[-60:].mean(); ma60_bias = c[-1]/ma60 - 1.0
    ret5_pre = c[-2]/c[-7] - 1.0; ret20 = c[-1]/c[-21] - 1.0; ret60 = c[-1]/c[-61] - 1.0
    vr20 = v[-1] / v[-21:-1].mean() if v[-21:-1].mean() > 0 else 1.0
    amt_rel20 = a[-1] / np.median(a[-21:-1]) if np.median(a[-21:-1]) > 0 else 1.0
    compact = 1.0 - (h[-1]-l[-1])/c[-2]
    is_n1 = float((c[-1] >= h[-2]-0.005) and (c[-2] < h[-2]-0.005))
    bh = 0
    for k in range(1, 6):
        if c[-k]/c[-k-1]-1 >= 0.195 and c[-k] >= h[-k]-0.005: bh += 1
        else: break
    tb = max(r['tot_buy5'], 1.0)
    c20_recs.append(dict(
        code=r['c6'], name=r['name'], close=c[-1], chg=r['chg'], amt_yi=a[-1]/1e8,
        inst_b_wan=r['inst_buy']/1e4, inst_s_wan=(r['inst_sell_b']+r['inst_sell_s'])/1e4,
        north_wan=r['north_buy']/1e4,
        f_inst_pure=r['inst_buy']/tb if r['inst_sell_b']==0 else 0.0,
        f_inst_net=(r['inst_buy']-r['inst_sell_b'])/tb,
        f_inst_log=np.log1p(r['inst_buy']/1e7),
        f_north_ratio=r['north_buy']/tb,
        f_north_log=np.log1p(r['north_buy']/1e7),
        f_no_lhasa=1.0, f_single_day=1.0,
        f_buy5_hhi=r['sum_b2']/(tb**2), f_buy1_share=r['max_b1']/tb,
        f_buy_net=(r['tot_buy5']-r['tot_sell5_b'])/tb,
        f_to=r['to'], f_chg=r['chg'], f_pos60=pos60, f_ma60_bias=ma60_bias,
        f_ret5_pre=ret5_pre, f_ret20=ret20, f_ret60=ret60, f_vr20=vr20,
        f_amt_rel20=amt_rel20, f_log_amt=np.log1p(a[-1]/1e8), f_compact=compact,
        f_non_oneword=1.0, f_neg_bh=-float(bh), f_is_n1=is_n1, f_gap=0.0,
    ))
if c20_recs:
    df20 = pd.DataFrame(c20_recs)
    sc20 = np.zeros(len(df20))
    for fc, w in w_map.items():
        if fc in df20.columns:
            sc20 += w * (pd.Series(df20[fc].values).rank(pct=True).fillna(0.5).values - 0.5)
    df20['ic_sc'] = sc20
    df20 = df20.sort_values('ic_sc', ascending=False)
    for rk, (_, r) in enumerate(df20.head(6).iterrows(), 1):
        print(f"  #{rk} {r['code']} {r['name']:6s} | IC分={r['ic_sc']:+.3f} | 收={r['close']:6.2f} 涨={r['chg']:+6.2f}% 成交={r['amt_yi']:5.2f}亿 | 机构买={r['inst_b_wan']:6.0f}万 机构卖={r['inst_s_wan']:5.0f}万 北向={r['north_wan']:5.0f}万")
else:
    print("  今日无 20cm 去毒龙虎榜标的。")

# --- 2. 38-N3 (Mainboard LHB Institutional) ---
print(f"\n=== 2. [主板高频主力] 38-N3 龙虎榜机构席位 ({TARGET_DT}) ===")
lhb_mb = lhb[lhb['c6'].str.startswith(('60', '00')) & (lhb['has_single'] == 1) & (lhb['lhasa_cnt'] == 0)].copy()
n3_strict, n3_near = [], []
for _, r in lhb_mb.iterrows():
    dfk = load_tdx_day(r['c6'])
    if dfk is None or dfk['date'].iloc[-1] != TARGET_DT: continue
    c = dfk['c'].values; o = dfk['o'].values; h = dfk['h'].values; l = dfk['l'].values; a = dfk['a'].values
    if (o[-1] >= h[-1]-0.005) and (l[-1] >= h[-1]-0.005) and (c[-1]/c[-2]-1 >= 0.095): continue
    inst_b = r['inst_buy']/1e4; inst_s_all = (r['inst_sell_b'] + r['inst_sell_s'])/1e4
    net_inst = inst_b - inst_s_all
    item = dict(code=r['c6'], name=r['name'], close=c[-1], chg=r['chg'], amt_yi=a[-1]/1e8,
                inst_cnt=int(r['inst_cnt_b']), inst_b=inst_b, inst_s=inst_s_all, net_inst=net_inst, north=r['north_buy']/1e4)
    if inst_b >= 2000 and r['inst_cnt_s'] == 0 and r['inst_sell_b'] == 0:
        n3_strict.append(item)
    elif net_inst >= 2000:
        n3_near.append(item)
if n3_strict:
    for rk, r in enumerate(sorted(n3_strict, key=lambda x: -x['inst_b']), 1):
        print(f"  ★严格达标 #{rk} {r['code']} {r['name']:6s} | 机构{r['inst_cnt']}家纯买={r['inst_b']:7.0f}万 (卖榜0机构!) 北向={r['north']:5.0f}万 | 收={r['close']:6.2f} 涨={r['chg']:+6.2f}% 成交={r['amt_yi']:5.2f}亿")
else:
    print("  今日无严格零卖出的主板 38-N3 标的。")
if n3_near:
    print("  [次优参考: 机构净买>=2000万但卖榜有机构卖出]:")
    for r in sorted(n3_near, key=lambda x: -x['net_inst'])[:5]:
        print(f"    • {r['code']} {r['name']:6s} | 机构买={r['inst_b']:6.0f}万 机构卖={r['inst_s']:6.0f}万 净买={r['net_inst']:+6.0f}万 | 收={r['close']:6.2f} 涨={r['chg']:+6.2f}%")

# --- 3, 4, 5, 6: Mainboard TDX engines ---
P, F, ST, TS, dates_np, codes, names, ipo_dates = load_tdx_mainboard()
SG = sc.build_signals(P, F, dates_np, codes, ipo_dates, ST=ST, TS=TS)
T_idx = len(dates_np) - 1
assert str(dates_np[T_idx]) == TARGET_DT, f"TDX latest is {dates_np[T_idx]} != {TARGET_DT}"

print(f"\n=== 3. [主板高频主力] 03-T2 (G3 宽松反包 T2收盘版, {TARGET_DT}) ===")
js_g3 = np.flatnonzero(SG['sig'][T_idx] & (SG['ST'][T_idx] == 0) & (SG['S'][T_idx] >= 2.5e8))
if len(js_g3):
    for j in js_g3:
        print(f"  ★ {codes[j]} {names.get(codes[j], codes[j]):6s} | 收={SG['C'][T_idx, j]:6.2f} 成交={SG['A'][T_idx, j]/1e8:5.2f}亿 20日均额={SG['S'][T_idx, j]/1e8:5.2f}亿")
else:
    print("  今日无 03-T2 达标信号。")

print(f"\n=== 4. [主板高频主力] 13-S18b 市场温度计冰点低开修复 ({TARGET_DT}) ===")
M18 = build_s18_matrices(SG)
print(f"  温度计状态: ice={bool(M18['ice'][T_idx])}, run={int(M18['run'][T_idx])}, deep={bool(M18['deep'][T_idx])}, ma20_dev={M18['ma20_dev'][T_idx]*100:+.2f}%, fb_ok={bool(M18['fb_ok'][T_idx])}, lb_ok={bool(M18['lb_ok'][T_idx])}")

O, H, L, C, V, A = P['open'], P['high'], P['low'], P['close'], P['volume'], P['amount']
prev_C = np.vstack([np.full((1, C.shape[1]), np.nan), C[:-1]])
prev_H = np.vstack([np.full((1, C.shape[1]), np.nan), H[:-1]])
ret = C / prev_C - 1.0
is_zt = (ret >= 0.098) & (C >= H - 0.005) & (ST == 0)
is_dt = (ret <= -0.098) & (C <= L + 0.005)
prev_zt  = np.vstack([np.zeros((1, C.shape[1]), dtype=bool), is_zt[:-1]])
prev2_zt = np.vstack([np.zeros((2, C.shape[1]), dtype=bool), is_zt[:-2]])
prev3_zt = np.vstack([np.zeros((3, C.shape[1]), dtype=bool), is_zt[:-3]])
is_fb = is_zt & (~prev_zt) & (C >= 3.0)

c_df, h_df, l_df, v_df, a_df, r_df = pd.DataFrame(C), pd.DataFrame(H), pd.DataFrame(L), pd.DataFrame(V), pd.DataFrame(A), pd.DataFrame(ret)
amt_ma20_prev = a_df.rolling(20, min_periods=15).mean().shift(1).values
vol_ma20_prev = v_df.rolling(20, min_periods=15).mean().shift(1).values
vr20 = np.where(vol_ma20_prev > 0, V / vol_ma20_prev, np.nan)
lo60_prev = l_df.rolling(60, min_periods=50).min().shift(1).values
hi60_prev = h_df.rolling(60, min_periods=50).max().shift(1).values
pos60_prev = np.where(hi60_prev > lo60_prev, (prev_C - lo60_prev) / (hi60_prev - lo60_prev), np.nan)
ma60_t = c_df.rolling(60, min_periods=45).mean().values
ma60_bias = np.where(ma60_t > 0, C / ma60_t - 1.0, np.nan)
lo20_prev = l_df.rolling(20, min_periods=18).min().shift(1).values
hi20_prev = h_df.rolling(20, min_periods=18).max().shift(1).values
c_lag20 = c_df.shift(20).values
is_box20 = (np.where(lo20_prev>0, hi20_prev/lo20_prev-1, 9) <= 0.25) & (np.where(c_lag20>0, np.abs(prev_C/c_lag20-1), 9) <= 0.10)

print(f"\n=== 5. [主板高频主力] 23-B2 首板N1量比1.2-3 ({TARGET_DT}, 供明日低开[-5%,-1%]吸筹) ===")
b2_hits = []
for j in np.flatnonzero(is_fb[T_idx] & (amt_ma20_prev[T_idx] >= 3e7)):
    p60 = pos60_prev[T_idx, j]; mb60 = ma60_bias[T_idx, j]; vr = vr20[T_idx, j]; amt_yi = A[T_idx, j]/1e8
    is_n1 = (C[T_idx, j] >= prev_H[T_idx, j]-0.005) and (prev_C[T_idx, j] < prev_H[T_idx, j]-0.005)
    if is_n1 and (1.2 <= vr < 3.0) and (3.0 <= amt_yi < 10.0) and (p60 < 0.20):
        s_ma = 100 if mb60 < 0 else (75 if mb60 < 0.05 else (40 if mb60 < 0.15 else 10))
        s_vr = 100 if vr < 2.0 else 80
        s_bx = 100 if bool(is_box20[T_idx, j]) else 40
        sc_b = (35*100 + 20*s_ma + 15*s_vr + 10*80 + 10*s_bx) / 90.0
        b2_hits.append((sc_b, codes[j], names.get(codes[j], codes[j]), C[T_idx, j], amt_yi, p60*100, vr))
if b2_hits:
    for sc_b, cd, nm, cl, am, p6, vr in sorted(b2_hits, key=lambda x: -x[0]):
        print(f"  ★ {cd} {nm:6s} | 23-B2分={sc_b:5.1f} | 收={cl:6.2f} 成交={am:5.2f}亿 60日位={p6:4.1f}% 量比20={vr:4.2f}")
else:
    print("  今日无达标 23-B2 标的。")

# --- 6. MB-Alpha Pro (MBP-10) ---
print(f"\n=== 6. [主板低频狙击插件] MB-Alpha Pro (MBP-10: sc>=+0.08, 明日低开<=0%触发) ===")
w_xs = json.load(open(XS_JSON, 'r', encoding='utf-8'))['w_xs']
ma20 = c_df.rolling(20, min_periods=15).mean().values
lo60 = l_df.rolling(60, min_periods=45).min().values
hi60 = h_df.rolling(60, min_periods=45).max().values
a_ma20 = a_df.rolling(20, min_periods=15).mean().values
oc_ret = np.where(O > 0, C / O - 1.0, np.nan)
amp = np.where(prev_C > 0, (H - L) / prev_C, np.nan)
FACTORS = {
    'log_amt': np.log1p(np.maximum(A, 0)/1e8), 'max20': r_df.rolling(20, min_periods=15).max().values,
    'vol5': r_df.rolling(5, min_periods=4).std().values, 'amp': amp,
    'amp20': pd.DataFrame(amp).rolling(20, min_periods=15).mean().values,
    'bias60': ma60_bias, 'log_amt20': np.log1p(np.maximum(a_ma20, 0)/1e8),
    'vol20': r_df.rolling(20, min_periods=15).std().values, 'bias20': np.where(ma20>0, C/ma20-1.0, np.nan),
    'id5': pd.DataFrame(oc_ret).rolling(5, min_periods=4).sum().values,
    'ret20': (c_df/c_df.shift(20)-1.0).values, 'ret10': (c_df/c_df.shift(10)-1.0).values,
    'ret60': (c_df/c_df.shift(60)-1.0).values, 'pos60': np.where(hi60>lo60, (C-lo60)/(hi60-lo60), np.nan),
    'log_px': np.log(np.maximum(C, 0.1)), 'ret5': (c_df/c_df.shift(5)-1.0).values,
    'ret_pos_vol': pd.DataFrame(np.where(ret>0, A, -A)).rolling(10, min_periods=8).sum().values / np.maximum(a_df.rolling(10, min_periods=8).sum().values, 1.0),
    'min20': r_df.rolling(20, min_periods=15).min().values, 'oc_ret': oc_ret,
}
mk = (ST[T_idx] == 0) & (C[T_idx] >= 3.0) & (A[T_idx] >= 5e7) & (~np.isnan(C[T_idx]))
sc_today = np.full(C.shape[1], np.nan)
s_day = np.zeros(mk.sum())
for fn, w in w_xs.items():
    s_day += w * (pd.Series(FACTORS[fn][T_idx, mk]).rank(pct=True).fillna(0.5).values - 0.5)
sc_today[mk] = s_day

is_w1 = prev_zt[T_idx] & (~prev2_zt[T_idx]) & (~is_zt[T_idx]) & (~is_dt[T_idx]) & mk & (np.abs(ret[T_idx]) < 0.14)
is_w2 = prev2_zt[T_idx] & (~prev3_zt[T_idx]) & (~prev_zt[T_idx]) & (~is_zt[T_idx]) & (~is_dt[T_idx]) & mk & (np.abs(ret[T_idx]) < 0.14)
mb_cands = []
for pool_id, mrow in [(1, is_w1), (2, is_w2)]:
    for j in np.flatnonzero(mrow):
        mb_cands.append((sc_today[j], pool_id, codes[j], names.get(codes[j], codes[j]), C[T_idx, j], ret[T_idx, j]*100, A[T_idx, j]/1e8, FACTORS['pos60'][T_idx, j]*100))
mb_cands.sort(reverse=True)
strict_mb = [x for x in mb_cands if x[0] >= 0.08]
print(f"  今日主板洗盘股共 {len(mb_cands)} 只，达标 sc>=+0.08 共 {len(strict_mb)} 只：")
for rk, (scv, pid, cd, nm, cl, r1, am, p6) in enumerate(mb_cands[:6], 1):
    fl = "★达标" if scv >= 0.08 else ("(MBP-8)" if scv >= 0.05 else "  观察")
    print(f"  {fl} #{rk} {cd} {nm:6s} [洗{pid}日] | IC分={scv:+.3f} | 收={cl:6.2f} 今={r1:+5.2f}% 成交={am:5.2f}亿 60日位={p6:4.1f}%")

# --- 7. 01-O2 ETF Momentum ---
print(f"\n=== 7. [稳健底仓] 01-O2 ETF 动量轮动 Top 5 ({TARGET_DT}) ===")
pool = json.load(open(ETF_POOL, 'r', encoding='utf-8'))
etf_rows = []
for item in (pool if isinstance(pool, list) else list(pool.keys())):
    c6 = str(item['code'] if isinstance(item, dict) else item).split('.')[-1]
    dfk = load_tdx_day(c6)
    if dfk is None or dfk['date'].iloc[-1] != TARGET_DT: continue
    cl = dfk['c'].values
    y = np.log(cl[-25:]); x = np.arange(len(y))
    sl, ic = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - (sl*x+ic))**2)/max(np.sum((y - y.mean())**2), 1e-12)
    ann = (np.exp(sl*250) - 1) * max(r2, 0)
    etf_rows.append((ann, c6, cl[-1], (cl[-1]/cl[-21]-1)*100, cl[-1] > cl[-20:].mean(), r2))
etf_rows.sort(reverse=True)
for rk, (scv, c6, px, r20, abv, r2) in enumerate(etf_rows[:5], 1):
    print(f"  #{rk} {c6} | 动量分={scv:+.3f} (R2={r2:.2f}) | 20日涨={r20:+6.2f}% | 收={px:.3f} (MA20上={abv})")
