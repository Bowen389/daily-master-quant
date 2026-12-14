"""
Build TDX Sector (Industry) & Concept (Theme) Cache aligned to tdx_cache.npz.

Reads:
  - D:\新建文件夹\T0002\hq_cache\tdxhy.cfg          (stock -> TDX industry code Txxxx & SW code Xxxxx)
  - D:\新建文件夹\T0002\hq_cache\tdxzs3.cfg         (industry/concept index definitions -> 880xxx/881xxx)
  - D:\新建文件夹\T0002\hq_cache\infoharbor_block.dat (concept #GN_ memberships & creation dates)
  - D:\新建文件夹\vipdoc\sh\lday\sh88*.day          (daily OHLCV + amount for TDX sector/concept indices)
  - Existing tdx_cache.npz & meta.json from tdx_swing_strategy

Computes daily sector/concept capital flow metrics (NO lookahead):
  - amt_share_ratio: sector turnover share (5d avg / 20d avg) -> capital siphoning / inflow
  - cmf10, cmf20: Chaikin Money Flow (volume/amount-weighted close location)
  - up_down_amt_ratio10: up-day turnover / down-day turnover over 10d
  - ret5, ret10, ret20 & rs10, rs20 (excess return vs equal-weight all-A)
  - ma_bull: sector close > MA20 and MA5 > MA20
  - inflow_score: composite continuous score

Projects sector/concept inflow metrics onto the (T, N) stock matrix:
  - stock_ind_inflow_score, stock_ind_cmf10, stock_ind_amt_ratio, stock_ind_rs20, stock_ind_ma_bull
  - stock_gn_best_inflow_score, stock_gn_best_cmf10, stock_gn_best_amt_ratio, stock_gn_best_rs20, stock_gn_best_ma_bull
  - stock_gn_avg_inflow_score (mean of top-2 active concepts)
  - stock_best_gn_idx (index of strongest active concept per day, for explainability)
"""

import json
import os
import sys
import numpy as np

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(OUT_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from repo_paths import TDX_ROOT as _TDX_ROOT, TDX_VIPDOC as _VIPDOC, TDX_HQ_CACHE as _HQ_CACHE

TDX_ROOT = str(_TDX_ROOT)
VIPDOC = str(_VIPDOC)
HQ_CACHE = str(_HQ_CACHE)
PREV_DIR = os.path.join(_REPO_ROOT, "tdx_swing_strategy")

# Non-thematic / style-like concepts to exclude from "题材/板块"
EXCLUDE_GN_KEYWORDS = (
    "通达信", "ST板块", "次新股", "含H股", "含B股", "含可转债", "融资融券",
    "深股通", "沪股通", "陆股通", "标普", "MSCI", "富时", "罗素",
    "百元股", "低价股", "破净", "高股息", "高送转", "昨日", "连板", "首板",
    "涨停", "跌停", "基金重仓", "社保重仓", "QFII", "证金", "汇金", "保险重仓",
    "券商重仓", "养老金", "北向", "机构", "股权转让", "定增", "回购", "摘帽",
    "预增", "预亏", "业绩", "送转", "活跃股", "微盘", "小盘", "大盘", "中盘",
    "百亿", "千亿", "低市盈", "低市净", "高市盈", "破发", "近期", "新股",
    "拟减持", "解禁", "质押", "立案", "问询", "ST", "退市", "风险",
    "沪企", "深企", "央企", "国企", "地方国企", "民企", "专精特新",
    "成分", "300", "500", "1000", "50", "88", "创业板", "科创板", "北交所",
    "板块", "区域", "自贸", "新区", "一带一路", "粤港澳", "长三角", "京津冀",
    "成渝", "西部", "东北", "雄安", "海峡", "海南", "新疆", "西藏",
)


def read_day_file(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        buf = f.read()
    n = len(buf) // 32
    if n == 0:
        return None
    dt = np.dtype([
        ("date", "<u4"),
        ("open", "<u4"),
        ("high", "<u4"),
        ("low", "<u4"),
        ("close", "<u4"),
        ("amount", "<f4"),
        ("volume", "<u4"),
        ("reserved", "<u4"),
    ])
    return np.frombuffer(buf[: n * 32], dtype=dt)


def rolling_mean(arr: np.ndarray, w: int) -> np.ndarray:
    """Simple rolling mean along axis 0, NaN-aware via cumsum on finite values."""
    T, M = arr.shape
    valid = np.isfinite(arr).astype(np.float64)
    vals = np.where(np.isfinite(arr), arr, 0.0).astype(np.float64)
    cs_v = np.vstack([np.zeros((1, M)), np.cumsum(vals, axis=0)])
    cs_c = np.vstack([np.zeros((1, M)), np.cumsum(valid, axis=0)])
    out = np.full((T, M), np.nan, dtype=np.float32)
    s_v = cs_v[w:] - cs_v[:-w]
    s_c = cs_c[w:] - cs_c[:-w]
    with np.errstate(invalid="ignore", divide="ignore"):
        res = np.where(s_c >= max(1, w // 2), s_v / s_c, np.nan)
    out[w - 1 :] = res.astype(np.float32)
    return out


def rolling_sum(arr: np.ndarray, w: int) -> np.ndarray:
    T, M = arr.shape
    vals = np.where(np.isfinite(arr), arr, 0.0).astype(np.float64)
    cs = np.vstack([np.zeros((1, M)), np.cumsum(vals, axis=0)])
    out = np.full((T, M), np.nan, dtype=np.float32)
    out[w - 1 :] = (cs[w:] - cs[:-w]).astype(np.float32)
    return out


def compute_block_metrics(
    b_open: np.ndarray,
    b_high: np.ndarray,
    b_low: np.ndarray,
    b_close: np.ndarray,
    b_amount: np.ndarray,
    mkt_amount: np.ndarray,
    mkt_ret1: np.ndarray,
):
    """
    Compute capital inflow & momentum metrics for M blocks over T days.
    All metrics at day t use ONLY data up to day t (strictly causal).
    """
    T, M = b_close.shape
    eps = 1e-8

    # 1. Daily return
    ret1 = np.full((T, M), np.nan, dtype=np.float32)
    ret1[1:] = (b_close[1:] / np.maximum(b_close[:-1], eps) - 1.0)

    # 2. Chaikin Money Flow (CMF): MFM = ((C - L) - (H - C)) / (H - L)
    hl = b_high - b_low
    mfm = np.where(hl > eps, ((b_close - b_low) - (b_high - b_close)) / np.maximum(hl, eps), 0.0)
    # Fallback when H==L (rare for indices): use sign of ret1
    mfm = np.where(hl <= eps, np.sign(np.nan_to_num(ret1, 0.0)), mfm)
    mfv = mfm * np.where(np.isfinite(b_amount), b_amount, 0.0)

    amt_sum5 = rolling_sum(b_amount, 5)
    amt_sum10 = rolling_sum(b_amount, 10)
    amt_sum20 = rolling_sum(b_amount, 20)
    cmf5 = (rolling_sum(mfv, 5) / np.maximum(amt_sum5, eps)).astype(np.float32)
    cmf10 = (rolling_sum(mfv, 10) / np.maximum(amt_sum10, eps)).astype(np.float32)
    cmf20 = (rolling_sum(mfv, 20) / np.maximum(amt_sum20, eps)).astype(np.float32)

    # 3. Amount Share Expansion (资金占比扩张: 5d avg share / 20d avg share)
    mkt_amt_col = np.maximum(mkt_amount[:, None], eps)
    amt_share = b_amount / mkt_amt_col
    share5 = rolling_mean(amt_share, 5)
    share20 = rolling_mean(amt_share, 20)
    with np.errstate(invalid="ignore", divide="ignore"):
        amt_share_ratio = np.where(share20 > eps, share5 / share20, np.nan).astype(np.float32)

    # 4. Up-day vs Down-day Turnover Ratio (10d)
    up_amt = np.where(ret1 > 0, b_amount, 0.0)
    dn_amt = np.where(ret1 < 0, b_amount, 0.0)
    up10 = rolling_sum(up_amt, 10)
    dn10 = rolling_sum(dn_amt, 10)
    # Signed net inflow ratio: (up - dn) / (up + dn) in [-1, 1]
    net_amt_ratio10 = ((up10 - dn10) / np.maximum(up10 + dn10, eps)).astype(np.float32)

    # 5. Relative Strength vs Equal-Weight Market (5d, 10d, 20d)
    mkt_cum = np.cumprod(1.0 + np.nan_to_num(mkt_ret1, 0.0))
    rs5 = np.full((T, M), np.nan, dtype=np.float32)
    rs10 = np.full((T, M), np.nan, dtype=np.float32)
    rs20 = np.full((T, M), np.nan, dtype=np.float32)
    for k, out in [(5, rs5), (10, rs10), (20, rs20)]:
        b_ret_k = b_close[k:] / np.maximum(b_close[:-k], eps) - 1.0
        m_ret_k = (mkt_cum[k:] / np.maximum(mkt_cum[:-k], eps) - 1.0)[:, None]
        out[k:] = (b_ret_k - m_ret_k).astype(np.float32)

    # 6. Sector Trend (MA5 > MA20 and Close > MA20 and MA20 rising)
    ma5 = rolling_mean(b_close, 5)
    ma10 = rolling_mean(b_close, 10)
    ma20 = rolling_mean(b_close, 20)
    ma20_slope = np.zeros((T, M), dtype=np.float32)
    ma20_slope[3:] = ma20[3:] - ma20[:-3]
    ma_bull = ((b_close > ma20) & (ma5 > ma20) & (ma20_slope > 0)).astype(np.float32)

    # 7. Composite Inflow Score (clean, interpretable, bounded)
    # Positive when: CMF10 > 0, net_amt_ratio10 > 0, amt_share_ratio > 1, RS10/20 > 0
    z_cmf = np.clip(np.nan_to_num(cmf10, 0.0) / 0.15, -2.0, 2.0)
    z_net = np.clip(np.nan_to_num(net_amt_ratio10, 0.0) / 0.35, -2.0, 2.0)
    z_share = np.clip((np.nan_to_num(amt_share_ratio, 1.0) - 1.0) / 0.25, -2.0, 2.0)
    z_rs = np.clip(np.nan_to_num(rs10, 0.0) / 0.05, -2.0, 2.0)

    # Note: amt_share_ratio expansion ONLY counts positively if price/RS is not dumping (avoid panic selling volume!)
    z_share_signed = np.where(np.nan_to_num(rs5, 0.0) >= -0.01, z_share, -np.abs(z_share))
    inflow_score = (0.30 * z_cmf + 0.25 * z_net + 0.25 * z_share_signed + 0.20 * z_rs).astype(np.float32)

    # Mask invalid days where block close is NaN
    invalid = ~np.isfinite(b_close)
    inflow_score[invalid] = np.nan

    return {
        "cmf5": cmf5,
        "cmf10": cmf10,
        "cmf20": cmf20,
        "amt_share_ratio": amt_share_ratio,
        "net_amt_ratio10": net_amt_ratio10,
        "rs5": rs5,
        "rs10": rs10,
        "rs20": rs20,
        "ma_bull": ma_bull,
        "inflow_score": inflow_score,
    }


def main():
    print("Loading existing tdx_cache.npz & meta.json...")
    z = np.load(os.path.join(PREV_DIR, "tdx_cache.npz"))
    with open(os.path.join(PREV_DIR, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    dates = z["dates"]
    symbols = meta["symbols"]  # e.g., 'sh600000', 'sz000001'
    T, N = z["adj_close"].shape
    date_to_idx = {int(d): i for i, d in enumerate(dates)}
    code6_to_idx = {s[2:]: i for i, s in enumerate(symbols)}
    print(f"Master panel: T={T} ({dates[0]}->{dates[-1]}), N={N} stocks")

    # Market total amount and equal-weight daily return
    adj_open = z["adj_open"]
    adj_high = z["adj_high"]
    adj_low = z["adj_low"]
    adj_close = z["adj_close"]
    amount = z["amount"]
    mkt_amount = np.nansum(amount, axis=1).astype(np.float64)
    stock_ret1 = np.full((T, N), np.nan, dtype=np.float32)
    stock_ret1[1:] = adj_close[1:] / np.maximum(adj_close[:-1], 1e-8) - 1.0
    # Winsorize extreme returns for equal-weight market benchmark
    stock_ret1_clip = np.clip(stock_ret1, -0.21, 0.21)
    mkt_ret1 = np.nanmean(stock_ret1_clip, axis=1).astype(np.float64)
    mkt_ret1[0] = 0.0

    def synthesize_missing_tail(b_o, b_h, b_l, b_c, b_a, col_j, members):
        """Fill missing trailing days (when sh880*.day lags individual stocks) via equal-weight constituent synthesis."""
        if not members:
            return 0
        valid_days = np.where(np.isfinite(b_c[:, col_j]))[0]
        if len(valid_days) == 0:
            return 0
        last_valid = int(valid_days[-1])
        filled = 0
        for t in range(last_valid + 1, T):
            prev_c = adj_close[t - 1, members]
            cur_c = adj_close[t, members]
            cur_o = adj_open[t, members]
            cur_h = adj_high[t, members]
            cur_l = adj_low[t, members]
            ok = np.isfinite(prev_c) & (prev_c > 0) & np.isfinite(cur_c) & (cur_c > 0)
            if np.sum(ok) < 3:
                continue
            r_c = np.clip(cur_c[ok] / prev_c[ok] - 1.0, -0.21, 0.21)
            r_o = np.clip(np.where(np.isfinite(cur_o[ok]), cur_o[ok] / prev_c[ok] - 1.0, r_c), -0.21, 0.21)
            r_h = np.clip(np.where(np.isfinite(cur_h[ok]), cur_h[ok] / prev_c[ok] - 1.0, r_c), -0.21, 0.21)
            r_l = np.clip(np.where(np.isfinite(cur_l[ok]), cur_l[ok] / prev_c[ok] - 1.0, r_c), -0.21, 0.21)
            base = float(b_c[t - 1, col_j])
            so = base * (1.0 + float(np.mean(r_o)))
            sc = base * (1.0 + float(np.mean(r_c)))
            sh = max(base * (1.0 + float(np.mean(r_h))), so, sc)
            sl = min(base * (1.0 + float(np.mean(r_l))), so, sc)
            b_o[t, col_j] = so
            b_h[t, col_j] = sh
            b_l[t, col_j] = sl
            b_c[t, col_j] = sc
            b_a[t, col_j] = float(np.nansum(amount[t, members]))
            filled += 1
        return filled

    # 1. Parse tdxzs3.cfg for TDX Level-1 & Level-2 industries (type == '2')
    ind_code_to_info = {}  # 'T010101' -> (name, '880302')
    with open(os.path.join(HQ_CACHE, "tdxzs3.cfg"), "rb") as f:
        for line in f.read().decode("gbk", errors="ignore").splitlines():
            parts = line.strip().split("|")
            if len(parts) >= 6 and parts[2] == "2":
                name, idx_code, _, _, level, tcode = parts[:6]
                ind_code_to_info[tcode] = (name, idx_code, int(level))

    # Parse tdxhy.cfg: market|code6|Tcode|||Xcode
    stock_ind_idx_code = {}  # stock_idx -> '880xxx'
    ind_members = {}  # '880xxx' -> list of stock_idx
    ind_names = {}    # '880xxx' -> name
    with open(os.path.join(HQ_CACHE, "tdxhy.cfg"), "rb") as f:
        for line in f.read().decode("gbk", errors="ignore").splitlines():
            parts = line.strip().split("|")
            if len(parts) < 3:
                continue
            code6 = parts[1].strip()
            tcode = parts[2].strip()
            if code6 not in code6_to_idx:
                continue
            sidx = code6_to_idx[code6]
            # Prefer exact tcode, fallback to parent (first 5 chars)
            info = ind_code_to_info.get(tcode) or ind_code_to_info.get(tcode[:5])
            if info:
                name, idx_code, _ = info
                # Verify day file exists; if not, fallback to parent
                day_path = os.path.join(VIPDOC, "sh", "lday", f"sh{idx_code}.day")
                if not os.path.exists(day_path) and len(tcode) > 5:
                    parent = ind_code_to_info.get(tcode[:5])
                    if parent:
                        name, idx_code, _ = parent
                stock_ind_idx_code[sidx] = idx_code
                ind_names[idx_code] = name
                ind_members.setdefault(idx_code, []).append(sidx)

    ind_codes = sorted(ind_members.keys())
    ind_code_to_pos = {c: i for i, c in enumerate(ind_codes)}
    print(f"Parsed TDX industries: {len(ind_codes)} industries covering {len(stock_ind_idx_code)}/{N} stocks")

    # 2. Load industry sh88*.day data (fallback to bottom-up if day file missing)
    M_ind = len(ind_codes)
    ind_open = np.full((T, M_ind), np.nan, dtype=np.float32)
    ind_high = np.full((T, M_ind), np.nan, dtype=np.float32)
    ind_low = np.full((T, M_ind), np.nan, dtype=np.float32)
    ind_close = np.full((T, M_ind), np.nan, dtype=np.float32)
    ind_amount = np.full((T, M_ind), np.nan, dtype=np.float32)

    ind_loaded_day = 0
    for j, code in enumerate(ind_codes):
        arr = read_day_file(os.path.join(VIPDOC, "sh", "lday", f"sh{code}.day"))
        if arr is not None:
            ind_loaded_day += 1
            for row in arr:
                d = int(row["date"])
                t = date_to_idx.get(d)
                if t is not None:
                    ind_open[t, j] = row["open"] / 100.0
                    ind_high[t, j] = row["high"] / 100.0
                    ind_low[t, j] = row["low"] / 100.0
                    ind_close[t, j] = row["close"] / 100.0
                    ind_amount[t, j] = row["amount"]
        # Always compute bottom-up sum of constituent amounts if day-file amount is 0 or missing
        members = ind_members[code]
        bu_amt = np.nansum(amount[:, members], axis=1)
        zero_amt = (~np.isfinite(ind_amount[:, j])) | (ind_amount[:, j] <= 0)
        ind_amount[zero_amt, j] = bu_amt[zero_amt]
        synthesize_missing_tail(ind_open, ind_high, ind_low, ind_close, ind_amount, j, members)

    print(f"Loaded {ind_loaded_day}/{M_ind} industry day files")
    ind_metrics = compute_block_metrics(
        ind_open, ind_high, ind_low, ind_close, ind_amount, mkt_amount, mkt_ret1
    )

    # 3. Parse infoharbor_block.dat for Concept Themes (#GN_)
    gn_list = []  # list of dict(name, code, start_date, members)
    with open(os.path.join(HQ_CACHE, "infoharbor_block.dat"), "rb") as f:
        txt = f.read().decode("gbk", errors="ignore")

    cur = None
    for line in txt.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if cur is not None:
                gn_list.append(cur)
                cur = None
            if line.startswith("#GN_"):
                parts = line.split(",")
                name = parts[0][4:].strip()
                idx_code = parts[2].strip() if len(parts) > 2 else ""
                start_date = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 20000101
                # Filter out non-thematic / generic blocks
                if any(kw in name for kw in EXCLUDE_GN_KEYWORDS):
                    continue
                cur = {
                    "name": name,
                    "code": idx_code,
                    "start_date": start_date,
                    "members": [],
                }
        elif cur is not None:
            for tok in line.split(","):
                tok = tok.strip()
                if "#" in tok:
                    _, c6 = tok.split("#", 1)
                    sidx = code6_to_idx.get(c6)
                    if sidx is not None:
                        cur["members"].append(sidx)
    if cur is not None:
        gn_list.append(cur)

    # Keep concepts with >= 8 constituents and an existing sh88*.day file
    valid_gn = []
    for g in gn_list:
        g["members"] = sorted(set(g["members"]))
        if len(g["members"]) >= 8 and g["code"]:
            day_path = os.path.join(VIPDOC, "sh", "lday", f"sh{g['code']}.day")
            if os.path.exists(day_path):
                valid_gn.append(g)

    M_gn = len(valid_gn)
    print(f"Parsed valid thematic concepts (#GN_): {M_gn} concepts")

    gn_open = np.full((T, M_gn), np.nan, dtype=np.float32)
    gn_high = np.full((T, M_gn), np.nan, dtype=np.float32)
    gn_low = np.full((T, M_gn), np.nan, dtype=np.float32)
    gn_close = np.full((T, M_gn), np.nan, dtype=np.float32)
    gn_amount = np.full((T, M_gn), np.nan, dtype=np.float32)

    for j, g in enumerate(valid_gn):
        arr = read_day_file(os.path.join(VIPDOC, "sh", "lday", f"sh{g['code']}.day"))
        if arr is not None:
            for row in arr:
                d = int(row["date"])
                if d < g["start_date"]:
                    continue
                t = date_to_idx.get(d)
                if t is not None:
                    gn_open[t, j] = row["open"] / 100.0
                    gn_high[t, j] = row["high"] / 100.0
                    gn_low[t, j] = row["low"] / 100.0
                    gn_close[t, j] = row["close"] / 100.0
                    gn_amount[t, j] = row["amount"]
        bu_amt = np.nansum(amount[:, g["members"]], axis=1)
        zero_amt = (~np.isfinite(gn_amount[:, j])) | (gn_amount[:, j] <= 0)
        # Only fill bottom-up amount on days where index has valid close
        fill_mask = zero_amt & np.isfinite(gn_close[:, j])
        gn_amount[fill_mask, j] = bu_amt[fill_mask]
        synthesize_missing_tail(gn_open, gn_high, gn_low, gn_close, gn_amount, j, g["members"])

    gn_metrics = compute_block_metrics(
        gn_open, gn_high, gn_low, gn_close, gn_amount, mkt_amount, mkt_ret1
    )

    # 4. Project Industry & Concept metrics to Stock-level (T, N) matrices
    print("Projecting industry & concept capital flow to (T, N) stock matrix...")
    stock_ind_pos = np.full(N, -1, dtype=np.int32)
    for sidx, code in stock_ind_idx_code.items():
        stock_ind_pos[sidx] = ind_code_to_pos[code]

    valid_ind_stocks = stock_ind_pos >= 0
    s_ind_score = np.full((T, N), np.nan, dtype=np.float32)
    s_ind_cmf10 = np.full((T, N), np.nan, dtype=np.float32)
    s_ind_amt_ratio = np.full((T, N), np.nan, dtype=np.float32)
    s_ind_rs10 = np.full((T, N), np.nan, dtype=np.float32)
    s_ind_rs20 = np.full((T, N), np.nan, dtype=np.float32)
    s_ind_ma_bull = np.full((T, N), np.nan, dtype=np.float32)

    idx_map = stock_ind_pos[valid_ind_stocks]
    s_ind_score[:, valid_ind_stocks] = ind_metrics["inflow_score"][:, idx_map]
    s_ind_cmf10[:, valid_ind_stocks] = ind_metrics["cmf10"][:, idx_map]
    s_ind_amt_ratio[:, valid_ind_stocks] = ind_metrics["amt_share_ratio"][:, idx_map]
    s_ind_rs10[:, valid_ind_stocks] = ind_metrics["rs10"][:, idx_map]
    s_ind_rs20[:, valid_ind_stocks] = ind_metrics["rs20"][:, idx_map]
    s_ind_ma_bull[:, valid_ind_stocks] = ind_metrics["ma_bull"][:, idx_map]

    # Build stock -> list of concept indices
    stock_to_gns = [[] for _ in range(N)]
    for j, g in enumerate(valid_gn):
        for sidx in g["members"]:
            stock_to_gns[sidx].append(j)

    s_gn_best_score = np.full((T, N), np.nan, dtype=np.float32)
    s_gn_best_cmf10 = np.full((T, N), np.nan, dtype=np.float32)
    s_gn_best_amt_ratio = np.full((T, N), np.nan, dtype=np.float32)
    s_gn_best_rs10 = np.full((T, N), np.nan, dtype=np.float32)
    s_gn_best_ma_bull = np.full((T, N), np.nan, dtype=np.float32)
    s_gn_best_idx = np.full((T, N), -1, dtype=np.int16)

    gn_score = gn_metrics["inflow_score"]
    gn_cmf10 = gn_metrics["cmf10"]
    gn_amt_r = gn_metrics["amt_share_ratio"]
    gn_rs10 = gn_metrics["rs10"]
    gn_bull = gn_metrics["ma_bull"]

    covered_gn = 0
    for sidx in range(N):
        gns = stock_to_gns[sidx]
        if not gns:
            continue
        covered_gn += 1
        sub = gn_score[:, gns]  # (T, K)
        # Replace NaN with -1e9 to pick best valid concept
        sub_safe = np.where(np.isfinite(sub), sub, -1e9)
        best_k = np.argmax(sub_safe, axis=1)
        best_val = sub_safe[np.arange(T), best_k]
        has_valid = best_val > -1e8
        best_j = np.array(gns, dtype=np.int16)[best_k]

        s_gn_best_score[has_valid, sidx] = best_val[has_valid]
        s_gn_best_idx[has_valid, sidx] = best_j[has_valid]
        rows = np.where(has_valid)[0]
        cols = best_j[has_valid]
        s_gn_best_cmf10[rows, sidx] = gn_cmf10[rows, cols]
        s_gn_best_amt_ratio[rows, sidx] = gn_amt_r[rows, cols]
        s_gn_best_rs10[rows, sidx] = gn_rs10[rows, cols]
        s_gn_best_ma_bull[rows, sidx] = gn_bull[rows, cols]

    print(f"Concept coverage: {covered_gn}/{N} stocks have >= 1 thematic concept")

    # Save outputs
    out_npz = os.path.join(OUT_DIR, "block_cache.npz")
    np.savez_compressed(
        out_npz,
        stock_ind_pos=stock_ind_pos,
        s_ind_score=s_ind_score,
        s_ind_cmf10=s_ind_cmf10,
        s_ind_amt_ratio=s_ind_amt_ratio,
        s_ind_rs10=s_ind_rs10,
        s_ind_rs20=s_ind_rs20,
        s_ind_ma_bull=s_ind_ma_bull,
        s_gn_best_score=s_gn_best_score,
        s_gn_best_cmf10=s_gn_best_cmf10,
        s_gn_best_amt_ratio=s_gn_best_amt_ratio,
        s_gn_best_rs10=s_gn_best_rs10,
        s_gn_best_ma_bull=s_gn_best_ma_bull,
        s_gn_best_idx=s_gn_best_idx,
    )

    block_meta = {
        "ind_codes": ind_codes,
        "ind_names": [ind_names[c] for c in ind_codes],
        "gn_codes": [g["code"] for g in valid_gn],
        "gn_names": [g["name"] for g in valid_gn],
    }
    with open(os.path.join(OUT_DIR, "block_meta.json"), "w", encoding="utf-8") as f:
        json.dump(block_meta, f, ensure_ascii=False, indent=2)

    # Quick sanity check on latest trading day
    t_last = T - 1
    top_ind = np.argsort(np.nan_to_num(ind_metrics["inflow_score"][t_last], -999))[::-1][:8]
    top_gn = np.argsort(np.nan_to_num(gn_metrics["inflow_score"][t_last], -999))[::-1][:8]
    print(f"\nLatest day ({dates[t_last]}) Top Inflow Industries:")
    for j in top_ind:
        print(
            f"  {ind_names[ind_codes[j]]:10s} ({ind_codes[j]}): score={ind_metrics['inflow_score'][t_last,j]:+.2f}, "
            f"CMF10={ind_metrics['cmf10'][t_last,j]:+.2f}, AmtRatio={ind_metrics['amt_share_ratio'][t_last,j]:.2f}, "
            f"RS10={ind_metrics['rs10'][t_last,j]*100:+.1f}%"
        )
    print(f"\nLatest day ({dates[t_last]}) Top Inflow Concepts:")
    for j in top_gn:
        print(
            f"  {valid_gn[j]['name']:10s} ({valid_gn[j]['code']}): score={gn_metrics['inflow_score'][t_last,j]:+.2f}, "
            f"CMF10={gn_metrics['cmf10'][t_last,j]:+.2f}, AmtRatio={gn_metrics['amt_share_ratio'][t_last,j]:.2f}, "
            f"RS10={gn_metrics['rs10'][t_last,j]*100:+.1f}%"
        )
    print(f"\nSaved {out_npz} ({os.path.getsize(out_npz)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
