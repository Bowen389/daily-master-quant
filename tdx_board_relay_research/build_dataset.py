import os
import sys
import time
import numpy as np
import pandas as pd
from pytdx.reader import GbbqReader

PROJ_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(PROJ_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from repo_paths import TDX_ROOT as _TDX_ROOT

TDX_ROOT = str(_TDX_ROOT)
CACHE_DIR = os.path.join(PROJ_DIR, "cache")
os.makedirs(CACHE_DIR, exist_ok=True)


def parse_tnf(path, market_prefix):
    out = {}
    with open(path, "rb") as f:
        f.seek(50)
        data = f.read()
    rec_sz = 360
    n = len(data) // rec_sz
    for i in range(n):
        rec = data[i * rec_sz : (i + 1) * rec_sz]
        code = rec[0:6].decode("ascii", errors="ignore").strip("\x00")
        name = rec[31:63].split(b"\x00")[0].decode("gbk", errors="ignore").strip()
        if code:
            out[f"{market_prefix}{code}"] = name
    return out


def classify_board(market_prefix, code):
    if market_prefix == "sh":
        if code.startswith(("600", "601", "603", "605")):
            return "MAIN", 0.10
        if code.startswith("688"):
            return "STAR", 0.20
    elif market_prefix == "sz":
        if code.startswith(("000", "001", "002", "003")):
            return "MAIN", 0.10
        if code.startswith(("300", "301")):
            return "CHINEXT", 0.20
    return None, None


def read_day_file(filepath):
    dt = np.dtype(
        [
            ("date", "<u4"),
            ("open", "<u4"),
            ("high", "<u4"),
            ("low", "<u4"),
            ("close", "<u4"),
            ("amount", "<f4"),
            ("vol", "<u4"),
            ("reserved", "<u4"),
        ]
    )
    arr = np.fromfile(filepath, dtype=dt)
    if arr.size == 0:
        return None
    mask = (arr["date"] >= 20210101) & (arr["close"] > 0) & (arr["open"] > 0)
    arr = arr[mask]
    return arr if arr.size > 0 else None


def round_half_up_2(val):
    return np.floor(val * 100.0 + 0.5 + 1e-9) / 100.0


def build_dataset():
    t0 = time.time()
    print("[1/5] Loading market calendar & SH index (sh000001.day) ...")
    idx_arr = read_day_file(os.path.join(TDX_ROOT, "vipdoc", "sh", "lday", "sh000001.day"))
    cal_dates = np.unique(idx_arr["date"]).astype(np.int32)
    cal_map = {int(d): i for i, d in enumerate(cal_dates)}
    sh_close = idx_arr["close"].astype(np.float64) / 100.0
    sh_df = pd.DataFrame({"date": idx_arr["date"].astype(np.int32), "sh_close": sh_close}).drop_duplicates("date")
    sh_df["d_idx"] = sh_df["date"].map(cal_map).astype(np.int32)
    sh_df = sh_df.sort_values("d_idx").reset_index(drop=True)
    sh_df["sh_ret"] = sh_df["sh_close"].pct_change()
    sh_df["sh_ma5"] = sh_df["sh_close"].rolling(5).mean()
    sh_df["sh_ma20"] = sh_df["sh_close"].rolling(20).mean()
    sh_df["sh_above_ma20"] = sh_df["sh_close"] >= sh_df["sh_ma20"]
    sh_df["sh_ret5"] = sh_df["sh_close"].pct_change(5)
    print(f"      Calendar: {len(cal_dates)} trading days ({cal_dates[0]} .. {cal_dates[-1]})")

    print("[2/5] Parsing stock names & gbbq ...")
    names = {}
    names.update(parse_tnf(os.path.join(TDX_ROOT, "T0002", "hq_cache", "shs.tnf"), "sh"))
    names.update(parse_tnf(os.path.join(TDX_ROOT, "T0002", "hq_cache", "szs.tnf"), "sz"))

    gbbq_cache = os.path.join(CACHE_DIR, "gbbq.parquet")
    if os.path.exists(gbbq_cache):
        gbbq = pd.read_parquet(gbbq_cache)
    else:
        gbbq = GbbqReader().get_df(os.path.join(TDX_ROOT, "T0002", "hq_cache", "gbbq"))
        gbbq.to_parquet(gbbq_cache, index=False)

    gbbq["sec_id"] = np.where(gbbq["market"] == 1, "sh" + gbbq["code"].astype(str), "sz" + gbbq["code"].astype(str))
    gbbq["datetime"] = gbbq["datetime"].astype(np.int32)

    xd_df = gbbq[gbbq["category"] == 1].sort_values(["sec_id", "datetime"])
    xd_dict = {
        sec_id: (
            grp["datetime"].to_numpy(dtype=np.int32),
            grp["hongli_panqianliutong"].to_numpy(dtype=np.float64),
            grp["peigujia_qianzongguben"].to_numpy(dtype=np.float64),
            grp["songgu_qianzongguben"].to_numpy(dtype=np.float64),
            grp["peigu_houzongguben"].to_numpy(dtype=np.float64),
        )
        for sec_id, grp in xd_df.groupby("sec_id", sort=False)
    }

    cap_df = gbbq[(gbbq["category"] != 1) & (gbbq["songgu_qianzongguben"] > 0)].sort_values(["sec_id", "datetime"])
    cap_dict = {
        sec_id: (
            grp["datetime"].to_numpy(dtype=np.int32),
            grp["hongli_panqianliutong"].to_numpy(dtype=np.float64),
            grp["songgu_qianzongguben"].to_numpy(dtype=np.float64),
        )
        for sec_id, grp in cap_df.groupby("sec_id", sort=False)
    }

    print("[3/5] Processing SH/SZ Main-Board A-share .day files ...")
    sec_list = []
    for mkt in ("sh", "sz"):
        ldir = os.path.join(TDX_ROOT, "vipdoc", mkt, "lday")
        for fn in sorted(os.listdir(ldir)):
            if not fn.endswith(".day"):
                continue
            code = fn[2:8]
            board, limit_pct = classify_board(mkt, code)
            if board != "MAIN":
                continue
            sec_id = f"{mkt}{code}"
            sec_list.append((sec_id, mkt, code, board, limit_pct, os.path.join(ldir, fn)))

    print(f"      Found {len(sec_list)} Main-Board stocks.")
    records = []
    meta_rows = []

    for idx_s, (sec_id, mkt, code, board, limit_pct, fpath) in enumerate(sec_list):
        arr = read_day_file(fpath)
        if arr is None or arr.size < 30:
            continue

        dates = arr["date"].astype(np.int32)
        d_idx = np.array([cal_map.get(int(d), -1) for d in dates], dtype=np.int32)
        valid = d_idx >= 0
        if not np.all(valid):
            arr = arr[valid]
            dates = dates[valid]
            d_idx = d_idx[valid]
        # Ensure unique sorted dates
        if arr.size < 30:
            continue
        if np.any(np.diff(d_idx) <= 0):
            _, uniq_idx = np.unique(d_idx, return_index=True)
            arr = arr[uniq_idx]
            dates = dates[uniq_idx]
            d_idx = d_idx[uniq_idx]
        n = arr.size
        if n < 30:
            continue

        open_p = arr["open"].astype(np.float64) / 100.0
        high_p = arr["high"].astype(np.float64) / 100.0
        low_p = arr["low"].astype(np.float64) / 100.0
        close_p = arr["close"].astype(np.float64) / 100.0
        amount = arr["amount"].astype(np.float64)
        vol = arr["vol"].astype(np.float64)

        prev_close = np.empty(n, dtype=np.float64)
        prev_close[0] = np.nan
        prev_close[1:] = close_p[:-1]
        ref_prev_close = prev_close.copy()
        adj_mult = np.ones(n, dtype=np.float64)

        if sec_id in xd_dict:
            xd_dates, hl, pgj, sg, pg = xd_dict[sec_id]
            for k in range(len(xd_dates)):
                xd_d = xd_dates[k]
                if xd_d <= dates[0] or xd_d > dates[-1]:
                    continue
                pos = int(np.searchsorted(dates, xd_d, side="left"))
                if pos <= 0 or pos >= n:
                    continue
                pc = ref_prev_close[pos]
                if np.isnan(pc) or pc <= 0:
                    continue
                denom = 1.0 + (sg[k] + pg[k]) / 10.0
                if denom <= 0:
                    continue
                new_ref = (pc - hl[k] / 10.0 + pgj[k] * pg[k] / 10.0) / denom
                if new_ref > 0.01:
                    adj_mult[pos] *= pc / new_ref
                    ref_prev_close[pos] = new_ref

        adj_factor = np.cumprod(adj_mult)
        adj_open = open_p * adj_factor
        adj_high = high_p * adj_factor
        adj_low = low_p * adj_factor
        adj_close = close_p * adj_factor

        # Circulating shares
        circ_shares = np.full(n, np.nan, dtype=np.float64)
        if sec_id in cap_dict:
            c_dates, c_pre, c_post = cap_dict[sec_id]
            pos = np.searchsorted(c_dates, dates, side="right") - 1
            has_pos = pos >= 0
            circ_shares[has_pos] = c_post[pos[has_pos]] * 10000.0
            if not np.all(has_pos):
                first_val = c_pre[0] * 10000.0 if c_pre[0] > 0 else c_post[0] * 10000.0
                circ_shares[~has_pos] = first_val

        turnover = np.where(circ_shares > 0, vol / circ_shares, np.nan)
        float_cap = np.where(circ_shares > 0, close_p * circ_shares, np.nan)

        # Limits & returns
        limit_up_p = round_half_up_2(ref_prev_close * 1.10)
        limit_down_p = round_half_up_2(ref_prev_close * 0.90)
        # Also detect historical ST (5% limit) days dynamically to reduce ST lookahead!
        limit_up_5 = round_half_up_2(ref_prev_close * 1.05)
        limit_down_5 = round_half_up_2(ref_prev_close * 0.95)
        ret_1d = np.where(ref_prev_close > 0, close_p / ref_prev_close - 1.0, np.nan)
        open_gap = np.where(ref_prev_close > 0, open_p / ref_prev_close - 1.0, np.nan)
        body_ret = np.where(open_p > 0, close_p / open_p - 1.0, np.nan)
        # VWAP return vs ref_prev_close (seal strength proxy: higher = sealed earlier / stronger)
        vwap = np.where(vol > 0, amount / vol, np.nan)
        vwap_ret = np.where((ref_prev_close > 0) & (~np.isnan(vwap)), vwap / ref_prev_close - 1.0, np.nan)

        is_lu_close = (ref_prev_close > 0) & (close_p >= limit_up_p - 1e-4) & (ret_1d >= 0.094)
        is_lu_open = (ref_prev_close > 0) & (open_p >= limit_up_p - 1e-4)
        is_yzb = is_lu_close & (low_p >= limit_up_p - 1e-4)  # One-word board (一字板)
        is_tzb = is_lu_close & is_lu_open & (low_p < limit_up_p - 1e-4)  # T-board (T字板)
        is_ld_close = (ref_prev_close > 0) & (close_p <= limit_down_p + 1e-4) & (ret_1d <= -0.094)
        is_ld_open = (ref_prev_close > 0) & (open_p <= limit_down_p + 1e-4)
        is_touched_lu = (ref_prev_close > 0) & (high_p >= limit_up_p - 1e-4)
        is_zhaban = is_touched_lu & (~is_lu_close)

        # Consecutive limit-ups ending at T (and ending at T-1)
        consec_lu = np.zeros(n, dtype=np.int16)
        cur = 0
        for i in range(n):
            if is_lu_close[i]:
                # Break streak if suspended > 5 days? Keep standard bar continuity unless gap > 1
                if i > 0 and (d_idx[i] - d_idx[i - 1] > 1):
                    cur = 1
                else:
                    cur += 1
            else:
                cur = 0
            consec_lu[i] = cur
        consec_lu_prev = np.zeros(n, dtype=np.int16)
        consec_lu_prev[1:] = consec_lu[:-1]

        # History check: >= 60 bars and trading continuous recently
        hist60_ok = np.zeros(n, dtype=bool)
        if n >= 60:
            hist60_ok[59:] = True
        hist81_ok = np.zeros(n, dtype=bool)
        if n >= 81:
            hist81_ok[80:] = (d_idx[80:] - d_idx[:-80]) == 80

        # Rolling features
        s_amt = pd.Series(amount)
        s_vol = pd.Series(vol)
        s_trn = pd.Series(turnover)
        s_ac = pd.Series(adj_close)
        s_ao = pd.Series(adj_open)
        s_ah = pd.Series(adj_high)
        s_al = pd.Series(adj_low)
        s_lu = pd.Series(is_lu_close.astype(np.int8))
        s_touch = pd.Series(is_touched_lu.astype(np.int8))
        s_ret = pd.Series(ret_1d)

        avg_amt_20 = s_amt.rolling(20, min_periods=20).mean().shift(1).to_numpy()
        avg_vol_20 = s_vol.rolling(20, min_periods=20).mean().shift(1).to_numpy()
        vol_ratio20 = np.where(avg_vol_20 > 0, vol / avg_vol_20, np.nan)
        prev_vol = s_vol.shift(1).to_numpy()
        vol_ratio1 = np.where(prev_vol > 0, vol / prev_vol, np.nan)
        prev_amt = s_amt.shift(1).to_numpy()
        amt_ratio1 = np.where(prev_amt > 0, amount / prev_amt, np.nan)
        trn_ma5 = s_trn.rolling(5, min_periods=3).mean().to_numpy()

        # Position & trend
        min_low_60 = s_al.rolling(60, min_periods=60).min().shift(1).to_numpy()
        max_high_60 = s_ah.rolling(60, min_periods=60).max().shift(1).to_numpy()
        ac_prev = s_ac.shift(1).to_numpy()
        ah_prev = s_ah.shift(1).to_numpy()
        ao_prev = s_ao.shift(1).to_numpy()
        rng60 = max_high_60 - min_low_60
        pos60_prev = np.where(rng60 > 1e-9, (ac_prev - min_low_60) / rng60, np.nan)

        ma20 = s_ac.rolling(20, min_periods=20).mean().to_numpy()
        ma60 = s_ac.rolling(60, min_periods=60).mean().to_numpy()
        ma20_dist = np.where(ma20 > 0, adj_close / ma20 - 1.0, np.nan)
        ma60_dist = np.where(ma60 > 0, adj_close / ma60 - 1.0, np.nan)

        ret5_prev = np.where(s_ac.shift(6).to_numpy() > 0, ac_prev / s_ac.shift(6).to_numpy() - 1.0, np.nan)
        ret20 = np.where(s_ac.shift(20).to_numpy() > 0, adj_close / s_ac.shift(20).to_numpy() - 1.0, np.nan)
        ret60 = np.where(s_ac.shift(60).to_numpy() > 0, adj_close / s_ac.shift(60).to_numpy() - 1.0, np.nan)
        vol20_std = s_ret.rolling(20, min_periods=15).std().shift(1).to_numpy()

        # Breakout & left-pressure (左压)
        max_high_20 = s_ah.rolling(20, min_periods=20).max().shift(1).to_numpy()
        min_low_20 = s_al.rolling(20, min_periods=20).min().shift(1).to_numpy()
        pre20_amp = np.where(min_low_20 > 0, max_high_20 / min_low_20 - 1.0, np.nan)
        breakout20 = adj_close > max_high_20

        # Simplified left-pressure breakthrough: vol_T >= 0.9 * max(vol in past 20 days)
        max_vol_20_prev = s_vol.rolling(20, min_periods=5).max().shift(1).to_numpy()
        left_press_ok = vol >= 0.9 * max_vol_20_prev

        # Recent limit-up counts
        lu_cnt_10_prev = s_lu.rolling(10, min_periods=1).sum().shift(1).fillna(0).to_numpy().astype(np.int8)
        lu_cnt_60_prev = s_lu.rolling(60, min_periods=1).sum().shift(1).fillna(0).to_numpy().astype(np.int8)
        lu_2_6 = s_lu.rolling(5, min_periods=1).sum().shift(2).fillna(0).to_numpy().astype(np.int8)
        touch_2_3 = s_touch.rolling(2, min_periods=1).sum().shift(1).fillna(0).to_numpy().astype(np.int8)

        # N=1 reclaim & entity engulfing
        n1_reclaim = (adj_close >= ah_prev - 1e-9) & (ac_prev < ah_prev - 1e-9)
        prev_body_top = np.maximum(ac_prev, ao_prev)
        engulf_prev = adj_close > prev_body_top + 1e-9
        prev_red_or_zb = (ac_prev < ao_prev) | (s_touch.shift(1).fillna(0).to_numpy() > 0)

        # 20-day box
        ac_prev20 = s_ac.shift(20).to_numpy()
        box20 = (pre20_amp <= 0.25) & (np.abs(np.where(ac_prev20 > 0, ac_prev / ac_prev20 - 1.0, np.nan)) <= 0.10)

        std_id = f"{code}.{'SH' if mkt == 'sh' else 'SZ'}"
        name = names.get(sec_id, "")
        is_st_now = ("ST" in name.upper()) or ("退" in name)
        meta_rows.append((sec_id, std_id, name, board, limit_pct, is_st_now, int(dates[0]), int(dates[-1]), n))

        records.append(
            pd.DataFrame(
                {
                    "sec_id": sec_id,
                    "std_id": std_id,
                    "date": dates,
                    "d_idx": d_idx,
                    "open": open_p.astype(np.float32),
                    "high": high_p.astype(np.float32),
                    "low": low_p.astype(np.float32),
                    "close": close_p.astype(np.float32),
                    "amount": amount.astype(np.float64),
                    "vol": vol.astype(np.float64),
                    "adj_factor": adj_factor.astype(np.float64),
                    "ref_prev_close": ref_prev_close.astype(np.float32),
                    "ret_1d": ret_1d.astype(np.float32),
                    "open_gap": open_gap.astype(np.float32),
                    "body_ret": body_ret.astype(np.float32),
                    "vwap_ret": vwap_ret.astype(np.float32),
                    "turnover": turnover.astype(np.float32),
                    "trn_ma5": trn_ma5.astype(np.float32),
                    "float_cap": float_cap.astype(np.float64),
                    "is_lu_close": is_lu_close,
                    "is_lu_open": is_lu_open,
                    "is_yzb": is_yzb,
                    "is_tzb": is_tzb,
                    "is_ld_close": is_ld_close,
                    "is_ld_open": is_ld_open,
                    "is_touched_lu": is_touched_lu,
                    "is_zhaban": is_zhaban,
                    "consec_lu": consec_lu,
                    "consec_lu_prev": consec_lu_prev,
                    "hist60_ok": hist60_ok,
                    "hist81_ok": hist81_ok,
                    "avg_amt_20": avg_amt_20.astype(np.float64),
                    "vol_ratio20": vol_ratio20.astype(np.float32),
                    "vol_ratio1": vol_ratio1.astype(np.float32),
                    "amt_ratio1": amt_ratio1.astype(np.float32),
                    "pos60_prev": pos60_prev.astype(np.float32),
                    "ma20_dist": ma20_dist.astype(np.float32),
                    "ma60_dist": ma60_dist.astype(np.float32),
                    "ret5_prev": ret5_prev.astype(np.float32),
                    "ret20": ret20.astype(np.float32),
                    "ret60": ret60.astype(np.float32),
                    "vol20_std": vol20_std.astype(np.float32),
                    "pre20_amp": pre20_amp.astype(np.float32),
                    "breakout20": breakout20,
                    "left_press_ok": left_press_ok,
                    "box20": box20,
                    "n1_reclaim": n1_reclaim,
                    "engulf_prev": engulf_prev,
                    "prev_red_or_zb": prev_red_or_zb,
                    "lu_cnt_10_prev": lu_cnt_10_prev,
                    "lu_cnt_60_prev": lu_cnt_60_prev,
                    "lu_2_6": lu_2_6,
                    "touch_2_3": touch_2_3,
                    "is_st_now": is_st_now,
                }
            )
        )
        if (idx_s + 1) % 800 == 0:
            print(f"      Processed {idx_s + 1}/{len(sec_list)} stocks ({time.time() - t0:.1f}s)...")

    print("[4/5] Building market sentiment & regime panel (strictly known at T close) ...")
    panel = pd.concat(records, ignore_index=True)
    for col in ["sec_id", "std_id"]:
        panel[col] = panel[col].astype("category")

    # Market sentiment computed on valid non-ST liquid main-board stocks
    valid_m = (~panel["is_st_now"]) & (panel["hist60_ok"])
    p_m = panel[valid_m]
    grp = p_m.groupby("d_idx", sort=True)

    sent = pd.DataFrame(index=sh_df["d_idx"])
    sent["date"] = sh_df.set_index("d_idx")["date"]
    sent["sh_close"] = sh_df.set_index("d_idx")["sh_close"]
    sent["sh_ret"] = sh_df.set_index("d_idx")["sh_ret"]
    sent["sh_above_ma20"] = sh_df.set_index("d_idx")["sh_above_ma20"]
    sent["sh_ret5"] = sh_df.set_index("d_idx")["sh_ret5"]

    sent["n_stocks"] = grp.size()
    sent["lu_cnt"] = grp["is_lu_close"].sum()
    sent["yzb_cnt"] = grp["is_yzb"].sum()
    sent["zb_cnt"] = grp["is_zhaban"].sum()
    sent["ld_cnt"] = grp["is_ld_close"].sum()
    sent["max_lb"] = grp["consec_lu"].max()
    sent["lb2_cnt"] = grp["consec_lu"].apply(lambda s: (s >= 2).sum())
    sent["lb3_cnt"] = grp["consec_lu"].apply(lambda s: (s >= 3).sum())
    sent["breadth"] = grp["ret_1d"].apply(lambda s: (s > 0).mean())
    sent["zb_rate"] = sent["zb_cnt"] / np.maximum(sent["lu_cnt"] + sent["zb_cnt"], 1)
    sent["ld_ratio"] = sent["ld_cnt"] / np.maximum(sent["n_stocks"], 1)

    # Yesterday's limit-up stocks' today return (strictly known at T close!)
    prev_lu = p_m[p_m["consec_lu_prev"] >= 1]
    prev_lb2 = p_m[p_m["consec_lu_prev"] >= 2]
    sent["zt_prem_ret"] = prev_lu.groupby("d_idx")["ret_1d"].mean()
    sent["zt_prem_open"] = prev_lu.groupby("d_idx")["open_gap"].mean()
    sent["zt_promo_rate"] = prev_lu.groupby("d_idx")["is_lu_close"].mean()  # 昨日涨停今日晋级率
    sent["lb2_prem_ret"] = prev_lb2.groupby("d_idx")["ret_1d"].mean()
    sent["lb2_promo_rate"] = prev_lb2.groupby("d_idx")["is_lu_close"].mean()  # 连板晋级率

    sent["max_lb_3d_max"] = sent["max_lb"].rolling(3, min_periods=1).max()
    sent["zt_prem_3d"] = sent["zt_prem_ret"].rolling(3, min_periods=1).mean()
    sent["lu_cnt_5d"] = sent["lu_cnt"].rolling(5, min_periods=1).mean()
    sent = sent.reset_index()

    print("[5/5] Saving parquet & calendar ...")
    panel.to_parquet(os.path.join(CACHE_DIR, "panel.parquet"), index=False)
    sent.to_parquet(os.path.join(CACHE_DIR, "sentiment.parquet"), index=False)
    pd.DataFrame(
        meta_rows,
        columns=["sec_id", "std_id", "name", "board", "limit_pct", "is_st_now", "first_date", "last_date", "n_bars"],
    ).to_parquet(os.path.join(CACHE_DIR, "meta.parquet"), index=False)
    np.save(os.path.join(CACHE_DIR, "calendar.npy"), cal_dates)

    print(f"DONE in {time.time() - t0:.1f}s! Panel={panel.shape}, Sentiment={sent.shape}, dates={cal_dates[0]}..{cal_dates[-1]}")
    print(sent.tail(5)[["date", "sh_close", "lu_cnt", "zb_rate", "ld_cnt", "max_lb", "zt_prem_ret", "lb2_promo_rate"]].to_string(index=False))


if __name__ == "__main__":
    build_dataset()
