import os
import sys
import glob
import struct
import json
import numpy as np
import pandas as pd
from pytdx.reader import GbbqReader

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(OUT_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
from repo_paths import TDX_ROOT as _TDX_ROOT, TDX_VIPDOC as _VIPDOC, TDX_HQ_CACHE as _HQ_CACHE

TDX_ROOT = str(_TDX_ROOT)
VIPDOC = str(_VIPDOC)
HQ_CACHE = str(_HQ_CACHE)


def parse_tnf(tnf_path: str) -> dict[str, str]:
    names = {}
    if not os.path.exists(tnf_path):
        return names
    with open(tnf_path, "rb") as f:
        raw = f.read()
    # Determine record size (360 in newer TDX, 314 in older)
    rec_len = 360 if (len(raw) - 50) % 360 == 0 else 314
    for offset in range(50, len(raw) - rec_len + 1, rec_len):
        chunk = raw[offset : offset + rec_len]
        code = chunk[:6].decode("gbk", errors="ignore").strip("\x00 ")
        # Name sits around bytes 23..50; strip leading/trailing null bytes
        name_bytes = chunk[23:50].lstrip(b"\x00").split(b"\x00")[0]
        name = name_bytes.decode("gbk", errors="ignore").strip()
        if code and name:
            names[code] = name
    return names


def read_day_file(path: str):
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
    arr = np.frombuffer(buf[: n * 32], dtype=dt)
    return arr


def load_gbbq_cached() -> pd.DataFrame:
    pq_path = os.path.join(OUT_DIR, "gbbq_cache.parquet")
    if os.path.exists(pq_path):
        return pd.read_parquet(pq_path)
    print("Parsing TDX gbbq file (one-time)...")
    df = GbbqReader().get_df(os.path.join(HQ_CACHE, "gbbq"))
    # Keep only category == 1 (除权除息)
    df = df[df["category"] == 1].copy()
    df.to_parquet(pq_path, index=False)
    print(f"Saved gbbq_cache.parquet ({len(df)} ex-div rows)")
    return df


def is_valid_ashare(market: str, code: str) -> bool:
    if market == "sh":
        return code.startswith(("600", "601", "603", "605", "688"))
    if market == "sz":
        return code.startswith(("000", "001", "002", "003", "300", "301"))
    return False


def main():
    # 1. Load stock names
    sh_names = parse_tnf(os.path.join(HQ_CACHE, "shs.tnf"))
    sz_names = parse_tnf(os.path.join(HQ_CACHE, "szs.tnf"))
    print(f"Loaded names: SH={len(sh_names)}, SZ={len(sz_names)}")
    print("Sample 600519:", sh_names.get("600519"), "000001:", sz_names.get("000001"))

    # 2. Load master calendar from sh000001
    idx_files = {
        "sh000001": os.path.join(VIPDOC, "sh", "lday", "sh000001.day"),
        "sh000300": os.path.join(VIPDOC, "sh", "lday", "sh000300.day"),
        "sh000852": os.path.join(VIPDOC, "sh", "lday", "sh000852.day"),
        "sh000905": os.path.join(VIPDOC, "sh", "lday", "sh000905.day"),
        "sz399006": os.path.join(VIPDOC, "sz", "lday", "sz399006.day"),
    }
    sh01 = read_day_file(idx_files["sh000001"])
    dates = sh01["date"].astype(np.int32)
    n_dates = len(dates)
    date_to_idx = {int(d): i for i, d in enumerate(dates)}
    print(f"Master calendar: {n_dates} trading days ({dates[0]} -> {dates[-1]})")

    indices_close = {}
    for k, p in idx_files.items():
        arr = read_day_file(p)
        c = np.full(n_dates, np.nan, dtype=np.float32)
        if arr is not None:
            for row_d, row_c in zip(arr["date"], arr["close"]):
                idx = date_to_idx.get(int(row_d))
                if idx is not None:
                    c[idx] = row_c / 100.0
        indices_close[k] = c

    # 3. Load GBBQ ex-dividend events
    gbbq = load_gbbq_cached()
    # Map (market_str, code) -> list of (datetime_int, fenhong, peigujia, songzhuangu, peigu)
    # In pytdx gbbq: market 0 = sz, 1 = sh
    gbbq_map = {}
    for row in gbbq.itertuples(index=False):
        m_str = "sh" if row.market == 1 else "sz"
        key = f"{m_str}{row.code}"
        gbbq_map.setdefault(key, []).append(
            (
                int(row.datetime),
                float(row.hongli_panqianliutong),
                float(row.peigujia_qianzongguben),
                float(row.songgu_qianzongguben),
                float(row.peigu_houzongguben),
            )
        )

    # 4. Scan all A-share .day files
    file_list = []
    for market in ("sh", "sz"):
        pattern = os.path.join(VIPDOC, market, "lday", f"{market}*.day")
        for p in sorted(glob.glob(pattern)):
            fname = os.path.basename(p)[:-4]  # e.g. sh600519
            code = fname[2:]
            if is_valid_ashare(market, code):
                file_list.append((market, code, fname, p))

    n_stocks = len(file_list)
    print(f"Loading {n_stocks} A-share .day files...")

    # Allocate 2D arrays (n_dates, n_stocks)
    raw_open = np.full((n_dates, n_stocks), np.nan, dtype=np.float32)
    raw_high = np.full((n_dates, n_stocks), np.nan, dtype=np.float32)
    raw_low = np.full((n_dates, n_stocks), np.nan, dtype=np.float32)
    raw_close = np.full((n_dates, n_stocks), np.nan, dtype=np.float32)
    adj_factor = np.ones((n_dates, n_stocks), dtype=np.float32)
    volume = np.zeros((n_dates, n_stocks), dtype=np.float32)
    amount = np.zeros((n_dates, n_stocks), dtype=np.float32)
    is_limit_up = np.zeros((n_dates, n_stocks), dtype=np.bool_)
    is_limit_down = np.zeros((n_dates, n_stocks), dtype=np.bool_)

    symbols = []
    names = []
    is_st = np.zeros(n_stocks, dtype=np.bool_)
    limit_pct_arr = np.zeros(n_stocks, dtype=np.float32)

    for j, (market, code, sym, path) in enumerate(file_list):
        symbols.append(sym)
        name = (sh_names if market == "sh" else sz_names).get(code, "")
        names.append(name)
        st_flag = ("ST" in name.upper()) or ("退" in name)
        is_st[j] = st_flag

        # Limit ratio: 20% for 300/301/688, 5% for ST mainboard, 10% for mainboard
        if code.startswith(("300", "301", "688")):
            lim = 0.20
        elif st_flag:
            lim = 0.05
        else:
            lim = 0.10
        limit_pct_arr[j] = lim

        arr = read_day_file(path)
        if arr is None:
            continue

        # Map dates into master calendar
        d_arr = arr["date"].astype(np.int32)
        valid_mask = np.isin(d_arr, dates)
        if not np.any(valid_mask):
            continue
        arr = arr[valid_mask]
        d_arr = d_arr[valid_mask]
        idx_arr = np.searchsorted(dates, d_arr)

        o = arr["open"].astype(np.float32) / 100.0
        h = arr["high"].astype(np.float32) / 100.0
        l = arr["low"].astype(np.float32) / 100.0
        c = arr["close"].astype(np.float32) / 100.0
        v = arr["volume"].astype(np.float32)
        amt = arr["amount"].astype(np.float32)

        raw_open[idx_arr, j] = o
        raw_high[idx_arr, j] = h
        raw_low[idx_arr, j] = l
        raw_close[idx_arr, j] = c
        volume[idx_arr, j] = v
        amount[idx_arr, j] = amt

        # Build backward adjustment factor & exact ex-div reference price for limit-up detection
        events = gbbq_map.get(sym, [])
        # Sort events by date
        events_by_idx = {}
        for ev_date, fenhong, peigujia, songzhuangu, peigu in events:
            if ev_date < dates[0] or ev_date > dates[-1]:
                continue
            # Find first trading day of this stock >= ev_date
            pos = np.searchsorted(d_arr, ev_date)
            if 0 < pos < len(d_arr):
                events_by_idx.setdefault(pos, []).append((fenhong, peigujia, songzhuangu, peigu))

        # Compute cumulative factor on stock's own trading days
        stock_factor = np.ones(len(d_arr), dtype=np.float64)
        ref_prev_c = np.empty(len(d_arr), dtype=np.float64)
        ref_prev_c[0] = np.nan
        ref_prev_c[1:] = c[:-1]

        for pos, ev_list in sorted(events_by_idx.items()):
            prev_c = float(c[pos - 1])
            if prev_c <= 0:
                continue
            p_ref = prev_c
            for fenhong, peigujia, songzhuangu, peigu in ev_list:
                div = fenhong / 10.0
                split = songzhuangu / 10.0
                rights = peigu / 10.0
                denom = 1.0 + split + rights
                if denom > 0:
                    p_ref = (p_ref - div + rights * peigujia) / denom
            if p_ref > 0:
                ref_prev_c[pos] = p_ref
                ratio = prev_c / p_ref
                if 0.2 < ratio < 10.0:
                    stock_factor[pos:] *= ratio

        adj_factor[idx_arr, j] = stock_factor.astype(np.float32)

        # Exact limit-up / limit-down detection (A-share 2-decimal rounding)
        # On day pos >= 1: limit_up_price = round(ref_prev_c * (1 + lim), 2)
        if len(d_arr) > 1:
            up_px = np.round(ref_prev_c[1:] * (1.0 + lim) + 1e-8, 2)
            dn_px = np.round(ref_prev_c[1:] * (1.0 - lim) + 1e-8, 2)
            lu = (c[1:] >= up_px - 0.005) & (c[1:] >= h[1:] - 0.005) & (ref_prev_c[1:] > 0)
            ld = (c[1:] <= dn_px + 0.005) & (c[1:] <= l[1:] + 0.005) & (ref_prev_c[1:] > 0)
            is_limit_up[idx_arr[1:], j] = lu
            is_limit_down[idx_arr[1:], j] = ld

    # Compute backward-adjusted OHLC
    adj_open = raw_open * adj_factor
    adj_high = raw_high * adj_factor
    adj_low = raw_low * adj_factor
    adj_close = raw_close * adj_factor

    out_npz = os.path.join(OUT_DIR, "tdx_cache.npz")
    np.savez_compressed(
        out_npz,
        dates=dates,
        adj_open=adj_open,
        adj_high=adj_high,
        adj_low=adj_low,
        adj_close=adj_close,
        raw_open=raw_open,
        raw_close=raw_close,
        volume=volume,
        amount=amount,
        is_limit_up=is_limit_up,
        is_limit_down=is_limit_down,
        is_st=is_st,
        limit_pct=limit_pct_arr,
        **{f"idx_{k}": v for k, v in indices_close.items()},
    )
    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"symbols": symbols, "names": names}, f, ensure_ascii=False)

    print(f"Done! Saved {out_npz} ({os.path.getsize(out_npz)/1e6:.1f} MB)")
    print(f"Total limit-up events detected: {int(is_limit_up.sum()):,}")
    print(f"ST stocks flagged: {int(is_st.sum())}")


if __name__ == "__main__":
    main()
