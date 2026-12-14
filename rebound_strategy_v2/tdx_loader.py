"""Fast vectorized TDX daily data loader and cache builder."""
from __future__ import annotations

import pathlib
import struct
import time
import numpy as np

import sys
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from repo_paths import TDX_ROOT, TDX_VIPDOC as VIPDOC, TDX_HQ_CACHE as HQ_CACHE

CACHE_PATH = pathlib.Path(__file__).parent / "mainboard_cache.npz"

DAY_DTYPE = np.dtype([
    ("date", "<u4"),
    ("open", "<u4"),
    ("high", "<u4"),
    ("low", "<u4"),
    ("close", "<u4"),
    ("amount", "<f4"),
    ("vol", "<u4"),
    ("reserved", "<u4"),
])


def parse_tnf_names() -> dict[str, str]:
    """Parse shs.tnf and szs.tnf for stock names (360-byte records, name at offset 31)."""
    names: dict[str, str] = {}
    for fn, prefix in [("shs.tnf", "sh"), ("szs.tnf", "sz")]:
        p = HQ_CACHE / fn
        if not p.exists():
            continue
        data = p.read_bytes()
        rec_len = 360
        if (len(data) - 50) % rec_len != 0:
            rec_len = 314
        for i in range(50, len(data) - rec_len + 1, rec_len):
            rec = data[i:i + rec_len]
            code = rec[:6].decode("ascii", errors="ignore").strip("\x00 ")
            if len(code) == 6 and code.isdigit():
                name = rec[31:63].split(b"\x00")[0].decode("gbk", errors="ignore").strip()
                names[f"{prefix}{code}"] = name
    return names


def is_st_or_delist(name: str) -> bool:
    u = name.upper()
    return ("ST" in u) or ("退" in name)


def load_calendar() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load sh000001.day as master trading calendar and index OHLC."""
    arr = np.fromfile(VIPDOC / "sh" / "lday" / "sh000001.day", dtype=DAY_DTYPE)
    dates = arr["date"].astype(np.int32)
    idx_open = arr["open"].astype(np.float64) / 100.0
    idx_high = arr["high"].astype(np.float64) / 100.0
    idx_low = arr["low"].astype(np.float64) / 100.0
    idx_close = arr["close"].astype(np.float64) / 100.0
    return dates, idx_open, idx_high, idx_low, idx_close


def build_cache(force: bool = False) -> pathlib.Path:
    if CACHE_PATH.exists() and not force:
        return CACHE_PATH

    t0 = time.time()
    names = parse_tnf_names()
    dates, idx_o, idx_h, idx_l, idx_c = load_calendar()
    date_to_idx = {int(d): i for i, d in enumerate(dates)}
    n_dates = len(dates)

    # Collect Main Board files: sh60*.day, sz00*.day (non-ST, non-delist)
    files: list[tuple[str, pathlib.Path]] = []
    for p in sorted((VIPDOC / "sh" / "lday").glob("sh60*.day")):
        sym = p.stem
        if not is_st_or_delist(names.get(sym, "")):
            files.append((sym, p))
    for p in sorted((VIPDOC / "sz" / "lday").glob("sz00*.day")):
        sym = p.stem
        if not is_st_or_delist(names.get(sym, "")):
            files.append((sym, p))

    n_stocks = len(files)
    codes = np.array([f[0][2:] for f in files], dtype="U6")
    symbols = np.array([f[0] for f in files], dtype="U8")
    stock_names = np.array([names.get(f[0], "") for f in files], dtype="U16")

    open_m = np.full((n_dates, n_stocks), np.nan, dtype=np.float32)
    high_m = np.full((n_dates, n_stocks), np.nan, dtype=np.float32)
    low_m = np.full((n_dates, n_stocks), np.nan, dtype=np.float32)
    close_m = np.full((n_dates, n_stocks), np.nan, dtype=np.float32)
    amt_m = np.full((n_dates, n_stocks), np.nan, dtype=np.float64)
    vol_m = np.full((n_dates, n_stocks), np.nan, dtype=np.float64)

    for j, (_, p) in enumerate(files):
        arr = np.fromfile(p, dtype=DAY_DTYPE)
        if len(arr) == 0:
            continue
        d_arr = arr["date"].astype(np.int32)
        # Map dates using searchsorted on sorted calendar
        pos = np.searchsorted(dates, d_arr)
        valid = (pos < n_dates) & (dates[np.minimum(pos, n_dates - 1)] == d_arr)
        pos = pos[valid]
        sub = arr[valid]
        open_m[pos, j] = sub["open"].astype(np.float32) / 100.0
        high_m[pos, j] = sub["high"].astype(np.float32) / 100.0
        low_m[pos, j] = sub["low"].astype(np.float32) / 100.0
        close_m[pos, j] = sub["close"].astype(np.float32) / 100.0
        amt_m[pos, j] = sub["amount"].astype(np.float64)
        vol_m[pos, j] = sub["vol"].astype(np.float64)

    np.savez(
        CACHE_PATH,
        dates=dates,
        codes=codes,
        symbols=symbols,
        names=stock_names,
        open=open_m,
        high=high_m,
        low=low_m,
        close=close_m,
        amount=amt_m,
        vol=vol_m,
        idx_open=idx_o,
        idx_high=idx_h,
        idx_low=idx_l,
        idx_close=idx_c,
    )
    print(f"Built cache: {n_dates} dates ({dates[0]}..{dates[-1]}), {n_stocks} main-board non-ST stocks in {time.time()-t0:.2f}s")
    return CACHE_PATH


def load_data() -> dict[str, np.ndarray]:
    if not CACHE_PATH.exists():
        build_cache()
    d = np.load(CACHE_PATH, allow_pickle=False)
    return {k: d[k] for k in d.files}


if __name__ == "__main__":
    build_cache(force=True)
