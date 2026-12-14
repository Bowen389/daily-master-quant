import os
import sys
import glob
import struct
import numpy as np
import pandas as pd

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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
    rec_len = 360 if (len(raw) - 50) % 360 == 0 else 314
    for offset in range(50, len(raw) - rec_len + 1, rec_len):
        chunk = raw[offset : offset + rec_len]
        code = chunk[:6].decode("gbk", errors="ignore").strip("\x00 ")
        name_bytes = chunk[23:50].lstrip(b"\x00").split(b"\x00")[0]
        name = name_bytes.decode("gbk", errors="ignore").strip()
        if code and name:
            names[code] = name
    return names


def read_tail_day(path: str, tail_n: int = 160):
    sz = os.path.getsize(path)
    n = sz // 32
    if n < 130:
        return None
    take = min(n, tail_n)
    with open(path, "rb") as f:
        f.seek((n - take) * 32)
        buf = f.read(take * 32)
    dt = np.dtype([
        ("date", "<u4"), ("open", "<u4"), ("high", "<u4"),
        ("low", "<u4"), ("close", "<u4"), ("amount", "<f4"),
        ("volume", "<u4"), ("reserved", "<u4"),
    ])
    return np.frombuffer(buf, dtype=dt)


def is_valid_ashare(market: str, code: str) -> bool:
    if market == "sh":
        return code.startswith(("600", "601", "603", "605", "688"))
    if market == "sz":
        return code.startswith(("000", "001", "002", "003", "300", "301"))
    return False


def main():
    # 1. Check latest date & benchmark regime
    csi_arr = read_tail_day(os.path.join(VIPDOC, "sh", "lday", "sh000852.day"), 100)
    hs_arr = read_tail_day(os.path.join(VIPDOC, "sh", "lday", "sh000300.day"), 100)
    latest_date = int(csi_arr["date"][-1])

    csi_c = csi_arr["close"].astype(np.float64) / 100.0
    csi_m20 = csi_c[-20:].mean()
    csi_m60 = csi_c[-60:].mean()
    csi_ret1 = (csi_c[-1] / csi_c[-2] - 1.0) * 100

    hs_c = hs_arr["close"].astype(np.float64) / 100.0
    hs_m20 = hs_c[-20:].mean()
    hs_ret1 = (hs_c[-1] / hs_c[-2] - 1.0) * 100

    print(f"=== 本地通达信最新交易日: {latest_date} ===")
    print(f"  中证1000 (000852): {csi_c[-1]:.2f} ({csi_ret1:+.2f}%) | MA20={csi_m20:.2f} | MA60={csi_m60:.2f}")
    print(f"  沪深300  (000300): {hs_c[-1]:.2f} ({hs_ret1:+.2f}%) | MA20={hs_m20:.2f}")
    if csi_c[-1] > csi_m20 and csi_c[-1] > csi_m60:
        print("  大盘红绿灯: [绿灯] 中证1000同时站上MA20与MA60 -> 正常开仓窗口")
    elif csi_c[-1] > csi_m20:
        print("  大盘红绿灯: [黄灯] 中证1000 > MA20 但仍在 MA60 下方 -> 系统允许开仓，但实盘建议轻仓/半仓试错")
    else:
        print("  大盘红绿灯: [红灯] 中证1000 < MA20 -> 策略禁止新开仓，空仓观望")

    # 2. Load names & gbbq cache for ex-div safety
    sh_names = parse_tnf(os.path.join(HQ_CACHE, "shs.tnf"))
    sz_names = parse_tnf(os.path.join(HQ_CACHE, "szs.tnf"))
    pq_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gbbq_cache.parquet")
    gbbq_map = {}
    if os.path.exists(pq_path):
        gdf = pd.read_parquet(pq_path)
        gdf = gdf[gdf["datetime"] >= int(csi_arr["date"][0])]
        for r in gdf.itertuples(index=False):
            key = f"{'sh' if r.market == 1 else 'sz'}{r.code}"
            gbbq_map.setdefault(key, []).append(
                (int(r.datetime), float(r.hongli_panqianliutong), float(r.peigujia_qianzongguben),
                 float(r.songgu_qianzongguben), float(r.peigu_houzongguben))
            )

    strict_a = []      # V8-终极版 A (MA5 > MA20)
    strict_b = []      # V8-终极版 B (MA5 > MA10 > MA20)
    watchlist = []     # 明日预备观察池 (已满足启动阳 + 短整理6~21天不破底 + 3日地量<=55% + 低拥挤<=1.2亿 + MA20抬头/接近抬头 + MA60稳健)

    for market in ("sh", "sz"):
        names_dict = sh_names if market == "sh" else sz_names
        for path in sorted(glob.glob(os.path.join(VIPDOC, market, "lday", f"{market}*.day"))):
            sym = os.path.basename(path)[:-4]
            code = sym[2:]
            if not is_valid_ashare(market, code):
                continue
            name = names_dict.get(code, "")
            if ("ST" in name.upper()) or ("退" in name):
                continue

            arr = read_tail_day(path, 160)
            if arr is None or int(arr["date"][-1]) != latest_date:
                continue

            d_arr = arr["date"].astype(np.int32)
            o = arr["open"].astype(np.float64) / 100.0
            h = arr["high"].astype(np.float64) / 100.0
            l = arr["low"].astype(np.float64) / 100.0
            c = arr["close"].astype(np.float64) / 100.0
            v = arr["volume"].astype(np.float64)
            amt = arr["amount"].astype(np.float64)

            if v[-1] <= 0:
                continue

            # Apply recent ex-div adjustment if any
            lim = 0.20 if code.startswith(("300", "301", "688")) else 0.10
            fac = np.ones(len(d_arr), dtype=np.float64)
            ref_prev = np.empty(len(d_arr), dtype=np.float64)
            ref_prev[0] = np.nan
            ref_prev[1:] = c[:-1]
            for ev_d, fh, pgj, szg, pg in gbbq_map.get(sym, []):
                pos = int(np.searchsorted(d_arr, ev_d))
                if 0 < pos < len(d_arr) and c[pos - 1] > 0:
                    p_ref = (c[pos - 1] - fh / 10.0 + (pg / 10.0) * pgj) / (1.0 + szg / 10.0 + pg / 10.0)
                    if p_ref > 0:
                        ref_prev[pos] = p_ref
                        ratio = c[pos - 1] / p_ref
                        if 0.2 < ratio < 10.0:
                            fac[pos:] *= ratio

            # Exact limit-up on raw
            up_px = np.round(ref_prev * (1.0 + lim) + 1e-8, 2)
            is_lu = (c >= up_px - 0.005) & (c >= h - 0.005) & (ref_prev > 0)
            if is_lu[-1]:
                continue

            # Adjusted OHLC
            ao, ah, al, ac = o * fac, h * fac, l * fac, c * fac
            ret1 = np.empty_like(ac)
            ret1[0] = np.nan
            ret1[1:] = ac[1:] / ac[:-1] - 1.0

            # Rolling MAs
            s_c = pd.Series(ac)
            s_v = pd.Series(v)
            ma5 = s_c.rolling(5).mean().to_numpy()
            ma10 = s_c.rolling(10).mean().to_numpy()
            ma20 = s_c.rolling(20).mean().to_numpy()
            ma60 = s_c.rolling(60).mean().to_numpy()
            vma3 = s_v.rolling(3).mean().to_numpy()
            vma5 = s_v.rolling(5).mean().to_numpy()
            vma20 = s_v.rolling(20).mean().to_numpy()
            amt20 = pd.Series(amt).rolling(20).mean().to_numpy()
            hhv120 = pd.Series(ah).rolling(120, min_periods=80).max().to_numpy()
            llv120 = pd.Series(al).rolling(120, min_periods=80).min().to_numpy()

            # Check liquidity cap first (fast reject)
            if np.isnan(amt20[-1]) or amt20[-1] < 2e7 or amt20[-1] > 1.2e8:
                continue

            # Identify low-position boom launch bars in the past 40 bars
            n_b = len(ac)
            launch_idx = None
            for i in range(n_b - 2, max(20, n_b - 25), -1):
                if (ret1[i] >= 0.06 or is_lu[i]) and (ac[i] > ao[i]) and (ah[i] > al[i] * 1.001):
                    if v[i] >= vma20[i - 1] * 2.0:
                        pos120_i = (ac[i] - llv120[i]) / (hhv120[i] - llv120[i] + 1e-6)
                        if pos120_i <= 0.60:
                            # Ensure first launch in prior 10 bars
                            prior_ok = True
                            for k in range(max(1, i - 10), i):
                                if (ret1[k] >= 0.06 or is_lu[k]) and (ac[k] > ao[k]) and (v[k] >= vma20[k - 1] * 2.0):
                                    prior_ok = False
                                    break
                            if prior_ok:
                                launch_idx = i
                                break

            if launch_idx is None:
                continue

            d_fb = (n_b - 1) - launch_idx
            if not (5 <= d_fb <= 22):
                continue

            # No break below launch low during consolidation
            if np.min(ac[launch_idx + 1 :]) < al[launch_idx] * 0.97:
                continue

            # Pre-ignition 3-day dry-up
            shrink3_prev = vma3[-2] / (v[launch_idx] + 1e-6)
            shrink3_now = vma3[-1] / (v[launch_idx] + 1e-6)

            # MA20 streak
            streak = 0
            for k in range(n_b - 1, 0, -1):
                if ma20[k] > ma20[k - 1]:
                    streak += 1
                else:
                    break

            ma60_ok = (not np.isnan(ma60[-6])) and (ma60[-1] >= ma60[-6] * 0.99)
            if not ma60_ok:
                continue

            tvr = v[-1] / (vma5[-2] + 1e-6)
            dod = v[-1] / (v[-2] + 1e-6)
            up_sh = (ah[-1] - ac[-1]) / (ac[-1] + 1e-6)

            # Strict V8-A / V8-B check
            cross_3d = (
                ((ma5[-1] > ma10[-1]) and (ma5[-2] <= ma10[-2]))
                or ((ma5[-1] > ma10[-1]) and (ma5[-2] > ma10[-2]) and (ma5[-3] <= ma10[-3]))
                or ((ma5[-1] > ma10[-1]) and (ma5[-2] > ma10[-2]) and (ma5[-3] > ma10[-3]) and (ma5[-4] <= ma10[-4]))
            )
            is_v8a = (
                (6 <= d_fb <= 22)
                and (amt20[-1] <= 1.0e8)
                and (shrink3_prev <= 0.50)
                and (1 <= streak <= 6)
                and (ma20[-1] >= ma20[-2] * 1.001)
                and (ac[-1] > ma20[-1])
                and cross_3d
                and (ma5[-1] > ma20[-1])
                and (ma10[-1] >= ma10[-2] * 0.99)
                and (1.30 <= tvr <= 3.5)
                and (dod >= 1.20)
                and (v[-1] <= v[launch_idx] * 1.20)
                and (ac[-1] > ao[-1])
                and (0.008 <= ret1[-1] <= 0.06)
                and (up_sh <= 0.025)
            )

            info = {
                "sym": sym, "name": name, "close": c[-1], "ret1": ret1[-1] * 100,
                "d_fb": d_fb, "fb_date": int(d_arr[launch_idx]), "amt20_m": amt20[-1] / 1e6,
                "shrink3": shrink3_now, "shrink3_prev": shrink3_prev,
                "streak": streak, "tvr": tvr, "dod": dod,
                "ma5_gt_10": ma5[-1] > ma10[-1], "ma10_gt_20": ma10[-1] > ma20[-1],
                "c_gt_20": ac[-1] > ma20[-1],
            }

            if is_v8a:
                strict_a.append(info)
                if ma10[-1] > ma20[-1]:
                    strict_b.append(info)
            else:
                # Watchlist: already coiled (shrink3_now <= 0.50, 5~21d, C >= MA20*0.985, MA20 up<=6d or flat, amt<=1.0e8)
                if (amt20[-1] <= 1.0e8) and (shrink3_now <= 0.50) and (ac[-1] >= ma20[-1] * 0.985) and (streak <= 6) and (ma20[-1] >= ma20[-2] * 0.998):
                    watchlist.append(info)

    print(f"\n=== 1. 今日严格触发 V8-终极版 A (MA5>MA20): {len(strict_a)} 只 ===")
    for x in sorted(strict_a, key=lambda r: (r["amt20_m"], r["shrink3_prev"])):
        b_tag = " [同时满足V8-B严格多头]" if x["ma10_gt_20"] else ""
        print(
            f"  ★ {x['sym']} {x['name']:6s} | 收:{x['close']:6.2f} ({x['ret1']:+5.2f}%) | "
            f"首阳:{x['fb_date']}(隔{x['d_fb']:2d}天) | MA20连涨:{x['streak']}天 | "
            f"3日缩量:{x['shrink3_prev']:.2f} | 量比:{x['tvr']:.2f}x | 20日均额:{x['amt20_m']:5.1f}百万{b_tag}"
        )

    print(f"\n=== 2. 明日预备观察池 (已完成首阳+短整理不破底+3日地量<=50%+MA60稳健，待放量金叉): {len(watchlist)} 只 ===")
    watchlist.sort(key=lambda r: (-int(r["c_gt_20"]), -int(r["ma5_gt_10"]), r["shrink3"], r["amt20_m"]))
    for x in watchlist[:15]:
        status = []
        status.append("站上MA20" if x["c_gt_20"] else "贴近MA20")
        status.append("MA5>10" if x["ma5_gt_10"] else "待金叉")
        print(
            f"  - {x['sym']} {x['name']:6s} | 收:{x['close']:6.2f} ({x['ret1']:+5.2f}%) | "
            f"首阳:{x['fb_date']}(隔{x['d_fb']:2d}天) | MA20连涨:{x['streak']}天 | "
            f"当前3日缩量:{x['shrink3']:.2f} | 20日均额:{x['amt20_m']:5.1f}百万 | {' / '.join(status)}"
        )


if __name__ == "__main__":
    main()
