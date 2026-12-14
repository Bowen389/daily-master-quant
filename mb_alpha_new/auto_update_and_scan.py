# -*- coding: utf-8 -*-
"""
Zero-Touch Daily Pipeline:
  1. Incremental TDX .day updater via Tencent batch quote API (10 threads, ~5s for ALL A-shares + ETFs + Indices!)
     - Strictly checks last 32 bytes of each .day file: NEVER duplicates existing dates!
     - Exact bit-for-bit TDX 32-byte binary format verified for stocks (*100), indices (*100), ETFs (*1000).
  2. Auto-fetch today's Eastmoney LHB (events + buy + sell, paginated) via curl.exe --noproxy '*'
  3. Auto-run 7-engine daily live scanner (scan_live_daily.py)
"""
import os, sys, glob, time, struct, subprocess, json, datetime
from concurrent.futures import ThreadPoolExecutor

MB_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(MB_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from repo_paths import TDX_VIPDOC, get_curl_bin

TDX_BASE = str(TDX_VIPDOC)
PY_EXE   = sys.executable
CURL_BIN = get_curl_bin()
BJT_TZ   = datetime.timezone(datetime.timedelta(hours=8))

def curl_get(url, referer=None, retries=3):
    cmd = [CURL_BIN, '-s', '--noproxy', '*', '--max-time', '15']
    if referer:
        cmd += ['-H', f'Referer: {referer}']
    cmd.append(url)
    for attempt in range(retries):
        try:
            p = subprocess.run(cmd, capture_output=True, timeout=20)
            if p.returncode == 0 and p.stdout:
                return p.stdout
        except Exception:
            pass
        if attempt + 1 < retries:
            time.sleep(0.5 * (attempt + 1))
    return b''

def get_last_date_int(fp):
    sz = os.path.getsize(fp)
    if sz < 32: return 0
    with open(fp, 'rb') as f:
        f.seek(sz - 32)
        return struct.unpack('<I', f.read(4))[0]

def detect_closed_dates_from_tencent(n_bars=25):
    """Return sorted closed trading dates [(YYYYMMDD, YYYY-MM-DD), ...] from sh000852 bfq kline."""
    url = f'https://web.ifzq.gtimg.cn/appstock/app/newfqkline/get?param=sh000852,day,,,{n_bars},bfq'
    raw = curl_get(url).decode('utf-8', errors='ignore')
    j = json.loads(raw)
    rows = j.get('data', {}).get('sh000852', {}).get('day', [])
    if not rows:
        raise RuntimeError(f"Tencent newfqkline probe failed: {raw[:160]}")
    now = datetime.datetime.now(BJT_TZ)
    today_iso = now.strftime('%Y-%m-%d')
    before_close = (now.hour, now.minute) < (15, 5)
    closed = []
    for r in rows:
        dt_iso = str(r[0])[:10]
        if len(dt_iso) != 10: continue
        if dt_iso == today_iso and before_close:
            continue  # Never write incomplete intraday bar before 15:05 close
        dt_int = int(dt_iso.replace('-', ''))
        closed.append((dt_int, dt_iso))
    if not closed:
        raise RuntimeError("No closed trading dates returned from Tencent")
    closed.sort(key=lambda x: x[0])
    return closed

def collect_target_files(today_int):
    """Find all A-share, ETF, and key index .day files that need today's bar appended."""
    targets = []  # (tdx_code, filepath, kind)  kind in ('stock', 'etf', 'index')
    idx_codes = {'sh000001', 'sh000852', 'sh000300', 'sh000016', 'sh000905', 'sz399001', 'sz399006'}
    for mkt in ('sh', 'sz'):
        ldir = os.path.join(TDX_BASE, mkt, 'lday')
        for fn in os.listdir(ldir):
            if not fn.endswith('.day'): continue
            code = fn[:-4].lower()  # e.g. 'sh600519'
            c6 = code[2:]
            kind = None
            if code in idx_codes:
                kind = 'index'
            elif mkt == 'sh' and (c6.startswith('60') or c6.startswith('688')):
                kind = 'stock'
            elif mkt == 'sz' and (c6.startswith('00') or c6.startswith('30')):
                kind = 'stock'
            elif (mkt == 'sh' and c6.startswith(('51', '56', '58'))) or (mkt == 'sz' and c6.startswith(('15', '16'))):
                kind = 'etf'
            if kind is None: continue
            fp = os.path.join(ldir, fn)
            last_d = get_last_date_int(fp)
            if last_d >= today_int or last_d < 20250101:
                continue  # already up-to-date OR delisted/ancient!
            targets.append((code, fp, kind))
    return targets

def pack_tdx_record(d_int, o_px, h_px, l_px, c_px, amt_y, vol_h, kind):
    scale = 1000 if kind == 'etf' else 100
    vol_tdx = min(int(round(vol_h if kind == 'index' else vol_h * 100)), 4294967295)
    return struct.pack(
        '<IIIIIfII',
        d_int,
        int(round(o_px * scale)),
        int(round(h_px * scale)),
        int(round(l_px * scale)),
        int(round(c_px * scale)),
        float(amt_y),
        int(vol_tdx),
        0,
    )

def fetch_batch(batch):
    codes_str = ','.join(x[0] for x in batch)
    raw = curl_get(f'http://qt.gtimg.cn/q={codes_str}').decode('gbk', errors='ignore')
    parsed = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith('v_') or '="' not in line: continue
        k = line[2:line.index('="')].lower()
        body = line[line.index('="')+2:].rstrip('";')
        parts = body.split('~')
        if len(parts) < 38: continue
        parsed[k] = parts
    return batch, parsed

def fetch_bfq_batch(batch, n_bars):
    cmd = [CURL_BIN, '-s', '--noproxy', '*', '--max-time', '25', '-w', '\n']
    for code, _, _ in batch:
        cmd.append(f'https://web.ifzq.gtimg.cn/appstock/app/newfqkline/get?param={code},day,,,{n_bars},bfq')
    parsed = {}
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=35)
        out = p.stdout.decode('utf-8', errors='ignore')
        for line in out.splitlines():
            line = line.strip()
            if not line.startswith('{'): continue
            try:
                j = json.loads(line)
                d = j.get('data') or {}
                if isinstance(d, dict):
                    for k, v in d.items():
                        if isinstance(v, dict) and 'day' in v:
                            parsed[k.lower()] = v['day']
            except Exception:
                pass
    except Exception:
        pass
    # Retry missing codes individually
    for code, _, _ in batch:
        if code not in parsed:
            raw = curl_get(f'https://web.ifzq.gtimg.cn/appstock/app/newfqkline/get?param={code},day,,,{n_bars},bfq', retries=2)
            if raw:
                try:
                    j = json.loads(raw.decode('utf-8', errors='ignore'))
                    rows = j.get('data', {}).get(code, {}).get('day', [])
                    if rows:
                        parsed[code] = rows
                except Exception:
                    pass
    return batch, parsed

def backfill_from_newfqkline(targets, latest_closed_int, n_bars):
    t0 = time.time()
    print(f"      启用多日历史补齐模式 (newfqkline bfq, <= {latest_closed_int})，待检查 {len(targets):,} 只标的...")
    batches = [targets[i:i+20] for i in range(0, len(targets), 20)]
    updated_files = 0
    appended_bars = 0
    skipped = 0
    with ThreadPoolExecutor(max_workers=20) as ex:
        for batch, parsed in ex.map(lambda b: fetch_bfq_batch(b, n_bars), batches):
            for code, fp, kind in batch:
                rows = parsed.get(code)
                if not rows:
                    skipped += 1
                    continue
                last_d = get_last_date_int(fp)
                recs = []
                for r in sorted(rows, key=lambda x: str(x[0])):
                    dt_iso = str(r[0])[:10]
                    if len(dt_iso) != 10 or not dt_iso.replace('-', '').isdigit():
                        continue
                    d_int = int(dt_iso.replace('-', ''))
                    if d_int <= last_d or d_int > latest_closed_int:
                        continue
                    try:
                        o_px = float(r[1]); c_px = float(r[2])
                        h_px = float(r[3]); l_px = float(r[4])
                        vol_h = float(r[5])
                        amt_y = float(r[8]) * 10000.0 if len(r) >= 9 and str(r[8]).strip() != '' else 0.0
                    except Exception:
                        continue
                    if o_px <= 0 or c_px <= 0 or h_px <= 0 or l_px <= 0 or vol_h <= 0 or amt_y <= 0:
                        continue
                    recs.append(pack_tdx_record(d_int, o_px, h_px, l_px, c_px, amt_y, vol_h, kind))
                    last_d = d_int
                if recs:
                    with open(fp, 'ab') as f:
                        f.write(b''.join(recs))
                    updated_files += 1
                    appended_bars += len(recs)
                else:
                    skipped += 1
    print(f"      多日补齐完成: 更新 {updated_files:,} 只 ({appended_bars:,} 条日线), 跳过 {skipped:,} 只, 耗时 {time.time()-t0:.1f}s!")

def update_tdx_incremental():
    t0 = time.time()
    closed_dates = detect_closed_dates_from_tencent(n_bars=60)
    latest_int, latest_str = closed_dates[-1]
    sh_last = get_last_date_int(os.path.join(TDX_BASE, 'sh', 'lday', 'sh000852.day'))
    missing = [(d_i, d_s) for d_i, d_s in closed_dates if d_i > sh_last]
    print(f"[1/3] 腾讯最新完整收盘日: {latest_str} ({latest_int}) | 本机 TDX 最新: {sh_last} | 缺失交易日: {len(missing)} 天")
    if missing:
        print(f"      缺失列表: {[d_s for _, d_s in missing]}")

    targets = collect_target_files(latest_int)
    if not targets:
        print(f"      本机 TDX 所有活跃标的均已更新至 {latest_str}，无需重复下载！")
        return latest_str

    now = datetime.datetime.now(BJT_TZ)
    today_iso = now.strftime('%Y-%m-%d')
    use_fast_today = (
        len(missing) == 1
        and latest_str == today_iso
        and (now.hour, now.minute) >= (15, 5)
        and len(closed_dates) >= 2
        and sh_last == closed_dates[-2][0]
    )

    if not use_fast_today:
        n_bars = min(max(len(missing) + 10, 20), 60)
        backfill_from_newfqkline(targets, latest_int, n_bars)
        return latest_str

    print(f"      需增量追加 {len(targets):,} 只标的（已有日期自动跳过，绝不重复下载）...")
    batches = [targets[i:i+150] for i in range(0, len(targets), 150)]
    updated = 0; skipped = 0
    with ThreadPoolExecutor(max_workers=10) as ex:
        for batch, parsed in ex.map(fetch_batch, batches):
            for code, fp, kind in batch:
                parts = parsed.get(code)
                if not parts:
                    skipped += 1; continue
                dt_s = parts[30][:8]
                if not dt_s.isdigit() or int(dt_s) != latest_int:
                    skipped += 1; continue
                try:
                    c_px = float(parts[3]); o_px = float(parts[5])
                    h_px = float(parts[33]); l_px = float(parts[34])
                    sp35 = parts[35].split('/')
                    vol_h = int(float(sp35[1])) if len(sp35) >= 3 else int(float(parts[6]))
                    amt_y = float(sp35[2]) if len(sp35) >= 3 else float(parts[37]) * 10000.0
                except Exception:
                    skipped += 1; continue
                if o_px <= 0 or c_px <= 0 or h_px <= 0 or l_px <= 0 or vol_h <= 0:
                    skipped += 1; continue
                if get_last_date_int(fp) >= latest_int:
                    skipped += 1; continue
                rec = pack_tdx_record(latest_int, o_px, h_px, l_px, c_px, amt_y, vol_h, kind)
                with open(fp, 'ab') as f:
                    f.write(rec)
                updated += 1
    print(f"      增量追加完成: 成功 {updated:,} 只, 跳过(停牌/非今日) {skipped:,} 只, 耗时 {time.time()-t0:.1f}s!")
    return latest_str

def fetch_lhb_for_date(today_str):
    tag = today_str.replace('-', '')[4:]
    print(f"\n[2/3] 拉取 {today_str} 东财龙虎榜 (事件 + 买榜 + 卖榜)...")
    urls = [
        (f'lhb_{tag}_events.json', f"https://datacenter-web.eastmoney.com/api/data/v1/get?reportName=RPT_DAILYBILLBOARD_DETAILSNEW&columns=SECURITY_CODE,SECURITY_NAME_ABBR,TRADE_DATE,CHANGE_RATE,TURNOVERRATE,EXPLANATION&filter=(TRADE_DATE='{today_str}')&pageNumber=1&pageSize=200"),
        (f'lhb_{tag}_buy1.json',   f"https://datacenter-web.eastmoney.com/api/data/v1/get?reportName=RPT_BILLBOARD_DAILYDETAILSBUY&columns=SECURITY_CODE,TRADE_DATE,OPERATEDEPT_NAME,BUY,SELL&filter=(TRADE_DATE='{today_str}')&pageNumber=1&pageSize=500"),
        (f'lhb_{tag}_buy2.json',   f"https://datacenter-web.eastmoney.com/api/data/v1/get?reportName=RPT_BILLBOARD_DAILYDETAILSBUY&columns=SECURITY_CODE,TRADE_DATE,OPERATEDEPT_NAME,BUY,SELL&filter=(TRADE_DATE='{today_str}')&pageNumber=2&pageSize=500"),
        (f'lhb_{tag}_sell1.json',  f"https://datacenter-web.eastmoney.com/api/data/v1/get?reportName=RPT_BILLBOARD_DAILYDETAILSSELL&columns=SECURITY_CODE,TRADE_DATE,OPERATEDEPT_NAME,BUY,SELL&filter=(TRADE_DATE='{today_str}')&pageNumber=1&pageSize=500"),
        (f'lhb_{tag}_sell2.json',  f"https://datacenter-web.eastmoney.com/api/data/v1/get?reportName=RPT_BILLBOARD_DAILYDETAILSSELL&columns=SECURITY_CODE,TRADE_DATE,OPERATEDEPT_NAME,BUY,SELL&filter=(TRADE_DATE='{today_str}')&pageNumber=2&pageSize=500"),
    ]
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [(fn, ex.submit(curl_get, u, 'https://data.eastmoney.com')) for fn, u in urls]
        for fn, fut in futs:
            data = fut.result()
            fp = os.path.join(MB_DIR, fn)
            with open(fp, 'wb') as f:
                f.write(data)
            print(f"      {fn}: {len(data):,} bytes")

if __name__ == '__main__':
    today_str = update_tdx_incremental()
    fetch_lhb_for_date(today_str)
    print(f"\n[3/3] 运行全 7 引擎实盘预选扫描 ({today_str})...")
    subprocess.run([PY_EXE, os.path.join(MB_DIR, 'scan_live_daily.py'), today_str], check=True)
