# -*- coding: utf-8 -*-
"""
A股全策略盘后一键总扫盘 (Daily Master Scan)
============================================================
整合全部 4 个日常盘后体系（共 16 个子策略/引擎），一次运行完成：
  1. 本机 TDX 日线增量更新（不重复下载）+ 龙虎榜拉取 + 7 引擎矩阵
     (IC-Alpha Pro / MB-Alpha Pro / 38-N3 / 03-T2 / 23-B2 / 13-S18b / 01-O2)
  2. 消融升级双系统
     (IC-Alpha Pro +vr60 / MB-Alpha Pro 21F)
  3. 波段与反包三合一
     (Swing V2 升级 A+ / 反包 V2 T1 & P2 / V8-终极版 A)
  4. 连板接力与首板三引擎
     (RL-Dragon+ / FB-Pro+ / RL-Break)

输出统一日报：
  - reports/master_report_YYYYMMDD.md
  - reports/latest_master_report.md
  - reports/master_report_YYYYMMDD.html
  - reports/latest_master_report.html
"""
from __future__ import annotations

import argparse
import datetime
import html
import json
import os
import pathlib
import struct
import subprocess
import sys
import time

from repo_paths import REPO_ROOT, TDX_VIPDOC, get_curl_bin

PY_EXE = sys.executable
TDX_SH_IDX = TDX_VIPDOC / "sh" / "lday" / "sh000001.day"
SCRATCH = REPO_ROOT
OUT_DIR = REPO_ROOT / "reports"
CURL_BIN = get_curl_bin()


def get_latest_tdx_date() -> tuple[str, str]:
    b = TDX_SH_IDX.read_bytes()
    d_int = int(struct.unpack("<IIIIIfII", b[-32:])[0])
    s = str(d_int)
    return s, f"{s[:4]}-{s[4:6]}-{s[6:8]}"


def run_py(title: str, cmd: list[str], cwd: pathlib.Path | None = None, timeout: int = 300) -> tuple[bool, str, float]:
    print(f"\n{'='*72}\n>>> {title}\n{'='*72}", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    try:
        p = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout,
        )
        dt = time.time() - t0
        out = (p.stdout or "").strip()
        err = (p.stderr or "").strip()
        ok = p.returncode == 0
        if not ok:
            out = (out + f"\n[EXIT CODE {p.returncode}]\n{err}").strip()
        print(f"    完成: {'OK' if ok else 'FAIL'} ({dt:.1f}s)", flush=True)
        return ok, out, dt
    except Exception as e:
        dt = time.time() - t0
        msg = f"[EXCEPTION] {e}"
        print(f"    异常: {msg} ({dt:.1f}s)", flush=True)
        return False, msg, dt


def ensure_lhb_json_for_ablated(date_ymd: str, date_iso: str) -> str:
    """确保 s15_7_postmarket/lhb_YYYYMMDD.json 存在（如缺失则从东财拉取）"""
    s15_dir = SCRATCH / "retained_core_etf_audit" / "s15_7_postmarket"
    target = s15_dir / f"lhb_{date_ymd}.json"
    if target.exists() and target.stat().st_size > 200:
        return f"已复用现有龙虎榜缓存: {target.name}"

    def fetch_all(report: str) -> list[dict]:
        rows: list[dict] = []
        for page in range(1, 10):
            url = (
                f"https://datacenter-web.eastmoney.com/api/data/v1/get?"
                f"reportName={report}&columns=ALL&filter=(TRADE_DATE%3D%27{date_iso}%27)"
                f"&pageNumber={page}&pageSize=500"
            )
            data = None
            for attempt in range(3):
                p = subprocess.run(
                    [
                        CURL_BIN, "-s", "--noproxy", "*", "--max-time", "15",
                        "-H", "User-Agent: Mozilla/5.0",
                        "-H", "Referer: https://data.eastmoney.com",
                        url,
                    ],
                    capture_output=True,
                    timeout=20,
                )
                txt = p.stdout.decode("utf-8", errors="replace").strip()
                if txt.startswith("{"):
                    data = json.loads(txt)
                    break
                time.sleep(0.5 * (attempt + 1))
            if not data:
                break
            res = data.get("result")
            if not res or not res.get("data"):
                break
            rows.extend(res["data"])
            if len(rows) >= res.get("count", 0):
                break
        return rows

    ev = fetch_all("RPT_DAILYBILLBOARD_DETAILS")
    by = fetch_all("RPT_BILLBOARD_DAILYDETAILSBUY")
    sl = fetch_all("RPT_BILLBOARD_DAILYDETAILSSELL")
    target.write_text(
        json.dumps({"events": ev, "buy": by, "sell": sl}, ensure_ascii=False),
        encoding="utf-8",
    )
    return f"新拉取龙虎榜缓存 {target.name}: events={len(ev)}, buy={len(by)}, sell={len(sl)}"


def build_html(date_iso: str, generated_at: str, blocks: list[tuple[str, bool, float, str]]) -> str:
    status_rows = []
    sections_html = []
    for idx, (title, ok, dt, content) in enumerate(blocks, 1):
        badge = '<span class="badge ok">成功</span>' if ok else '<span class="badge fail">异常</span>'
        status_rows.append(
            f'<tr><td>{idx}</td><td><a href="#sec-{idx}">{html.escape(title)}</a></td>'
            f'<td>{badge}</td><td>{dt:.1f}s</td></tr>'
        )
        sections_html.append(
            f'<section id="sec-{idx}" class="card">'
            f'<h2>{idx}. {html.escape(title)} {badge} <span class="meta">({dt:.1f}s)</span></h2>'
            f'<pre>{html.escape(content)}</pre>'
            f'</section>'
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>全策略盘后总报告 ({date_iso})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
         background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; line-height: 1.55; }}
  .wrap {{ max-width: 1200px; margin: 0 auto; }}
  h1 {{ margin: 0 0 8px 0; font-size: 24px; color: #f8fafc; }}
  .sub {{ color: #94a3b8; font-size: 13px; margin-bottom: 20px; }}
  table {{ width: 100%; border-collapse: collapse; margin-bottom: 24px; background: #1e293b; border-radius: 8px; overflow: hidden; }}
  th, td {{ padding: 10px 14px; text-align: left; border-bottom: 1px solid #334155; font-size: 14px; }}
  th {{ background: #334155; color: #f1f5f9; }}
  a {{ color: #38bdf8; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 18px 20px; margin-bottom: 20px; }}
  .card h2 {{ margin: 0 0 12px 0; font-size: 18px; color: #f8fafc; }}
  .meta {{ font-size: 13px; color: #94a3b8; font-weight: normal; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .badge.ok {{ background: #065f46; color: #6ee7b7; }}
  .badge.fail {{ background: #7f1d1d; color: #fca5a5; }}
  pre {{ background: #0b1120; color: #e2e8f0; padding: 14px; border-radius: 8px; overflow-x: auto;
         font-family: Consolas, "Cascadia Mono", monospace; font-size: 13px; white-space: pre-wrap; word-break: break-word; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>全策略盘后预选总报告（数据日期：{date_iso}）</h1>
  <div class="sub">生成时间：{generated_at} ｜ 覆盖全部 4 大体系 / 16 个子策略引擎</div>
  <table>
    <thead><tr><th>#</th><th>扫描模块</th><th>状态</th><th>耗时</th></tr></thead>
    <tbody>{"".join(status_rows)}</tbody>
  </table>
  {"".join(sections_html)}
</div>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="全 16 策略盘后总扫描")
    parser.add_argument("--skip-if-exists", action="store_true", help="若最新完整收盘日报告已成功存在则跳过")
    args = parser.parse_args()

    t_all = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bjt = datetime.timezone(datetime.timedelta(hours=8))
    generated_at = datetime.datetime.now(bjt).strftime("%Y-%m-%d %H:%M:%S")
    blocks: list[tuple[str, bool, float, str]] = []

    if args.skip_if_exists:
        sys.path.insert(0, str(SCRATCH / "mb_alpha_new"))
        try:
            import auto_update_and_scan as upd
            closed = upd.detect_closed_dates_from_tencent(n_bars=10)
            latest_ymd = str(closed[-1][0])
            existing_md = OUT_DIR / f"master_report_{latest_ymd}.md"
            if existing_md.exists() and "❌ 异常" not in existing_md.read_text(encoding="utf-8", errors="replace"):
                print(f"[skip-if-exists] {latest_ymd} 报告已存在且全部成功，跳过重复运行: {existing_md}")
                return
        except Exception as e:
            print(f"[skip-if-exists] 预检查异常，继续正常执行: {e}")

    # 1. 增量更新 TDX 日线 + 龙虎榜 + 7 引擎矩阵
    ok1, out1, dt1 = run_py(
        "模块一：TDX增量更新 + 7引擎主力矩阵 (IC-Alpha / MB-Alpha / 38-N3 / 03-T2 / 23-B2 / 13-S18b / 01-O2)",
        [PY_EXE, str(SCRATCH / "mb_alpha_new" / "auto_update_and_scan.py")],
        cwd=SCRATCH / "mb_alpha_new",
    )
    blocks.append(("模块一：7引擎主力矩阵 (IC-Alpha / MB-Alpha / 38-N3 / 03-T2 / 23-B2 / 13-S18b / 01-O2)", ok1, dt1, out1))

    # 读取更新后的最新 TDX 交易日
    date_ymd, date_iso = get_latest_tdx_date()
    print(f"\n>>> 当前最新 TDX 数据日期: {date_iso} ({date_ymd})", flush=True)

    # 2. 消融升级双系统 (IC-Alpha Pro +vr60 / MB-Alpha Pro 21F)
    t2_0 = time.time()
    try:
        lhb_note = ensure_lhb_json_for_ablated(date_ymd, date_iso)
    except Exception as e:
        lhb_note = f"[LHB拉取警告] {e}"
    ok2, out2, dt2 = run_py(
        "模块二：消融升级双系统 (IC-Alpha Pro +vr60 / MB-Alpha Pro 21F)",
        [PY_EXE, str(SCRATCH / "retained_core_etf_audit" / "s15_7_postmarket" / "scan_live_ablated.py"), date_iso],
        cwd=SCRATCH / "retained_core_etf_audit" / "s15_7_postmarket",
    )
    blocks.append((
        "模块二：消融升级双系统 (IC-Alpha Pro +vr60 / MB-Alpha Pro 21F)",
        ok2,
        time.time() - t2_0,
        f"{lhb_note}\n\n{out2}",
    ))

    # 3. 波段与反包三合一 (Swing V2 升级 A+ / 反包 V2 T1&P2 / V8-终极版 A)
    ok3, out3, dt3 = run_py(
        "模块三：波段与反包三合一 (Swing V2 升级 A+ / 反包 V2 T1&P2 / V8-终极版 A)",
        [PY_EXE, str(SCRATCH / "rebound_strategy_v2" / "run_daily_all.py")],
        cwd=SCRATCH / "rebound_strategy_v2",
    )
    # 优先读取其生成的干净 md 报告（若存在），避免缓存构建日志刷屏
    rb_md = SCRATCH / "rebound_strategy_v2" / "daily_reports" / f"daily_scan_{date_ymd}.md"
    out3_clean = rb_md.read_text(encoding="utf-8", errors="replace") if (ok3 and rb_md.exists()) else out3
    blocks.append(("模块三：波段与反包三合一 (Swing V2 升级 A+ / 反包 V2 T1&P2 / V8-终极版 A)", ok3, dt3, out3_clean))

    # 4. 连板接力与首板三引擎 (RL-Dragon+ / FB-Pro+ / RL-Break)
    t4_0 = time.time()
    ok4a, out4a, _ = run_py(
        "模块四(a)：刷新连板接力数据集",
        [PY_EXE, str(SCRATCH / "tdx_board_relay_research" / "build_dataset.py")],
        cwd=SCRATCH / "tdx_board_relay_research",
    )
    ok4b, out4b, _ = run_py(
        "模块四(b)：扫描连板接力与首板三引擎 (RL-Dragon+ / FB-Pro+ / RL-Break)",
        [PY_EXE, str(SCRATCH / "tdx_board_relay_research" / "daily_scan.py")],
        cwd=SCRATCH / "tdx_board_relay_research",
    )
    ok4 = ok4a and ok4b
    out4 = out4b if ok4a else f"[build_dataset.py 异常]\n{out4a}\n\n{out4b}"
    blocks.append(("模块四：连板接力与首板三引擎 (RL-Dragon+ / FB-Pro+ / RL-Break)", ok4, time.time() - t4_0, out4))

    # 写 Markdown 总报告
    md_lines = [
        f"# 全策略盘后预选总报告（数据日期：{date_iso}）",
        f"- **生成时间**：{generated_at}",
        f"- **总耗时**：{time.time() - t_all:.1f}s",
        "",
        "| # | 扫描模块 | 状态 | 耗时 |",
        "| :---: | :--- | :---: | :---: |",
    ]
    for i, (title, ok, dt, _) in enumerate(blocks, 1):
        md_lines.append(f"| {i} | {title} | {'✅ 成功' if ok else '❌ 异常'} | {dt:.1f}s |")
    md_lines.append("")

    for i, (title, ok, dt, content) in enumerate(blocks, 1):
        md_lines.append(f"---\n\n## {i}. {title}（{'成功' if ok else '异常'}，{dt:.1f}s）\n")
        md_lines.append("```text\n" + content.strip() + "\n```\n")

    md_text = "\n".join(md_lines)
    md_dated = OUT_DIR / f"master_report_{date_ymd}.md"
    md_latest = OUT_DIR / "latest_master_report.md"
    md_dated.write_text(md_text, encoding="utf-8")
    md_latest.write_text(md_text, encoding="utf-8")

    # 写 HTML 总报告
    html_text = build_html(date_iso, generated_at, blocks)
    html_dated = OUT_DIR / f"master_report_{date_ymd}.html"
    html_latest = OUT_DIR / "latest_master_report.html"
    html_dated.write_text(html_text, encoding="utf-8")
    html_latest.write_text(html_text, encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"全部完成！总耗时: {time.time() - t_all:.1f}s")
    print(f"Markdown 总报告: {md_dated}")
    print(f"HTML     总报告: {html_dated}")
    print("=" * 72)


if __name__ == "__main__":
    main()
