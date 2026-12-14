"""One-click daily post-close runner: auto-syncs caches from local TDX & scans Rebound V2 (T1/P2), V8, and Swing V2."""
from __future__ import annotations

import datetime
import pathlib
import struct
import subprocess
import sys

SCRATCH = pathlib.Path(__file__).resolve().parent.parent
if str(SCRATCH) not in sys.path:
    sys.path.insert(0, str(SCRATCH))
from repo_paths import TDX_VIPDOC

TDX_IDX = TDX_VIPDOC / "sh" / "lday" / "sh000001.day"
OUT_DIR = SCRATCH / "rebound_strategy_v2" / "daily_reports"


def get_latest_tdx_date() -> int:
    b = TDX_IDX.read_bytes()
    return int(struct.unpack("<IIIIIfII", b[-32:])[0])


def run_step(title: str, script: pathlib.Path) -> str:
    print(f"\n{'='*80}\n>>> {title}\n{'='*80}")
    p = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = p.stdout.strip()
    if p.returncode != 0:
        out += f"\n[ERROR code={p.returncode}]\n{p.stderr.strip()}"
    print(out)
    return out


def main():
    latest_date = get_latest_tdx_date()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sections = [f"# 全策略盘后自动扫描日报 ({latest_date})\n生成时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"]

    # 1. Refresh caches
    run_step("1/5 刷新反包 V2 主板缓存", SCRATCH / "rebound_strategy_v2" / "tdx_loader.py")
    run_step("2/5 刷新全A复权日线缓存 (V8 & Swing V2)", SCRATCH / "tdx_swing_strategy" / "build_cache.py")
    run_step("3/5 刷新行业/题材资金流缓存 (含缺失日成分股自动合成)", SCRATCH / "tdx_swing_v2" / "build_block_cache.py")

    # 2. Run all 3 scanners
    out_rb = run_step("4/5 扫描反包 V2 (T1 进二退一 / P2 一阳一阴)", SCRATCH / "rebound_strategy_v2" / "scan_today.py")
    out_v8 = run_step("5a/5 扫描 V8-终极版 A", SCRATCH / "tdx_swing_strategy" / "scan_v8_today.py")
    out_sw = run_step("5b/5 扫描四支柱波段 Swing V2 (升级 A+)", SCRATCH / "tdx_swing_v2" / "scan_today.py")

    sections.append("## 一、反包 V2 (T1 进二退一 / P2 一阳一阴)\n```text\n" + out_rb + "\n```\n")
    sections.append("## 二、V8-终极版 A\n```text\n" + out_v8 + "\n```\n")
    sections.append("## 三、四支柱波段 Swing V2 (升级 A+)\n```text\n" + out_sw + "\n```\n")

    report_file = OUT_DIR / f"daily_scan_{latest_date}.md"
    report_file.write_text("\n".join(sections), encoding="utf-8")
    print(f"\nSaved daily summary to: {report_file}")


if __name__ == "__main__":
    main()
