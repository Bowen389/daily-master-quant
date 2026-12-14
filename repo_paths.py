# -*- coding: utf-8 -*-
"""Cross-platform path and binary resolution for daily-master-quant."""
from __future__ import annotations

import os
import pathlib
import shutil

REPO_ROOT = pathlib.Path(__file__).resolve().parent


def resolve_tdx_root() -> pathlib.Path:
    env = os.environ.get("TDX_ROOT", "").strip()
    if env:
        return pathlib.Path(env)
    repo_tdx = REPO_ROOT / "tdx_data"
    if (repo_tdx / "vipdoc").exists():
        return repo_tdx
    win_tdx = pathlib.Path(r"D:\新建文件夹")
    if win_tdx.exists():
        return win_tdx
    return repo_tdx


TDX_ROOT = resolve_tdx_root()
TDX_VIPDOC = TDX_ROOT / "vipdoc"
TDX_HQ_CACHE = TDX_ROOT / "T0002" / "hq_cache"


def get_curl_bin() -> str:
    return shutil.which("curl.exe") or shutil.which("curl") or "curl"
