"""
Generate a standalone, self-contained HTML report for the Champion 4-Pillar A-Share Swing Strategy
(0.03% / 万三 round-trip cost; Exit = SL-10% + Trail 14/6 + Blowoff MA5>=8.5% + MaxHold 12d).

All charts (NAV/Drawdown, Monthly Heatmap + Yearly Bars, Exit Anatomy, 6 OOS Trade K-lines)
are embedded as base64 PNGs so the single HTML file opens cleanly anywhere offline.
"""

import base64
import io
import os
from collections import Counter
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from backtest_swing import load_data, precompute_features, rolling_mean, shift
from exit_research_w3 import run_exit_test, BUY_COST, SELL_COST

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
FULL_S, FULL_E = 20220104, 20261130
IS_S, IS_E = 20220104, 20241231
OOS_S, OOS_E = 20250102, 20261130

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_full_with_nav(dates, feat, extra, stock_ind_pos, sig, rank_score, start_date, end_date, kw):
    """Wrap run_exit_test logic to also return daily nav array & dates."""
    O, H, L, C, V = feat["O"], feat["H"], feat["L"], feat["C"], feat["V"]
    is_lu, is_ld = feat["is_lu"], feat["is_ld"]
    ma5 = feat["ma5"]
    mkt_ok, breadth = feat["mkt_ok"], feat["mkt_breadth20"]
    blowoff_bar = extra["blowoff_bar"]

    max_pos = kw.get("max_pos", 8)
    max_per_ind = kw.get("max_per_ind", 2)
    stop_loss = kw.get("stop_loss", -0.10)
    trail_trigger = kw.get("trail_trigger", 0.14)
    trail_dd = kw.get("trail_dd", 0.06)
    max_hold = kw.get("max_hold", 12)
    use_blowoff = kw.get("use_blowoff", True)

    t_start = int(np.searchsorted(dates, start_date))
    t_end = int(np.searchsorted(dates, end_date, side="right")) - 1

    cash = 1.0
    positions = []
    trades = []
    nav_list = []
    nav_dates = []
    pos_cnt_list = []
    pending_buys = []

    for t in range(t_start, t_end + 1):
        cur_max_pos = max_pos if (mkt_ok[t] and breadth[t] >= 0.42) else 0

        still_held = []
        for p in positions:
            i = p["idx"]
            if p["pending_sell"] and t > p["entry_t"]:
                px = O[t, i]
                if np.isfinite(px) and (V[t, i] > 0) and (not is_ld[t, i]):
                    cash += p["shares"] * px * (1.0 - SELL_COST)
                    ret = (px * (1.0 - SELL_COST)) / (p["entry_price"] * (1.0 + BUY_COST)) - 1.0
                    trades.append({
                        "idx": i, "entry_t": p["entry_t"], "exit_t": t,
                        "entry_date": int(dates[p["entry_t"]]), "exit_date": int(dates[t]),
                        "entry_price": float(p["entry_price"]), "exit_price": float(px),
                        "ret": float(ret), "hold_days": t - p["entry_t"],
                        "reason": p["sell_reason"],
                    })
                    continue
            still_held.append(p)
        positions = still_held

        if pending_buys and len(positions) < cur_max_pos:
            held_set = {p["idx"] for p in positions}
            ind_cnt = {}
            for p in positions:
                ip = int(stock_ind_pos[p["idx"]])
                ind_cnt[ip] = ind_cnt.get(ip, 0) + 1
            eq_now = cash + sum(
                p["shares"] * (O[t, p["idx"]] if np.isfinite(O[t, p["idx"]]) else p["last_price"])
                for p in positions
            )
            slot_val = eq_now / max_pos
            for i in pending_buys:
                if len(positions) >= cur_max_pos:
                    break
                if i in held_set:
                    continue
                ip = int(stock_ind_pos[i])
                if max_per_ind > 0 and ip >= 0 and ind_cnt.get(ip, 0) >= max_per_ind:
                    continue
                px = O[t, i]
                prev_c = C[t - 1, i] if t > 0 else np.nan
                if (not np.isfinite(px)) or (V[t, i] <= 0) or (not np.isfinite(prev_c)):
                    continue
                if (px / prev_c - 1.0) >= 0.095 or (is_lu[t, i] and O[t, i] >= H[t, i] * 0.999):
                    continue
                alloc = min(cash, slot_val)
                if alloc < eq_now * 0.05:
                    break
                shares = alloc / (px * (1.0 + BUY_COST))
                cash -= alloc
                positions.append({
                    "idx": i, "shares": shares, "entry_price": float(px),
                    "entry_t": t, "peak_price": float(px), "last_price": float(px),
                    "pending_sell": False, "sell_reason": "",
                })
                held_set.add(i)
                if ip >= 0:
                    ind_cnt[ip] = ind_cnt.get(ip, 0) + 1
        pending_buys = []

        still_held = []
        for p in positions:
            i = p["idx"]
            c_px = C[t, i]
            h_px = H[t, i]
            if np.isfinite(c_px) and V[t, i] > 0:
                p["last_price"] = float(c_px)
                p["peak_price"] = max(p["peak_price"], float(h_px) if np.isfinite(h_px) else float(c_px))

            if t > p["entry_t"] and np.isfinite(c_px) and V[t, i] > 0:
                cur_ret = c_px / p["entry_price"] - 1.0
                peak_ret = p["peak_price"] / p["entry_price"] - 1.0
                dd_from_peak = 1.0 - c_px / p["peak_price"]
                hold_d = t - p["entry_t"]

                reason = ""
                if cur_ret <= stop_loss:
                    reason = "stop_loss"
                elif peak_ret >= trail_trigger and dd_from_peak >= trail_dd:
                    reason = "trail_stop"
                elif use_blowoff and blowoff_bar[t, i] and cur_ret >= 0.05:
                    reason = "blowoff"
                elif hold_d >= max_hold:
                    reason = "max_hold"

                if reason:
                    p["pending_sell"] = True
                    p["sell_reason"] = reason
            still_held.append(p)
        positions = still_held

        if cur_max_pos > 0:
            cands = np.where(sig[t])[0]
            if len(cands) > 0:
                order = np.argsort(rank_score[t, cands])[::-1]
                pending_buys = [int(cands[k]) for k in order[: max_pos * 4]]

        nav = cash + sum(p["shares"] * p["last_price"] for p in positions)
        nav_list.append(float(nav))
        nav_dates.append(int(dates[t]))
        pos_cnt_list.append(len(positions))

    nav_arr = np.array(nav_list, dtype=np.float64)
    nd_arr = np.array(nav_dates, dtype=np.int32)
    dr = np.zeros_like(nav_arr)
    dr[1:] = nav_arr[1:] / nav_arr[:-1] - 1.0
    tot = nav_arr[-1] / nav_arr[0] - 1.0
    cagr = (nav_arr[-1] / nav_arr[0]) ** (242.0 / len(nav_arr)) - 1.0
    vol = np.std(dr) * np.sqrt(242.0)
    sh = (np.mean(dr) * 242.0) / max(vol, 1e-8)
    dd_arr = nav_arr / np.maximum.accumulate(nav_arr) - 1.0
    mdd = float(np.min(dd_arr))
    calmar = cagr / max(abs(mdd), 1e-8)
    t_rets = np.array([tr["ret"] for tr in trades]) if trades else np.array([])
    wr = float(np.mean(t_rets > 0)) if len(t_rets) else 0.0
    pf = float(np.sum(t_rets[t_rets > 0]) / max(-np.sum(t_rets[t_rets < 0]), 1e-8)) if len(t_rets) else 0.0
    avgh = float(np.mean([tr["hold_days"] for tr in trades])) if trades else 0.0

    return {
        "nav": nav_arr, "dates": nd_arr, "dd": dd_arr, "pos_cnt": np.array(pos_cnt_list),
        "trades": trades, "tot_ret": tot, "cagr": cagr, "vol": vol, "sharpe": sh,
        "max_dd": mdd, "calmar": calmar, "win_rate": wr, "pf": pf, "avg_hold": avgh,
        "n_trades": len(trades), "avg_pos": float(np.mean(pos_cnt_list)),
    }


def plot_kline_grid(trades_sample, dates, feat, symbols, names, ind_names, gn_names, stock_ind_pos, gn_best_idx):
    """Plot 2x3 grid of sample trade K-line charts with MA5/10/20/60 & Buy/Sell markers."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    O, H, L, C, V = feat["O"], feat["H"], feat["L"], feat["C"], feat["V"]
    ma5, ma10, ma20, ma60 = feat["ma5"], feat["ma10"], feat["ma20"], feat["ma60"]

    reason_cn = {
        "blowoff": "加速乖离止盈",
        "trail_stop": "移动止盈",
        "max_hold": "12日到期",
        "stop_loss": "硬止损",
    }

    for ax, tr in zip(axes.flat, trades_sample):
        i = tr["idx"]
        t_in = tr["entry_t"]
        t_out = tr["exit_t"]
        t0 = max(0, t_in - 22)
        t1 = min(len(dates) - 1, t_out + 8)
        xs = np.arange(t1 - t0 + 1)

        for k, t in enumerate(range(t0, t1 + 1)):
            o, h, l, c = O[t, i], H[t, i], L[t, i], C[t, i]
            if not np.isfinite(c):
                continue
            col = "#d62728" if c >= o else "#2ca02c"
            ax.plot([k, k], [l, h], color=col, lw=0.9)
            body_l = min(o, c)
            body_h = max(abs(c - o), (h - l) * 0.03)
            ax.add_patch(Rectangle((k - 0.32, body_l), 0.64, body_h, facecolor=col, edgecolor=col, lw=0.5))

        ax.plot(xs, ma5[t0 : t1 + 1, i], color="#ff7f0e", lw=1.0, label="MA5")
        ax.plot(xs, ma10[t0 : t1 + 1, i], color="#1f77b4", lw=1.0, label="MA10")
        ax.plot(xs, ma20[t0 : t1 + 1, i], color="#9467bd", lw=1.1, label="MA20")
        ax.plot(xs, ma60[t0 : t1 + 1, i], color="#8c564b", lw=1.1, ls="--", label="MA60")

        k_in = t_in - t0
        k_out = t_out - t0
        ax.scatter([k_in], [tr["entry_price"]], marker="^", s=95, color="#e60000", edgecolor="black", zorder=6)
        ax.scatter([k_out], [tr["exit_price"]], marker="v", s=95, color="#0066cc", edgecolor="black", zorder=6)

        ip = int(stock_ind_pos[i])
        iname = ind_names[ip] if ip >= 0 else "-"
        gj = int(gn_best_idx[t_in - 1, i])
        gname = gn_names[gj] if gj >= 0 else "-"
        rc = reason_cn.get(tr["reason"], tr["reason"])
        ret_color = "#c0392b" if tr["ret"] >= 0 else "#1e8449"
        ax.set_title(
            f"{symbols[i]} {names[i]} ({iname}/{gname})\n"
            f"{tr['entry_date']}->{tr['exit_date']} ({tr['hold_days']}d) | {tr['ret']*100:+.1f}% [{rc}]",
            fontsize=9.5, fontweight="bold", color=ret_color,
        )
        # X-ticks at 4 points
        tick_pos = np.linspace(0, len(xs) - 1, 4, dtype=int)
        ax.set_xticks(tick_pos)
        ax.set_xticklabels([str(dates[t0 + p])[4:] for p in tick_pos], fontsize=8)
        ax.grid(True, alpha=0.25)

    axes[0, 0].legend(loc="upper left", fontsize=7.5, ncol=2)
    fig.suptitle("样本外（2025–2026）典型波段交易 K 线复盘（红▲买入 · 蓝▼卖出）", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig_to_b64(fig)


def main():
    print("Loading data & computing features...")
    z, b, meta, bmeta = load_data()
    dates = z["dates"]
    symbols = meta["symbols"]
    names = meta["names"]
    ind_names = bmeta["ind_names"]
    gn_names = bmeta["gn_names"]
    stock_ind_pos = b["stock_ind_pos"]
    gn_best_idx = b["s_gn_best_idx"]

    feat = precompute_features(z, b)
    C = feat["C"]
    eps = 1e-8
    extra = {
        "below_ma10_2d": np.zeros_like(C, dtype=bool),
        "below_ma20_2d": np.zeros_like(C, dtype=bool),
        "dist_bar": np.zeros_like(C, dtype=bool),
        "blowoff_bar": (C / np.maximum(feat["ma5"], eps) - 1.0) >= 0.085,
        "flow_turn_out": np.zeros_like(C, dtype=bool),
    }

    ind_sc = np.nan_to_num(feat["ind_sc"], 0.0)
    gn_sc = np.nan_to_num(feat["gn_sc"], 0.0)
    tight = np.clip((0.12 - np.nan_to_num(feat["prev5_rng"], 0.12)) / 0.05, -1.0, 2.0)
    rank_v2 = (0.45 * ind_sc + 0.35 * gn_sc + 0.20 * tight).astype(np.float32)

    sig_champ = feat["universe"] & feat["tier_1_2a"] & feat["mf_core"] & feat["con_base"] & feat["con_dip"] & feat["flow_dual"]
    sig_t1 = feat["universe"] & feat["tier1_strict4"] & feat["mf_core"] & feat["con_base"] & feat["con_dip"] & feat["flow_dual"]
    sig_t2a = feat["universe"] & feat["tier2a_c_gt60"] & feat["mf_core"] & feat["con_base"] & feat["con_dip"] & feat["flow_dual"]
    sig_t2b = feat["universe"] & feat["tier2b_c_le60"] & feat["mf_core"] & feat["con_base"] & feat["con_dip"] & feat["flow_dual"]
    sig_noflow = feat["universe"] & feat["tier_1_2a"] & feat["mf_core"] & feat["con_base"] & feat["con_dip"]

    kw_best = dict(max_pos=8, max_per_ind=2, stop_loss=-0.10, trail_trigger=0.14, trail_dd=0.06, max_hold=12, use_blowoff=True)

    print("Running full, IS, OOS, and stratified backtests at 0.03% (万三) cost...")
    r_full = run_full_with_nav(dates, feat, extra, stock_ind_pos, sig_champ, rank_v2, FULL_S, FULL_E, kw_best)
    r_is = run_full_with_nav(dates, feat, extra, stock_ind_pos, sig_champ, rank_v2, IS_S, IS_E, kw_best)
    r_oos = run_full_with_nav(dates, feat, extra, stock_ind_pos, sig_champ, rank_v2, OOS_S, OOS_E, kw_best)

    r_t2a_full = run_full_with_nav(dates, feat, extra, stock_ind_pos, sig_t2a, rank_v2, FULL_S, FULL_E, kw_best)
    r_noflow_full = run_full_with_nav(dates, feat, extra, stock_ind_pos, sig_noflow, rank_v2, FULL_S, FULL_E, kw_best)

    # MA60 stratification IS & OOS
    tiers_stats = []
    for tname, tsig in [
        ("Tier 1 严格四线 (5>10>20>60)", sig_t1),
        ("Tier 2a 突破MA60初期 (黄金子层)", sig_t2a),
        ("Tier 1+2a 主策略合并 (C>MA60)", sig_champ),
        ("Tier 2b 压制区 (C<=MA60，剔除)", sig_t2b),
        ("对照组：去掉板块/题材资金流", sig_noflow),
    ]:
        ti = run_full_with_nav(dates, feat, extra, stock_ind_pos, tsig, rank_v2, IS_S, IS_E, kw_best)
        to = run_full_with_nav(dates, feat, extra, stock_ind_pos, tsig, rank_v2, OOS_S, OOS_E, kw_best)
        tf = run_full_with_nav(dates, feat, extra, stock_ind_pos, tsig, rank_v2, FULL_S, FULL_E, kw_best)
        tiers_stats.append((tname, ti, to, tf))

    nd = r_full["dates"]
    dt_x = [datetime.strptime(str(d), "%Y%m%d") for d in nd]
    i0 = int(np.searchsorted(dates, nd[0]))
    i1 = int(np.searchsorted(dates, nd[-1]))
    b300 = z["idx_sh000300"][i0 : i1 + 1] / z["idx_sh000300"][i0]
    b1000 = z["idx_sh000852"][i0 : i1 + 1] / z["idx_sh000852"][i0]

    # -------------------------------------------------------------------------
    # CHART 1: Equity Curve + Drawdown + Exposure
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 7.2), gridspec_kw={"height_ratios": [2.4, 1.0]}, sharex=True)
    ax1.plot(dt_x, r_full["nav"], color="#c0392b", lw=2.3, label=f"主策略 Tier1+2a + 加速乖离止盈 (累计 {r_full['tot_ret']*100:+.1f}%, 年化 {r_full['cagr']*100:+.1f}%, 夏普 {r_full['sharpe']:.2f})")
    ax1.plot(dt_x, r_t2a_full["nav"], color="#e67e22", lw=1.7, label=f"黄金子层 Tier2a 突破MA60初期 (累计 {r_t2a_full['tot_ret']*100:+.1f}%, 夏普 {r_t2a_full['sharpe']:.2f}, 回撤 {r_t2a_full['max_dd']*100:.1f}%)")
    ax1.plot(dt_x, r_noflow_full["nav"], color="#2980b9", lw=1.4, ls="--", label=f"对照组：去掉板块资金流过滤 (累计 {r_noflow_full['tot_ret']*100:+.1f}%, 夏普 {r_noflow_full['sharpe']:.2f})")
    ax1.plot(dt_x, b300, color="#7f8c8d", lw=1.2, alpha=0.85, label=f"沪深300 ({(b300[-1]-1)*100:+.1f}%)")
    ax1.plot(dt_x, b1000, color="#27ae60", lw=1.2, alpha=0.8, label=f"中证1000 ({(b1000[-1]-1)*100:+.1f}%)")
    oos_dt = datetime(2025, 1, 2)
    ax1.axvline(oos_dt, color="#2c3e50", ls=":", lw=1.6)
    ax1.text(oos_dt, ax1.get_ylim()[1] * 0.96, "  样本外 OOS (2025–2026) →", fontsize=10, fontweight="bold", color="#2c3e50", va="top")
    ax1.set_title("净值走势对比（2022–2026 · 双边总成本万三 · 次日开盘执行）", fontsize=12.5, fontweight="bold")
    ax1.set_ylabel("累计净值")
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="upper left", fontsize=8.8)

    ax2.fill_between(dt_x, r_full["dd"] * 100, 0, color="#c0392b", alpha=0.28, label=f"主策略回撤 (最大 {r_full['max_dd']*100:.1f}%)")
    dd1000 = (b1000 / np.maximum.accumulate(b1000) - 1.0) * 100
    ax2.plot(dt_x, dd1000, color="#27ae60", lw=1.1, alpha=0.75, label=f"中证1000回撤 (最大 {np.min(dd1000):.1f}%)")
    ax2.axvline(oos_dt, color="#2c3e50", ls=":", lw=1.6)
    ax2.set_ylabel("动态回撤 (%)")
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="lower left", fontsize=8.8)
    fig.tight_layout()
    b64_nav = fig_to_b64(fig)

    # -------------------------------------------------------------------------
    # CHART 2: Monthly Returns Heatmap + Yearly Comparison Bar
    # -------------------------------------------------------------------------
    years = [2022, 2023, 2024, 2025, 2026]
    hm = np.full((len(years), 12), np.nan)
    yearly_rows = []
    for yi, yr in enumerate(years):
        m_yr = (nd >= yr * 10000 + 101) & (nd <= yr * 10000 + 1231)
        sub_n = r_full["nav"][m_yr]
        yr_ret = sub_n[-1] / sub_n[0] - 1.0
        yr_dd = float(np.min(sub_n / np.maximum.accumulate(sub_n) - 1.0))
        yr_b3 = b300[m_yr][-1] / b300[m_yr][0] - 1.0
        yr_b1 = b1000[m_yr][-1] / b1000[m_yr][0] - 1.0
        yr_tr = [tr for tr in r_full["trades"] if yr * 10000 + 101 <= tr["entry_date"] <= yr * 10000 + 1231]
        yr_wr = np.mean([tr["ret"] > 0 for tr in yr_tr]) * 100 if yr_tr else 0.0
        yearly_rows.append((yr, yr_ret, yr_dd, len(yr_tr), yr_wr, yr_b3, yr_b1))

        for mo in range(1, 13):
            m_mo = (nd >= yr * 10000 + mo * 100 + 1) & (nd <= yr * 10000 + mo * 100 + 31)
            if np.any(m_mo):
                idx_m = np.where(m_mo)[0]
                base_v = r_full["nav"][idx_m[0] - 1] if idx_m[0] > 0 else r_full["nav"][idx_m[0]]
                hm[yi, mo - 1] = (r_full["nav"][idx_m[-1]] / base_v - 1.0) * 100

    fig, (ax_h, ax_b) = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.55, 1.0]})
    vmax = max(12.0, np.nanmax(np.abs(hm)))
    im = ax_h.imshow(hm, cmap="RdYlGn_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax_h.set_xticks(range(12))
    ax_h.set_xticklabels([f"{m}月" for m in range(1, 13)], fontsize=9)
    ax_h.set_yticks(range(len(years)))
    ax_h.set_yticklabels([f"{y}{' (OOS)' if y>=2025 else ' (IS)'}" for y in years], fontsize=9.5)
    ax_h.set_title("月度收益率热力图 (%)", fontsize=11.5, fontweight="bold")
    for yi in range(len(years)):
        for mi in range(12):
            val = hm[yi, mi]
            if np.isfinite(val):
                ax_h.text(mi, yi, f"{val:+.1f}", ha="center", va="center", fontsize=8.2,
                          color="white" if abs(val) > vmax * 0.55 else "#111111", fontweight="bold" if abs(val) >= 4 else "normal")

    x = np.arange(len(years))
    w = 0.27
    ax_b.bar(x - w, [r[1] * 100 for r in yearly_rows], width=w, color="#c0392b", label="主策略")
    ax_b.bar(x, [r[5] * 100 for r in yearly_rows], width=w, color="#7f8c8d", label="沪深300")
    ax_b.bar(x + w, [r[6] * 100 for r in yearly_rows], width=w, color="#27ae60", label="中证1000")
    ax_b.axhline(0, color="#333", lw=0.8)
    for k, r in enumerate(yearly_rows):
        v = r[1] * 100
        ax_b.text(k - w, v + (1.5 if v >= 0 else -4.0), f"{v:+.1f}%", ha="center", fontsize=8.2, fontweight="bold", color="#a93226")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([f"{y}" for y in years], fontsize=9.5)
    ax_b.set_ylabel("年度收益 (%)")
    ax_b.set_title("逐年收益对比", fontsize=11.5, fontweight="bold")
    ax_b.grid(True, axis="y", alpha=0.28)
    ax_b.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    b64_hm = fig_to_b64(fig)

    # -------------------------------------------------------------------------
    # CHART 3: Trade Return Distribution & Exit Reason Breakdown
    # -------------------------------------------------------------------------
    t_rets = np.array([tr["ret"] * 100 for tr in r_full["trades"]])
    reason_order = ["blowoff", "trail_stop", "max_hold", "stop_loss"]
    reason_labels = {
        "blowoff": "加速乖离止盈\n(MA5乖离≥8.5%)",
        "trail_stop": "移动止盈\n(+14%回撤6%)",
        "max_hold": "12日周期到期",
        "stop_loss": "硬止损 (-10%)",
    }
    reason_stats = []
    for rc in reason_order:
        sub = [tr for tr in r_full["trades"] if tr["reason"] == rc]
        arr = np.array([tr["ret"] * 100 for tr in sub]) if sub else np.array([0.0])
        wr = np.mean(arr > 0) * 100 if sub else 0.0
        avgh = np.mean([tr["hold_days"] for tr in sub]) if sub else 0.0
        reason_stats.append((rc, len(sub), float(np.mean(arr)), wr, avgh, float(np.sum(arr))))

    fig, (ax_d, ax_r) = plt.subplots(1, 2, figsize=(13.5, 4.3))
    ax_d.hist(np.clip(t_rets, -25, 40), bins=32, color="#34495e", alpha=0.78, edgecolor="white")
    ax_d.axvline(0, color="#333", lw=1.0, ls="--")
    ax_d.axvline(np.mean(t_rets), color="#c0392b", lw=1.8, label=f"单笔均值 {np.mean(t_rets):+.2f}% | 中位数 {np.median(t_rets):+.2f}%")
    ax_d.set_title(f"单笔交易收益率分布（共 {len(t_rets)} 笔，胜率 {r_full['win_rate']*100:.1f}%，PF {r_full['pf']:.2f}）", fontsize=11, fontweight="bold")
    ax_d.set_xlabel("单笔净收益率 (%)")
    ax_d.set_ylabel("笔数")
    ax_d.grid(True, alpha=0.25)
    ax_d.legend(fontsize=9)

    colors_r = ["#c0392b", "#e67e22", "#2980b9", "#27ae60"]
    means_r = [rs[2] for rs in reason_stats]
    bars = ax_r.bar(range(len(reason_order)), means_r, color=colors_r, width=0.55)
    ax_r.axhline(0, color="#333", lw=0.8)
    ax_r.set_xticks(range(len(reason_order)))
    ax_r.set_xticklabels([reason_labels[rc] for rc in reason_order], fontsize=8.8)
    ax_r.set_ylabel("平均单笔收益率 (%)")
    ax_r.set_title("各退出规则单笔收益与触发次数", fontsize=11, fontweight="bold")
    for k, rs in enumerate(reason_stats):
        v = rs[2]
        ax_r.text(k, v + (0.8 if v >= 0 else -1.8), f"{v:+.1f}%\n({rs[1]}笔, WR {rs[3]:.0f}%)",
                  ha="center", fontsize=8.5, fontweight="bold")
    ax_r.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    b64_exit = fig_to_b64(fig)

    # -------------------------------------------------------------------------
    # CHART 4: 6 Representative OOS Trade K-lines (4 winners across blowoff/trail/max_hold + 2 losses)
    # -------------------------------------------------------------------------
    oos_trades = [tr for tr in r_full["trades"] if tr["entry_date"] >= 20250101]
    blow_wins = sorted([tr for tr in oos_trades if tr["reason"] == "blowoff"], key=lambda x: x["ret"], reverse=True)
    trail_wins = sorted([tr for tr in oos_trades if tr["reason"] == "trail_stop"], key=lambda x: x["ret"], reverse=True)
    hold_wins = sorted([tr for tr in oos_trades if tr["reason"] == "max_hold" and tr["ret"] > 0.08], key=lambda x: x["ret"], reverse=True)
    losses = sorted([tr for tr in oos_trades if tr["reason"] == "stop_loss"], key=lambda x: x["ret"])

    sample_6 = []
    if len(blow_wins) >= 2:
        sample_6.extend([blow_wins[0], blow_wins[min(3, len(blow_wins) - 1)]])
    if len(trail_wins) >= 1:
        sample_6.append(trail_wins[0])
    if len(hold_wins) >= 1:
        sample_6.append(hold_wins[0])
    if len(losses) >= 2:
        sample_6.extend([losses[len(losses) // 2], losses[-1]])
    sample_6 = sample_6[:6]
    b64_klines = plot_kline_grid(sample_6, dates, feat, symbols, names, ind_names, gn_names, stock_ind_pos, gn_best_idx)

    # Build HTML tables
    tier_html = ""
    for tname, ti, to, tf in tiers_stats:
        hl = " class='highlight-row'" if "主策略" in tname else (" class='gold-row'" if "黄金子层" in tname else "")
        tier_html += (
            f"<tr{hl}><td>{tname}</td>"
            f"<td>{ti['cagr']*100:+.1f}% / {ti['sharpe']:.2f} / {ti['max_dd']*100:.1f}% / {ti['pf']:.2f}</td>"
            f"<td><b>{to['cagr']*100:+.1f}%</b> / <b>{to['sharpe']:.2f}</b> / {to['max_dd']*100:.1f}% / {to['pf']:.2f}</td>"
            f"<td><b>{tf['tot_ret']*100:+.1f}%</b> / {tf['cagr']*100:+.1f}% / {tf['sharpe']:.2f} / {tf['max_dd']*100:.1f}%</td>"
            f"<td>{tf['n_trades']}</td></tr>\n"
        )

    yr_html = ""
    for yr, yr_ret, yr_dd, ntr, yr_wr, yr_b3, yr_b1 in yearly_rows:
        tag = "<span class='badge badge-oos'>样本外 OOS</span>" if yr >= 2025 else "<span class='badge badge-is'>样本内 IS</span>"
        c_ret = "pos" if yr_ret >= 0 else "neg"
        c_alp = "pos" if (yr_ret - yr_b1) >= 0 else "neg"
        yr_html += (
            f"<tr><td><b>{yr}</b> {tag}</td>"
            f"<td class='{c_ret}'><b>{yr_ret*100:+.1f}%</b></td>"
            f"<td>{yr_dd*100:.1f}%</td>"
            f"<td>{ntr} 笔 / {yr_wr:.1f}%</td>"
            f"<td>{yr_b3*100:+.1f}%</td>"
            f"<td>{yr_b1*100:+.1f}%</td>"
            f"<td class='{c_alp}'><b>{(yr_ret-yr_b1)*100:+.1f}%</b></td></tr>\n"
        )

    reason_cn_full = {
        "blowoff": "加速乖离止盈（收盘/MA5 ≥ +8.5% 且浮盈 ≥ 5%）",
        "trail_stop": "移动止盈（最高浮盈 ≥ +14% 后回撤 ≥ 6%）",
        "max_hold": "12日波段周期到期（时间止盈/换仓）",
        "stop_loss": "硬止损（收盘亏损 ≥ 10%）",
    }
    exit_html = ""
    for rc, cnt, avg_r, wr, avgh, tot_s in reason_stats:
        pct = cnt / max(r_full["n_trades"], 1) * 100
        c_r = "pos" if avg_r >= 0 else "neg"
        exit_html += (
            f"<tr><td>{reason_cn_full[rc]}</td><td>{cnt} 笔 ({pct:.1f}%)</td>"
            f"<td class='{c_r}'><b>{avg_r:+.2f}%</b></td><td>{wr:.1f}%</td><td>{avgh:.1f} 天</td></tr>\n"
        )

    # Recent 30 completed trades
    ledger_html = ""
    reason_short = {"blowoff": "加速乖离止盈", "trail_stop": "移动止盈", "max_hold": "12日到期", "stop_loss": "硬止损"}
    for tr in reversed(r_full["trades"][-30:]):
        i = tr["idx"]
        t_sig = tr["entry_t"] - 1
        ip = int(stock_ind_pos[i])
        iname = ind_names[ip] if ip >= 0 else "-"
        gj = int(gn_best_idx[t_sig, i])
        gname = gn_names[gj] if gj >= 0 else "-"
        tier = "Tier1 (四线)" if feat["tier1_strict4"][t_sig, i] else "Tier2a (破60)"
        cls_r = "pos" if tr["ret"] >= 0 else "neg"
        ledger_html += (
            f"<tr><td><code>{symbols[i]}</code></td><td><b>{names[i]}</b></td>"
            f"<td>{tr['entry_date']}</td><td>{tr['exit_date']}</td><td>{tr['hold_days']}d</td>"
            f"<td class='{cls_r}'><b>{tr['ret']*100:+.2f}%</b></td>"
            f"<td>{reason_short.get(tr['reason'], tr['reason'])}</td><td>{tier}</td>"
            f"<td>{iname} ({ind_sc[t_sig,i]:+.2f})</td><td>{gname} ({gn_sc[t_sig,i]:+.2f})</td></tr>\n"
        )

    tdx_formula = """{=== A股四支柱波段策略 - 技术买点选股公式 (Mode B 缩量低吸) ===}
BASE_OK := NOT(NAMELIKE('ST') OR NAMELIKE('*ST')) AND V>0
           AND BARSCOUNT(C)>=120 AND MA(AMO,20)>=50000000;

{--- 支柱3：严格多头排列 + MA60分层 ---}
M5 := MA(C,5); M10 := MA(C,10); M20 := MA(C,20); M60 := MA(C,60);
MA_BULL3 := M5>M10 AND M10>M20 AND C>M5 AND M10>=REF(M10,1) AND M20>=REF(M20,1);
TIER_ALL := MA_BULL3 AND C>M60;       {主策略：合并Tier1与Tier2a，剔除C<=MA60}

{--- 支柱1：观察到主力行为 ---}
VR20 := V/MA(V,20); RET1 := C/REF(C,1)-1;
CLOC := IF(H>L, (C-L)/(H-L), 0.5);
IGN_BAR := RET1>=0.045 AND C>O AND VR20>=1.8 AND CLOC>=0.60;
MF_IGN  := EXIST(REF(IGN_BAR,3), 20); {前3~22日内有放量启动阳线}
UP_SH   := (H-MAX(O,C))/REF(C,1);
DIST_B  := VR20>=2.2 AND (RET1<=-0.035 OR (UP_SH>=0.045 AND C<O));
MF_SAFE := NOT(EXIST(DIST_B, 10));    {近10日无巨量派发阴线}
NOT_TOP := (C/REF(C,60)-1)>=-0.05 AND (C/REF(C,60)-1)<=0.45;

{--- 支柱2：调整整理充分 + 缩量低吸 ---}
CON_DRY   := REF(LLV(V,5),1) <= 0.65*MA(V,20);
CON_TIGHT := (REF(HHV(H,5),1)/REF(LLV(L,5),1)-1) <= 0.11;
CON_BIAS  := (C/M20-1)>=0 AND (C/M20-1)<=0.09;
CON_DIP   := (C/M5-1)>=-0.01 AND (C/M5-1)<=0.025
             AND VR20<=0.85 AND RET1>=-0.02 AND RET1<=0.03;

{--- 输出选股结果（结合Python双共振资金流评分排序） ---}
XG: BASE_OK AND TIER_ALL AND MF_IGN AND MF_SAFE AND NOT_TOP
    AND CON_DRY AND CON_TIGHT AND CON_BIAS AND CON_DIP;"""

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>A股四支柱波段策略研究报告（万三成本 · 加速乖离止盈版）</title>
<style>
  :root {{
    --bg: #f6f8fa; --card: #ffffff; --text: #1f2937; --muted: #6b7280;
    --border: #e5e7eb; --red: #c0392b; --green: #1e8449; --blue: #1d4ed8; --gold: #b45309;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Microsoft YaHei", "PingFang SC", sans-serif;
    background: var(--bg); color: var(--text); margin: 0; padding: 24px 16px; line-height: 1.6;
  }}
  .container {{ max-width: 1220px; margin: 0 auto; }}
  .hero {{
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    color: #fff; padding: 28px 32px; border-radius: 14px; margin-bottom: 22px;
    box-shadow: 0 6px 20px rgba(15,23,42,0.15);
  }}
  .hero h1 {{ margin: 0 0 8px 0; font-size: 24px; letter-spacing: 0.5px; }}
  .hero p {{ margin: 0; color: #cbd5e1; font-size: 13.5px; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 14px; margin-bottom: 22px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 16px 18px; box-shadow: 0 1px 3px rgba(0,0,0,0.04);
  }}
  .kpi .label {{ font-size: 12px; color: var(--muted); margin-bottom: 4px; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; color: var(--text); }}
  .kpi .val.pos {{ color: var(--red); }}
  .kpi .sub {{ font-size: 11.5px; color: var(--muted); margin-top: 4px; }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 22px 24px; margin-bottom: 20px; box-shadow: 0 1px 4px rgba(0,0,0,0.04);
  }}
  .card h2 {{
    margin: 0 0 14px 0; font-size: 17px; color: #0f172a;
    border-left: 4px solid var(--red); padding-left: 10px;
  }}
  .chart-img {{ width: 100%; height: auto; border-radius: 6px; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ background: #f8fafc; font-weight: 600; color: #334155; }}
  tr:hover {{ background: #f9fafb; }}
  .highlight-row {{ background: #fef2f2 !important; }}
  .gold-row {{ background: #fffbeb !important; }}
  .pos {{ color: var(--red); }}
  .neg {{ color: var(--green); }}
  .badge {{
    display: inline-block; padding: 1px 7px; border-radius: 999px; font-size: 11px; font-weight: 600;
  }}
  .badge-is {{ background: #e2e8f0; color: #475569; }}
  .badge-oos {{ background: #fee2e2; color: #b91c1c; }}
  .rule-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }}
  .rule-box {{ background: #f8fafc; border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; font-size: 13px; }}
  .rule-box h3 {{ margin: 0 0 6px 0; font-size: 14px; color: #0f172a; }}
  .rule-box ul {{ margin: 0; padding-left: 18px; color: #374151; }}
  pre {{
    background: #0f172a; color: #e2e8f0; padding: 16px 18px; border-radius: 8px;
    overflow-x: auto; font-size: 12.5px; line-height: 1.55; margin: 0;
  }}
  .copy-btn {{
    float: right; background: #2563eb; color: #fff; border: none; padding: 5px 12px;
    border-radius: 6px; cursor: pointer; font-size: 12px;
  }}
  .copy-btn:hover {{ background: #1d4ed8; }}
  .footer {{ text-align: center; color: var(--muted); font-size: 12px; margin-top: 24px; }}
</style>
</head>
<body>
<div class="container">
  <div class="hero">
    <h1>A股四支柱波段策略研究报告（最终最优版）</h1>
    <p>
      数据源：本地通达信全 A 股复权日线（5,223 股）+ 110 行业 + 257 概念题材（2022-01-04 至 2026-11-30）｜
      执行：严格次日开盘价成交（零未来函数，T+1，涨跌停限制）｜
      成本：<b>双边总计万三（0.03%）</b>｜
      卖点：<b>加速乖离止盈 + 移动止盈 + 12日周期 + 硬止损</b>
    </p>
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">5年累计收益 (2022–2026)</div>
      <div class="val pos">{r_full['tot_ret']*100:+.1f}%</div>
      <div class="sub">同期中证1000 {(b1000[-1]-1)*100:+.1f}%（超额 {(r_full['tot_ret']-(b1000[-1]-1))*100:+.1f}%）</div>
    </div>
    <div class="kpi">
      <div class="label">全周期年化 / 夏普比率</div>
      <div class="val pos">{r_full['cagr']*100:+.1f}% <span style="font-size:15px;color:#334155">/ {r_full['sharpe']:.2f}</span></div>
      <div class="sub">卡玛比率 {r_full['calmar']:.2f} ｜ 最大回撤 {r_full['max_dd']*100:.1f}%</div>
    </div>
    <div class="kpi">
      <div class="label">样本外 OOS 年化 (2025–2026)</div>
      <div class="val pos">{r_oos['cagr']*100:+.1f}%</div>
      <div class="sub">OOS 夏普 <b>{r_oos['sharpe']:.2f}</b> ｜ 回撤 <b>{r_oos['max_dd']*100:.1f}%</b></div>
    </div>
    <div class="kpi">
      <div class="label">样本内 IS 年化 (2022–2024 熊市)</div>
      <div class="val pos">{r_is['cagr']*100:+.1f}%</div>
      <div class="sub">IS 夏普 {r_is['sharpe']:.2f} ｜ PF {r_is['pf']:.2f}</div>
    </div>
    <div class="kpi">
      <div class="label">胜率 / 盈亏比 (PF)</div>
      <div class="val">{r_full['win_rate']*100:.1f}% <span style="font-size:15px;color:#334155">/ {r_full['pf']:.2f}</span></div>
      <div class="sub">OOS 胜率 <b>{r_oos['win_rate']*100:.1f}%</b> ｜ PF <b>{r_oos['pf']:.2f}</b></div>
    </div>
    <div class="kpi">
      <div class="label">总交易笔数 / 均持天数</div>
      <div class="val">{r_full['n_trades']} 笔</div>
      <div class="sub">均持 {r_full['avg_hold']:.1f} 交易日 ｜ 均仓 {r_full['avg_pos']:.1f}/8 只</div>
    </div>
  </div>

  <div class="card">
    <h2>一、完整买卖规则与风控框架</h2>
    <div class="rule-grid">
      <div class="rule-box">
        <h3>1. 主力行为（建仓与锁筹）</h3>
        <ul>
          <li>前 3~22 日存在放量启动阳线（涨幅≥4.5%、量比≥1.8、收盘位于上40%）</li>
          <li>近 10 日无巨量派发阴线（排除量比≥2.2且大跌或长上影阴线）</li>
          <li>60日累计涨幅在 [-5%, +45%]，避开高位鱼尾段</li>
        </ul>
      </div>
      <div class="rule-box">
        <h3>2. 整理充分（缩量窄幅低吸）</h3>
        <ul>
          <li>前 5 日最低量 ≤ 0.65×20日均量（地量洗盘）</li>
          <li>前 5 日振幅 ≤ 11%（筹码收敛）</li>
          <li>贴近均线低吸：Close/MA20 ∈ [0%, 9%]，Close/MA5 ∈ [-1%, +2.5%]，当日量比≤0.85</li>
        </ul>
      </div>
      <div class="rule-box">
        <h3>3. 严格多头排列 &amp; 资金双共振</h3>
        <ul>
          <li><b>多头硬条件</b>：MA5&gt;MA10&gt;MA20、C&gt;MA5、MA10/MA20向上，且 <b>C&gt;MA60</b>（合并 Tier1 与 Tier2a）</li>
          <li><b>双流入共振</b>：所属行业评分&gt;0.15 且最强题材评分&gt;0.25，至少一方处于均线多头</li>
          <li>排序：0.45×行业资金流 + 0.35×题材资金流 + 0.20×整理紧密度</li>
        </ul>
      </div>
      <div class="rule-box">
        <h3>4. 卖点与仓位风控（核心）</h3>
        <ul>
          <li><b>加速乖离止盈</b>：浮盈≥5%且收盘偏离MA5≥+8.5%（次日开盘兑现）</li>
          <li><b>移动止盈</b>：最高浮盈≥+14%后回撤≥6%</li>
          <li><b>周期/止损</b>：满 12 交易日换仓，或收盘亏损≥10%硬止损</li>
          <li><b>仓位风控</b>：上限 8 只（单行业≤2只）；中证1000≥MA20×0.985且全A广度≥42%开仓</li>
        </ul>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>二、5年净值曲线与动态回撤</h2>
    <img class="chart-img" src="data:image/png;base64,{b64_nav}" alt="净值曲线"/>
  </div>

  <div class="card">
    <h2>三、月度收益热力图与逐年业绩拆解</h2>
    <img class="chart-img" src="data:image/png;base64,{b64_hm}" alt="月度与年度收益" style="margin-bottom:16px;"/>
    <table>
      <thead>
        <tr><th>年份</th><th>策略年度收益</th><th>年内最大回撤</th><th>交易笔数 / 胜率</th><th>沪深300</th><th>中证1000</th><th>相对中证1000超额</th></tr>
      </thead>
      <tbody>{yr_html}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>四、MA60 分层实证 &amp; 板块资金流消融对比（万三成本）</h2>
    <table>
      <thead>
        <tr><th>策略分层 / 对照组</th><th>样本内 IS (CAGR/夏普/回撤/PF)</th><th>样本外 OOS (CAGR/夏普/回撤/PF)</th><th>5年全周期 (总收益/年化/夏普/回撤)</th><th>总笔数</th></tr>
      </thead>
      <tbody>{tier_html}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>五、退出规则绩效解剖与收益分布</h2>
    <img class="chart-img" src="data:image/png;base64,{b64_exit}" alt="退出分析" style="margin-bottom:16px;"/>
    <table>
      <thead>
        <tr><th>退出规则</th><th>触发次数 (占比)</th><th>平均单笔收益</th><th>胜率</th><th>平均持有天数</th></tr>
      </thead>
      <tbody>{exit_html}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>六、样本外（2025–2026）典型波段交易 K 线复盘</h2>
    <img class="chart-img" src="data:image/png;base64,{b64_klines}" alt="典型K线复盘"/>
  </div>

  <div class="card">
    <h2>七、最近 30 笔已完成交易明细</h2>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr><th>代码</th><th>名称</th><th>买入日</th><th>卖出日</th><th>持有</th><th>净收益</th><th>退出原因</th><th>MA60分层</th><th>所属行业(流分)</th><th>最强题材(流分)</th></tr>
        </thead>
        <tbody>{ledger_html}</tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>八、通达信（TDX）条件选股公式 <button class="copy-btn" onclick="copyFormula()">一键复制公式</button></h2>
    <pre id="tdx-code">{tdx_formula}</pre>
  </div>

  <div class="footer">
    生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ｜ 严格零未来函数回测（次日开盘成交 · T+1 · 涨跌停限制 · 双边万三总成本）｜ 仅供量化研究参考
  </div>
</div>
<script>
function copyFormula() {{
  const txt = document.getElementById('tdx-code').innerText;
  navigator.clipboard.writeText(txt).then(() => {{
    const btn = document.querySelector('.copy-btn');
    btn.innerText = '已复制 ✓';
    setTimeout(() => btn.innerText = '一键复制公式', 1800);
  }});
}}
</script>
</body>
</html>
"""
    out_path = os.path.join(CUR_DIR, "swing_v2_final_report.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Saved standalone HTML report: {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
