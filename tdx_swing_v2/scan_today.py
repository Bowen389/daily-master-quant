"""
Daily Live Scanner for Upgrade A+ (including 120-day realized-loss blacklist).
Prints:
  1. Latest Trading Day Market Regime Status (CSI1000 vs MA5/MA20/MA60 + Breadth20 vs 42%)
  2. Top 8 Capital-Inflow Industries & Top 8 Capital-Inflow Concept Themes
  3. Strict Upgrade A+ Candidates (Mode B 缩量低吸 + Dual Flow + Tier1/2a + Blacklist check)
  4. Watchlist / Near-Miss Candidates (Mode A 温和转强阳线 & 4-pillar stocks without dip-vol cap)
"""

import os
import numpy as np
from backtest_swing import load_data, precompute_features
from generate_html_report_aplus import run_aplus_full, FULL_S

CUR_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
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
    blowoff_bar = (C / np.maximum(feat["ma5"], eps) - 1.0) >= 0.085

    T = len(dates)
    t_last = T - 1
    idx1000 = z["idx_sh000852"]
    idx300 = z["idx_sh000300"]
    i5 = np.array([np.mean(idx1000[max(0, t-4):t+1]) for t in range(T)])
    i20 = np.array([np.mean(idx1000[max(0, t-19):t+1]) for t in range(T)])
    i60 = np.array([np.mean(idx1000[max(0, t-59):t+1]) for t in range(T)])

    ind_sc = np.nan_to_num(feat["ind_sc"], 0.0)
    gn_sc = np.nan_to_num(feat["gn_sc"], 0.0)
    tight = np.clip((0.12 - np.nan_to_num(feat["prev5_rng"], 0.12)) / 0.05, -1.0, 2.0)
    rank_aplus = (0.45 * ind_sc + 0.35 * gn_sc + 0.20 * tight + 0.35 * feat["tier2a_c_gt60"].astype(np.float32)).astype(np.float32)

    sig_B = feat["universe"] & feat["tier_1_2a"] & feat["mf_core"] & feat["con_base"] & feat["con_dip"] & feat["flow_dual"]
    sig_A = feat["universe"] & feat["tier_1_2a"] & feat["mf_core"] & feat["con_base"] & feat["con_turn"] & feat["flow_dual"]
    # Near-miss: 4 pillars met (tier_1_2a + mf_core + con_base + flow_dual), relaxing only today's exact dip bar
    sig_watch = feat["universe"] & feat["tier_1_2a"] & feat["mf_core"] & feat["con_base"] & feat["flow_dual"] & (~sig_B)

    # Reconstruct active 120-day realized-loss blacklist up to t_last
    r_hist = run_aplus_full(dates, feat, blowoff_bar, stock_ind_pos, sig_B, rank_aplus, idx1000, i5, i20, FULL_S, int(dates[t_last]), blacklist_cooldown=120)
    active_ban = {}
    for tr in r_hist["trades"]:
        if tr["ret"] < 0.0 and (t_last - tr["exit_t"]) <= 120:
            active_ban[tr["idx"]] = (tr["exit_date"], tr["ret"])

    # 1. Market Regime Status
    b20_now = feat["mkt_breadth20"][t_last] * 100
    b20_prev = feat["mkt_breadth20"][t_last - 1] * 100
    cond_1k_5 = idx1000[t_last] > i5[t_last]
    cond_5_20 = i5[t_last] > i20[t_last]
    cond_b20 = feat["mkt_breadth20"][t_last] >= 0.42
    cond_mkt = feat["mkt_ok"][t_last]
    regime_on = bool(cond_mkt and cond_b20 and cond_1k_5 and cond_5_20)

    print("=" * 115)
    print(f"升级 A+ 实盘扫描报告 | 最新数据日期: {dates[t_last]} (次日 {dates[t_last]} 后开盘参考)")
    print("=" * 115)
    print(f"大盘开仓开关: {'【ON 允许开仓】' if regime_on else '【OFF 风控观望（不建议开新仓）】'}")
    print(f"  - 中证1000收盘: {idx1000[t_last]:.2f} | MA5={i5[t_last]:.2f} ({'✓ C>MA5' if cond_1k_5 else '✗ C<=MA5'}) | "
          f"MA20={i20[t_last]:.2f} ({'✓ MA5>MA20' if cond_5_20 else '✗ MA5<=MA20'}) | MA60={i60[t_last]:.2f}")
    print(f"  - 全A站上MA20广度: {b20_now:.1f}% (昨日 {b20_prev:.1f}%，阈值 >= 42.0%: {'✓ 达标' if cond_b20 else '✗ 未达标'})")
    print(f"  - 当前120日亏损冷却黑名单股票数: {len(active_ban)} 只")

    # 2. Top Capital-Inflow Industries & Concepts today
    # Reconstruct unique industry & concept scores on t_last
    ind_scores_today = {}
    for sidx in range(len(symbols)):
        ip = int(stock_ind_pos[sidx])
        if ip >= 0 and ip not in ind_scores_today and np.isfinite(feat["ind_sc"][t_last, sidx]):
            ind_scores_today[ip] = (feat["ind_sc"][t_last, sidx], b["s_ind_amt_ratio"][t_last, sidx], b["s_ind_rs10"][t_last, sidx])
    top_inds = sorted(ind_scores_today.items(), key=lambda kv: kv[1][0], reverse=True)[:8]
    print("\n今日资金流入前 8 行业:")
    print("  " + " | ".join(f"{ind_names[ip]}({sc:+.2f},量比{ar:.2f})" for ip, (sc, ar, rs) in top_inds))

    gn_scores_today = {}
    for sidx in range(len(symbols)):
        gj = int(gn_best_idx[t_last, sidx])
        if gj >= 0 and gj not in gn_scores_today and np.isfinite(feat["gn_sc"][t_last, sidx]):
            gn_scores_today[gj] = (feat["gn_sc"][t_last, sidx], b["s_gn_best_amt_ratio"][t_last, sidx])
    top_gns = sorted(gn_scores_today.items(), key=lambda kv: kv[1][0], reverse=True)[:8]
    print("今日资金流入前 8 题材:")
    print("  " + " | ".join(f"{gn_names[gj]}({sc:+.2f},量比{ar:.2f})" for gj, (sc, ar) in top_gns))

    def print_cands(title, mask, limit=15):
        cands = np.where(mask[t_last])[0]
        print(f"\n--- {title} (共 {len(cands)} 只) ---")
        if len(cands) == 0:
            print("  (无满足条件的标的)")
            return
        order = np.argsort(rank_aplus[t_last, cands])[::-1][:limit]
        for rk, k in enumerate(order, 1):
            i = int(cands[k])
            ip = int(stock_ind_pos[i])
            iname = ind_names[ip] if ip >= 0 else "-"
            gj = int(gn_best_idx[t_last, i])
            gname = gn_names[gj] if gj >= 0 else "-"
            tier = "Tier2a(破60★)" if feat["tier2a_c_gt60"][t_last, i] else "Tier1(四线)"
            ban_str = f" [黑名单! {active_ban[i][0]}亏{active_ban[i][1]*100:.1f}%]" if i in active_ban else ""
            raw_c = z["raw_close"][t_last, i]
            ret1 = feat["ret1"][t_last, i] * 100
            rng5 = feat["prev5_rng"][t_last, i] * 100
            vr20 = feat["V"][t_last, i] / max(np.nanmean(feat["V"][t_last - 19 : t_last + 1, i]), 1e-8)
            print(
                f"  {rk:2d}. {symbols[i]} {names[i]:6s} | 评分={rank_aplus[t_last,i]:+.2f} | 收={raw_c:6.2f} ({ret1:+5.2f}%) "
                f"量比={vr20:.2f} 5日振幅={rng5:4.1f}% | {tier:13s} | 行业:{iname}({ind_sc[t_last,i]:+.2f}) | 题材:{gname}({gn_sc[t_last,i]:+.2f}){ban_str}"
            )

    print_cands("【严格买点】升级 A+ 标准候选股 (Mode B 缩量低吸 + 四支柱双流入)", sig_B)
    print_cands("【备选观察 1】四支柱双流入 + 温和转强阳线 (Mode A)", sig_A, limit=10)
    print_cands("【备选观察 2】四支柱已成型但今日未缩量低吸 (明日盯盘回踩观察池)", sig_watch, limit=10)


if __name__ == "__main__":
    main()
