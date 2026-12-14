import os
import numpy as np
import pandas as pd
from engine import load_data, build_arrays, attach_next_open
from optimize_research import load_industry_map

PROJ_DIR = os.path.dirname(os.path.abspath(__file__))


def round2(x):
    return np.floor(x * 100.0 + 0.5 + 1e-9) / 100.0


def scan_latest(n_recent_days=10):
    panel, sent, meta, cal = load_data()
    arrays = build_arrays(panel)
    panel = attach_next_open(panel, arrays)
    name_map = meta.set_index("std_id")["name"].to_dict()

    ind_map = load_industry_map()
    panel["ind"] = panel["std_id"].astype(str).map(ind_map).fillna("UNK")
    lu_by_ind = (
        panel[panel["is_lu_close"] & (~panel["is_st_now"])]
        .groupby(["d_idx", "ind"])
        .size()
        .rename("ind_lu_cnt")
        .reset_index()
    )
    panel = panel.merge(lu_by_ind, on=["d_idx", "ind"], how="left")
    panel["ind_lu_cnt"] = panel["ind_lu_cnt"].fillna(0).astype(np.int16)
    panel["ind_lu_others"] = np.maximum(panel["ind_lu_cnt"] - panel["is_lu_close"].astype(np.int16), 0)

    sent_cols = [
        "d_idx", "sh_close", "sh_above_ma20", "sh_ret", "lu_cnt", "zb_rate",
        "ld_cnt", "max_lb", "max_lb_3d_max", "lb2_cnt", "breadth",
        "zt_prem_ret", "zt_prem_3d", "zt_promo_rate", "lb2_prem_ret", "lb2_promo_rate",
    ]
    p = panel.merge(sent[sent_cols], on="d_idx", how="left")
    base = (~p["is_st_now"]) & (p["hist81_ok"]) & (p["close"] >= 3.0) & (p["avg_amt_20"] >= 3e7)
    p = p[base].copy()
    p["is_max_lb"] = p["consec_lu"] >= p["max_lb"]
    p["lb_rising"] = p["max_lb"] >= p["max_lb_3d_max"]
    p["is_yang"] = p["close"] >= p["open"] - 1e-6
    p["name"] = p["std_id"].map(name_map).fillna("")

    latest_date = int(cal[-1])
    latest_s = sent.iloc[-1]
    print("=" * 90)
    print(f"  TDX 每日盘后实盘扫描器 V2  |  信号日: {latest_date}  (用于下一交易日 09:25 挂单执行)")
    print("=" * 90)
    print(
        f"  上证收盘: {latest_s['sh_close']:.2f} ({latest_s['sh_ret']*100:+.2f}%) | "
        f"站上MA20: {'是' if latest_s['sh_above_ma20'] else '否'} | "
        f"全市场上涨占比: {latest_s['breadth']*100:.1f}%"
    )
    lb_rising_flag = latest_s["max_lb"] >= latest_s["max_lb_3d_max"]
    promo_val = latest_s["lb2_promo_rate"] if pd.notna(latest_s["lb2_promo_rate"]) else 0.0
    print(
        f"  涨停家数: {int(latest_s['lu_cnt'])} | 炸板率: {latest_s['zb_rate']*100:.1f}% | "
        f"跌停家数: {int(latest_s['ld_cnt'])} | 昨涨停今日均涨: {latest_s['zt_prem_ret']*100:+.2f}%"
    )
    print(
        f"  最高连板: {int(latest_s['max_lb'])}板 (3日最高:{int(latest_s['max_lb_3d_max'])}板, "
        f"上升期:{'是' if lb_rising_flag else '否'}) | "
        f"连板晋级率: {promo_val*100:.1f}% ({'安全/分歧' if promo_val < 0.50 else '过热高潮-禁接力'})"
    )
    rl_env_ok = lb_rising_flag and (latest_s["ld_cnt"] < 20) and (promo_val < 0.50)
    print(f"  >>> 连板接力情绪绿灯: {'[开启 GREEN]' if rl_env_ok else '[关闭 RED - 空仓避险]'}")
    print("-" * 90)

    today = p[p["date"] == latest_date].copy()

    # 1. RL-Dragon+ (V2: 最高板换手龙头 · 情绪上升去高潮 · 明日开盘区间 [-3%, +7%])
    rl = today[
        today["is_lu_close"]
        & (~today["is_yzb"])
        & (today["consec_lu"] >= 3)
        & (today["is_max_lb"])
        & (today["lb_rising"])
        & (today["turnover"] < 0.25)
        & (today["ld_cnt"] < 20)
        & (today["lb2_promo_rate"].fillna(0.3) < 0.50)
    ].copy()
    rl["score"] = rl["consec_lu"] * 10.0 - rl["trn_ma5"].fillna(0.5) * 20.0
    rl = rl.sort_values(["score", "std_id"], ascending=[False, True])
    print("\n【引擎1 · 连板接力 RL-Dragon+（最高板换手龙头 · 情绪上升去高潮 · 不接核按钮）】")
    if rl.empty:
        print("  今日无满足条件标的（空仓等待）。")
    else:
        for i, r in enumerate(rl.head(3).itertuples(index=False), 1):
            lo_p, hi_p = round2(r.close * 0.97), round2(r.close * 1.07)
            sec_tag = f"行业助攻+{int(r.ind_lu_others)}家" if r.ind_lu_others > 0 else "行业独狼(慎)"
            print(
                f"  #{i} {r.std_id} {r.name:<6s} | {int(r.consec_lu)}连板 | 收盘 {r.close:.2f} | "
                f"成交额 {r.amount/1e8:.2f}亿 | 换手 {r.turnover*100:.1f}% | {sec_tag} | "
                f"明日开盘有效区间[-3%,+7%]: [{lo_p:.2f}, {hi_p:.2f}]"
            )

    # 2. FB-Pro+ (V2: 低位温和首板N1 + 去伪换手秒板 vwap_ret<8.5% + 明日开盘区间 [-5%, +2%])
    fb = today[
        today["is_lu_close"]
        & (today["consec_lu_prev"] == 0)
        & (~today["is_yzb"])
        & (today["vwap_ret"] < 0.085)
        & (today["n1_reclaim"])
        & (today["vol_ratio20"] >= 1.2) & (today["vol_ratio20"] < 3.0)
        & (today["amount"] >= 3e8) & (today["amount"] < 10e8)
        & (today["pos60_prev"] < 0.20)
    ].copy()
    m60 = fb["ma60_dist"]
    s_m60 = np.where(m60 < 0.0, 100, np.where(m60 < 0.05, 75, np.where(m60 < 0.15, 40, 10)))
    s_vr = np.where(fb["vol_ratio20"] < 2.0, 100, 80)
    s_box = np.where(fb["box20"], 100, 40)
    fb["score"] = 35 + 0.20 * s_m60 + 0.15 * s_vr + 8 + 0.10 * s_box + 1e-12 * fb["amount"]
    fb = fb.sort_values(["score", "std_id"], ascending=[False, True])
    print("\n【引擎2 · 首板主策略 FB-Pro+（低位温和首板N1 · 去伪换手秒板 · 限价[-5%,+2%]）】")
    if fb.empty:
        print("  今日无满足条件标的（空仓等待）。")
    else:
        for i, r in enumerate(fb.head(3).itertuples(index=False), 1):
            lo_p, hi_p = round2(r.close * 0.95), round2(r.close * 1.02)
            tag = " [★唯一Top1]" if i == 1 else " [备选参考]"
            print(
                f"  #{i} {r.std_id} {r.name:<6s}{tag} | 收盘 {r.close:.2f} | "
                f"成交额 {r.amount/1e8:.2f}亿 | 量比 {r.vol_ratio20:.2f} | 均价涨 {r.vwap_ret*100:.2f}% | "
                f"60日位 {r.pos60_prev*100:.1f}% | 明日有效区间[-5%,+2%]: [{lo_p:.2f}, {hi_p:.2f}]"
            )

    # 3. RL-Break (辅策略)
    br = today[
        (today["consec_lu_prev"] == 2)
        & (~today["is_lu_close"])
        & (today["is_touched_lu"])
        & (today["is_yang"])
        & (today["ret_1d"] >= 0.05)
    ].copy()
    br = br.sort_values(["amount", "std_id"], ascending=[False, True])
    print("\n【引擎3 · 连板断板辅策略 RL-Break（严格两板碰板断板收阳）】")
    if br.empty:
        print("  今日无满足条件标的（空仓等待）。")
    else:
        for i, r in enumerate(br.head(3).itertuples(index=False), 1):
            print(
                f"  #{i} {r.std_id} {r.name:<6s} | 收盘 {r.close:.2f} ({r.ret_1d*100:+.2f}%) | "
                f"成交额 {r.amount/1e8:.2f}亿 | 换手 {r.turnover*100:.1f}% | 明日开盘非涨停买入"
            )


if __name__ == "__main__":
    scan_latest(10)
