# 全 16 策略盘后自动化扫盘系统 (`daily-master-quant`)

整合 A 股 4 大策略体系（共 16 个子策略引擎）的盘后一键扫描与 GitHub Actions 自动化日报系统：

1. **模块一 · 7 引擎主力矩阵**：`IC-Alpha Pro` (20cm)、`MB-Alpha Pro (MBP-10)`、`38-N3`、`03-T2`、`23-B2`、`13-S18b`、`01-O2`
2. **模块二 · 消融升级双系统**：`IC-Alpha Pro (+vr60)`、`MB-Alpha Pro (21F)`
3. **模块三 · 波段与反包三合一**：`Swing V2 (升级 A+)`、`反包 V2 (T1 / P2)`、`V8-终极版 A`
4. **模块四 · 连板接力与首板三引擎**：`RL-Dragon+`、`FB-Pro+`、`RL-Break`

## 每日报告输出

- 最新报告（Markdown）：[`reports/latest_master_report.md`](reports/latest_master_report.md)
- 最新报告（HTML）：[`reports/latest_master_report.html`](reports/latest_master_report.html)
- 历史归档：`reports/master_report_YYYYMMDD.md` / `.html`

## 云端定时调度（GitHub Actions）

工作流位于 [`.github/workflows/daily.yml`](.github/workflows/daily.yml)：
- 每个交易日北京时间 **`17:23` / `18:17` / `20:41`** 及次日 **`08:13`** 错峰自动触发（含 `--skip-if-exists` 防重跑）；
- 自动从 GitHub Actions Cache（或 Release `baseline-v1`）恢复 TDX 基线，通过腾讯日线接口增量补齐所有缺失收盘日 + 东财龙虎榜；
- 跑完全部 16 个子策略后自动将新报告推送回 `main` 分支，并在 Actions Summary 展示。

## 本地运行

```bash
pip install -r requirements.txt
# 默认读取 ./tdx_data（若存在）或环境变量 TDX_ROOT（Windows 默认 D:\新建文件夹）
python run_master_daily.py
```
