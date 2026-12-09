from __future__ import annotations

import re
from pathlib import Path

from config import WORK_DIR

REPORT_DIR = WORK_DIR / "report"
AI_LOG_MD = REPORT_DIR / "SHEIN_F4_AI协作记录.md"
BUILD_PDF_PY = Path(__file__).resolve().parent / "build_report_pdf.py"
README_MD = WORK_DIR / "README.md"

AI_LOG_CONTENT = """# SHEIN AI 创新挑战赛 · AI 协作记录

## 01 使用的 AI 工具与模型

| 工具 / 模型（含版本） | 用在哪些环节 | 谁在用 | 费用或额度（没有写“无”） |
|---|---|---|---|
| Gemini（网页端大语言模型） | 赛题指标拆解、生存分析与凸优化数学推导、核心代码起草、图表审查与排版调试 | 队长（单人参赛） | [请按实核对：免费额度 / 订阅制] |
| 本地 AI 编程助手（按实际使用工具核对版本） | 代码一致性交叉核验、局部脚本排错与实验日志审计 | 队长（单人参赛） | [请按实核对：无 / 订阅制] |

---

## 02 分工概览

| 环节 | 人负责 | AI 负责 | 人怎么检查 AI 的产出 |
|---|---|---|---|
| 理解题目与业务 | 拆解官方评测公式、确认 `issue_time` 信息边界与防泄漏红线、人工抽查原始字段语义 | 协助推导双 SLA 紧约束条件（`P97 - 24h > P90`）与非对称报童风险分配思路 | 用原始 526.7 万训练数据与 91.1 万测试数据逐列跑统计脚本核验假设 |
| 数据处理与建模 / 开发 | 规划 Parquet 物理分离、本机 RTX 5060 GPU 与 32 核 CPU 训练流程、全量运行调试并修改关键逻辑 | 编写向量化特征工程、LightGBM 分位训练、PyTorch ResNet、Stute KM 权重与 CLOP 二分求解初版代码 | 逐文件审查是否读取截点后标签、检查语法/运行时长/内存占用，并对比本地日志 |
| 验证与测试 | 设计 90.4 万行零泄漏 Holdout 消融与线上 `09-21` 专项风控审计，拍板最终封版策略 | 编写评测指标脚本、风控审计脚本与半衰期灵敏度对照代码 | 逐服务商核对 `r_g / s_g / ME / Pen_ontime / Pen_severe`、冷启动渠道与边界合规性 |
| 报告、演示与其他 | 审定 6 张配图与 9 页方案 PDF、剔除不实图表、整理可复现仓库与 `README.md` | 编写 300-DPI Matplotlib 出图脚本、SVG 系统架构图及 HTML/Edge PDF 排版脚本 | 逐像素检查配图遮挡/字体乱码/边界伪峰，逐页核对 PDF 溢出与 `.npz` 实测数据一致性 |

---

## 03 成本与时间

| 本队投入总时长（全队合计） | AI 调用的大致费用 | 用 AI 节省的时间（估计） | 其他说明 |
|---|---|---|---|
| [请按实核对：约 XX 小时（2026-12-08 至 12-09 集中冲刺）] | [请按实核对：约 XX 元 / 仅使用已有订阅额度] | [请按实核对：约 15–20 小时，主要节省在向量化代码编写与排版调试] | 全部训练、推理与校验均在本地单机（32 核 CPU + RTX 5060 GPU）独立完成 |

---

## 04 协作记录（按时间，记录对作品有实际影响的节点）

| 编号 | 日期 | 要解决的任务 | 给 AI 的输入（摘要） | AI 的产出（摘要） | 处理结果 | 说明 |
|---|---|---|---|---|---|---|
| 1 | 2026-12-08 | 数据清洗、防泄漏物理分离与基线评测搭建 | 赛题字段说明、双 SLA 评测公式及截点隔离要求 | 起草 `prepare_data.py`、`config.py`、`metrics.py`、`features.py`、`train_v1.py` | 修改后采纳 | 人工核查原始字段语义并锁定 `sign_time < cutoff` 硬过滤与 `y = lag + y_post` 目标分解 |
| 2 | 2026-12-08 | 构建 122 维全因果特征体系（v2） | 要求构造单量激增、43 列上游里程碑拥堵及层级分位特征 | 输出 `features_v2.py` | 修改后采纳 | 人工排查剔除伪邮编切片特征，并将 `vol_surge` 改为逐单因果滚动 `[t-15d, t-1d)` 基线 |
| 3 | 2026-12-08 | 异构概率分位建模与跨家族融合 | 结合 LightGBM 尾部过拟合诊断与本机 RTX 5060 GPU 环境，要求增加神经网络融合 | 编写 `nn_quantile.py`（单调多分位 ResNet）与 `train_v2_ensemble.py` | 修改后采纳 | 修正 S2-NN 强训 6 轮过拟合问题，严格沿用早停轮数；线上袋外 `q97` Pinball Loss 降至 `0.02044` |
| 4 | 2026-12-08 | 有界拉格朗日凸优化（CLOP-v3）与包络定理报童裕度 | 提出突破全员拉高分位瓶颈、按组占比分配安全垫的优化需求 | 推导并实现 `exp_v2_clop_opt.py`、`clop_fast.py`、`submit_final.py` | 采纳 | 本地 90.4 万 Holdout 严格版评分降至 `86.624h`（超越 111.17h 服务商级未来先知常值下界） |
| 5 | 2026-12-08 | 线上 `09-21` 截点逐服务商风控审计 | 要求对比线上 `v3` 与本地 `Holdout` 分布差异，检查放量与冷启动风险 | 编写 `audit_online_risk.py`、`diagnose_km_shift.py` | 采纳 | 实测抓出 `SignWin` 导致 `LSP_0007` 出现 `raw_loc = -0.461, beta = 0`（均值骤降至 217.78h）的幸存者偏差隐患 |
| 6 | 2026-12-08 ~ 12-09 | 引入 35 天 Stute 加权 KM 抗删失生存校准（KM-CLOP-v4） | 要求在不读取截点后标签的前提下，将全部在途删失风险集纳入校准权重 | 编写 `clop_km_v4.py`、`run_km_clop_v4.py` 并输出终版 `sub_final_v4_km_strict.csv` | 修改后采纳 | 人工将 KM 窗口由 16 天扩至 35 天并增设袋外离散度 `scale_oof` 兜底；线上 `LSP_0007` 恢复 `beta = 575.0`、均值回调至 `233.80h` |
| 7 | 2026-12-09 | 生成 300-DPI 论文配图与矢量架构图 | 要求全部基于真实 `.npz` / `.parquet` 产物绘图，清晰呈现漂移、消融与削峰效果 | 编写 `make_report_figures.py`（6 张 300-DPI 数据图）与内联 SVG 系统架构图 | 修改后采纳 | 弃用概念性 3D 假轨迹图，改画真实数据驱动的 2D 残差削峰图（图 6），并修复遮挡、字体乱码与边缘伪刺 |
| 8 | 2026-12-09 | 构建技术方案 PDF、拆分独立协作记录与可复现仓库 | 要求严格 ≤10 页、口径与实测日志一致，并按模板拆分《AI 协作记录》与推送公开 Git 仓库 | 编写 `build_report_pdf.py`、`fix_pdf_overflow.py`、`fix_p1_details.py`、`README.md` | 修改后采纳 | 修复第 1/3/5 页底部溢出、f-string 语法错误及 5 处严谨度口径，完成正文 9 页 PDF 与本独立文档拆分 |

---

## 05 纠错记录（AI 给了错误或不合适的结果，你们发现并纠正的过程）

| 编号 | AI 的错误 | 怎么发现的 | 怎么纠正的 | 之后怎么避免 | 对应记录编号 |
|---|---|---|---|---|---|
| 1 | 拟对 `shpp_post_no` 按位切片构造美国邮编 `zip1/zip2/zip3` 地理特征 | 人工抽样查看原始字段值，发现其实际为脱敏匿名编码 `PC_数字`，前缀无真实地理含义 | 彻底剔除伪邮编切片，改用真实行政粒度 `shpp_chnl × shpp_prvn_nm` 成熟统计（最终成为 Top 1 重要特征，Gain `221.2×10⁴`） | 任何特征工程落地前，先用脚本抽样核对原始字段格式与业务语义 | 2 |
| 2 | v1 `vol_surge` 使用固定 `[cutoff-14d, cutoff)` 分母导致跨月尺度错位；S2-NN 强制训练 `max(best_ep, 6)` 轮引发过拟合 | 核对 8 月与 9 月单量分布及 NN 逐轮验证集 Pinball Loss，发现线上 NN 在第 1 轮即达最优，强训 6 轮验证误差上升 | 将 `vol_surge` 改为逐单严格因果滚动 `[t-15d, t-1d)` 基准；S2-NN 严格沿用早停最优轮数 | 涉及时间窗口特征必须检查训练/测试分布同构性；重训阶段严格锁定验证早停超参 | 2、3 |
| 3 | 线上初版 `sub_final_v3` 沿用 9 天签收窗 `SignWin [09-12, 09-21)` 拟合校准器，对减速放量服务商产生严重幸存者偏差 | 运行 `audit_online_risk.py` 逐组对比本地与线上分布，发现 `LSP_0007` 线上均值骤降 −32.4h 至 `217.78h` 且 `raw_loc = -0.461, beta = 0` | 弃用 `SignWin`，改用严格零泄漏 Stute 加权 KM 生存质量原生重拟合 `CLOP-v4`，使 `LSP_0007` 恢复 `beta = 575.0`、均值回升至 `233.80h` | 任何线上封版前必跑逐服务商、逐日与冷启动专项风控审计，不唯本地单点总分论 | 5、6 |
| 4 | 初版 Stute KM 默认设置 `window_days = 16`（384h），且未防止早期入训样本拉窄残差离散度 `scale_g` | 运行 `diagnose_km_shift.py` 实测发现 384h 处 `LSP_0004` 仍有 `min_surv = 10.67%` 在途，尾部被截断封顶；且校准队列 `oof_w_pct` 为 `83%~94%` | 将 KM 窗口扩展至 `window_days = 35`（840h，保持 `hl = 4.5d`），全组 `min_surv ≤ 0.74%`；在 `clop_km_v4.py` 增加 `scale_g = max(scale_km, scale_oof)` 兜底 | 生存分析窗口必须大于最长尾服务商 P99 时效，并核查队列末端生存率与袋外占比 | 6 |
| 5 | 拟用含虚构坐标的 3D 轨迹图做可视化；图 1/3/4 存在图例遮挡与箭头穿字；图 6 指定 `monospace` 导致中文方块乱码且 `np.clip` 造成边缘假尖刺 | 人工逐图放大检查渲染后的 PNG 图片，逐项核对图上数值与 `.npz` 产物 | 弃用 3D 假图，改用真实 Holdout 产物绘制 2D 三服务商残差削峰图（图 6）；调整图 1/3/4 纵轴与图例位置，移除 `monospace` 与 `np.clip` | 所有图表坚持 100% 真实产物驱动，导出后必须人工逐图核验文字、坐标与数值 | 7 |
| 6 | 初版 `build_report_pdf.py` 存在 f-string 未转义语法错、第 1/3/5 页底部与页脚重叠，以及 5 处统计口径/内存规格表述偏乐观（如“峰值内存 < 6 GB”、“MD5 校验”） | 实跑报错并逐页人工翻查导出 PDF，同时对照源码核查每一处数字与口径 | 修复语法并编写 `fix_pdf_overflow.py` 与 `fix_p1_details.py`，统一修正为实测口径（常规 16–32 GB 内存、ID/行数/合规校验、`244.52h` 等），并将 AI 协作记录拆分为独立文档 | PDF 导出后必须逐页检查版心溢出，并与代码和实测日志做交叉一致性复核 | 8 |

---

## 06 小结

| 问题 | 回答 |
|---|---|
| AI 帮助最大的地方 | 将复杂统计与运筹想法（如 122 维向量化因果特征、PyTorch 单调分位 ResNet、Stute 加权 KM 概率质量及 13 步 CLOP 凸二分求解器）快速转化为可运行的工程代码，并大幅缩短了 300-DPI 论文配图与精确控页 PDF 排版周期。 |
| AI 最不可靠、必须人工把关的地方 | ① 容易在未探查原始数据时做想当然假设（如把脱敏编码当美国邮编）；② 对非平稳时序下的右删失边界与极端长尾截断（16 天窗截死 `LSP_0004`、`SignWin` 击穿 `LSP_0007`）缺乏直觉预警；③ 容易在文档细节上出现口径夸大、数值微小舍入差或排版溢出，必须靠人工实测与逐页审计兜底。 |
| 重来一次，会怎么调整分工 | 在项目第 1 天先由人工完成全量数据体检与字段枚举报告（含各服务商长尾生存曲线与测试期放量扫描），把体检结论作为硬约束输入给 AI，再由 AI 并行生成特征、模型与校准代码，从而避免后期返工并留出更充裕的时间探索多模型融合与细粒度风控。 |
"""


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 写入独立的《AI 协作记录》Markdown（确保不含任何 '>' 提示行）
    bad_md = [ln for ln in AI_LOG_CONTENT.splitlines() if ln.strip().startswith(">")]
    assert not bad_md, f"AI 协作记录残留提示行: {bad_md}"
    AI_LOG_MD.write_text(AI_LOG_CONTENT.strip() + "\n", encoding="utf-8")
    print(f"[SAVED] 独立 AI 协作记录已生成: {AI_LOG_MD}")

    # 2. 从 build_report_pdf.py 中移除第 2 页（AI 协作记录），并把页码统一更新为 共 9 页
    text = BUILD_PDF_PY.read_text(encoding="utf-8")
    p2_marker = "<!-- ==================== 第 2 页：AI 协作记录 ==================== -->"
    p3_marker = "<!-- ==================== 第 3 页：第 1 章 赛题解构与数据深度诊断 ==================== -->"

    if p2_marker in text:
        assert p3_marker in text, "未找到第 3 页锚点，无法自动删除第 2 页"
        idx2 = text.index(p2_marker)
        idx3 = text.index(p3_marker)
        text = text[:idx2] + text[idx3:]
        print("[REMOVED] 已从 build_report_pdf.py 移除第 2 页《AI 协作记录》")
    else:
        print("[SKIP] build_report_pdf.py 中已无第 2 页《AI 协作记录》")

    # 原子化重排页脚：第 1 页 -> 第 1 页 / 共 9 页；原第 3~10 页 -> 第 2~9 页 / 共 9 页
    def _renumber(m: re.Match[str]) -> str:
        num = int(m.group(1))
        new_num = 1 if num == 1 else num - 1
        return f"第 {new_num} 页 / 共 9 页"

    text, n_foot = re.subn(r"第 (\d+) 页 / 共 10 页", _renumber, text)
    if n_foot:
        print(f"[RENUMBERED] 已重排 {n_foot} 处页脚为 共 9 页")

    # 同步第 1 页代码说明里的页数文案
    text = text.replace("10 页 PDF", "9 页 PDF")
    BUILD_PDF_PY.write_text(text, encoding="utf-8")
    print(f"[UPDATED] {BUILD_PDF_PY}")

    # 3. 同步更新 README.md（注明 9 页正文 PDF 与独立 AI 协作记录文档）
    if README_MD.exists():
        rd = README_MD.read_text(encoding="utf-8")
        rd = rd.replace("最终 10 页技术方案 PDF", "最终 9 页技术方案 PDF（含《作品说明单》）")
        rd = rd.replace("10 页 PDF", "9 页 PDF")
        if "SHEIN_F4_AI协作记录.md" not in rd:
            rd = rd.replace(
                "与 6 张 300-DPI 高清图（`figures/`）",
                "、独立《AI 协作记录》（`SHEIN_F4_AI协作记录.md`）与 6 张 300-DPI 高清图（`figures/`）",
            )
        README_MD.write_text(rd, encoding="utf-8")
        print(f"[UPDATED] {README_MD}")


if __name__ == "__main__":
    main()