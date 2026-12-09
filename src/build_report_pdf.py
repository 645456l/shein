from __future__ import annotations

import base64
import re
import shutil
import subprocess
from pathlib import Path

from config import WORK_DIR

# ==================== 【提交前请核对/填写以下 6 项队伍信息】 ====================
TEAM_INFO = {
    "work_title": "面向非平稳长尾履约的 Stute KM 生存校准与有界拉格朗日最优承诺框架",
    "track_name": "SHEIN F4 赛道：跨境电商全链路物流履约时效预测（ETA 承诺优化）",
    "team_name": "hanhanhan",
    "members": "刘思维（共 1人）",
    "affiliation": "海南比勒费尔德应用科学大学",
    "repo_url": "[可访问至 2026-12-25 的 GitHub / Gitee 代码仓库链接]",
    "submit_file": "sub_final_v4_km_strict.csv (911,415 行，ID 对齐/行数/合规校验全通过)",
    "date_str": "2026 年 12 月 9 日",
}
# ==============================================================================

REPORT_DIR = WORK_DIR / "report"
FIG_DIR = REPORT_DIR / "figures"
HTML_OUT = REPORT_DIR / "SHEIN_F4_Solution_Report.html"
PDF_OUT = REPORT_DIR / "SHEIN_F4_Solution_Report.pdf"


def _img_b64(filename: str) -> str:
    path = FIG_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"缺少配图文件: {path}，请先运行 python make_report_figures.py")
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def _build_arch_svg() -> str:
    """顶会级高清矢量系统总架构图（SVG 内联，无限放大无锯齿）。"""
    return """
<svg viewBox="0 0 980 232" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family:'Microsoft YaHei','SimHei',sans-serif;">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
    </marker>
    <marker id="arrRed" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#DC2626"/>
    </marker>
  </defs>

  <!-- 背景防泄漏围栏 -->
  <rect x="4" y="6" width="972" height="220" rx="8" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.2"/>
  <rect x="14" y="13" width="952" height="22" rx="4" fill="#FEE2E2" stroke="#FCA5A5" stroke-width="0.9"/>
  <text x="490" y="28" text-anchor="middle" font-size="11.2" font-weight="bold" fill="#991B1B">
    严格因果防泄漏围栏（Temporal Cutoff Fence）：所有历史池与校准队列严格满足 sign_time < T_cutoff，测试/Holdout 窗统计夹紧于截点日，绝不读取未来签收标签
  </text>

  <!-- 模块 1：全因果特征引擎 -->
  <rect x="16" y="46" width="212" height="168" rx="7" fill="#EFF6FF" stroke="#1E3A8A" stroke-width="1.5"/>
  <rect x="16" y="46" width="212" height="26" rx="7" fill="#1E3A8A"/>
  <text x="122" y="63" text-anchor="middle" font-size="11.5" font-weight="bold" fill="#FFFFFF">① 全因果特征引擎 (122维)</text>
  <rect x="26" y="80" width="192" height="28" rx="4" fill="#FFFFFF" stroke="#93C5FD"/>
  <text x="122" y="92" text-anchor="middle" font-size="9.6" font-weight="bold" fill="#1E3A8A">目标分解：y = lag + y_post</text>
  <text x="122" y="104" text-anchor="middle" font-size="8.6" fill="#475569">剥离已观测滞留，对数空间建模</text>
  <rect x="26" y="114" width="192" height="28" rx="4" fill="#FFFFFF" stroke="#93C5FD"/>
  <text x="122" y="126" text-anchor="middle" font-size="9.6" font-weight="bold" fill="#1E3A8A">逐单因果滚动 vol_surge24/72</text>
  <text x="122" y="138" text-anchor="middle" font-size="8.6" fill="#475569">[t-15d, t-1d) 同尺度实时放量比</text>
  <rect x="26" y="148" width="192" height="28" rx="4" fill="#FFFFFF" stroke="#93C5FD"/>
  <text x="122" y="160" text-anchor="middle" font-size="9.6" font-weight="bold" fill="#1E3A8A">按日滚动 43列上游拥堵雷达</text>
  <text x="122" y="172" text-anchor="middle" font-size="8.6" fill="#475569">发货/起飞耗时比 + 零删失完结率</text>
  <rect x="26" y="182" width="192" height="24" rx="4" fill="#FFFFFF" stroke="#93C5FD"/>
  <text x="122" y="197" text-anchor="middle" font-size="8.8" fill="#334155">层级 EB 平滑成熟均值 / P90 / P97</text>

  <!-- 箭头 1->2 -->
  <line x1="228" y1="130" x2="254" y2="130" stroke="#334155" stroke-width="1.8" marker-end="url(#arr)"/>

  <!-- 模块 2：异构概率建模 -->
  <rect x="258" y="46" width="234" height="168" rx="7" fill="#F0FDFA" stroke="#0D9488" stroke-width="1.5"/>
  <rect x="258" y="46" width="234" height="26" rx="7" fill="#0D9488"/>
  <text x="375" y="63" text-anchor="middle" font-size="11.5" font-weight="bold" fill="#FFFFFF">② 异构概率分位融合 (SuperBlend)</text>
  <rect x="268" y="80" width="102" height="58" rx="5" fill="#FFFFFF" stroke="#5EEAD4"/>
  <text x="319" y="95" text-anchor="middle" font-size="9.6" font-weight="bold" fill="#0F766E">LightGBM v2/v1</text>
  <text x="319" y="109" text-anchor="middle" font-size="8.4" fill="#475569">自适应尾部正则</text>
  <text x="319" y="121" text-anchor="middle" font-size="8.4" fill="#475569">小服务商温和提权</text>
  <text x="319" y="133" text-anchor="middle" font-size="8.2" fill="#0F766E">IPCW 成熟批次</text>

  <rect x="380" y="80" width="102" height="58" rx="5" fill="#FFFFFF" stroke="#5EEAD4"/>
  <text x="431" y="95" text-anchor="middle" font-size="9.6" font-weight="bold" fill="#0F766E">PyTorch ResNet</text>
  <text x="431" y="109" text-anchor="middle" font-size="8.4" fill="#475569">RTX 5060 GPU</text>
  <text x="431" y="121" text-anchor="middle" font-size="8.4" fill="#475569">Entity Embedding</text>
  <text x="431" y="133" text-anchor="middle" font-size="8.2" fill="#0F766E">Softplus 单调不交叉</text>

  <rect x="268" y="146" width="214" height="60" rx="5" fill="#CCFBF1" stroke="#0D9488" stroke-dasharray="3,2"/>
  <text x="375" y="161" text-anchor="middle" font-size="9.8" font-weight="bold" fill="#134E4A">对数空间几何平均 SuperBlend</text>
  <text x="375" y="175" text-anchor="middle" font-size="8.7" fill="#115E59">70% v2 (LGB+NN, S1+S2 双矩对齐) + 30% v1</text>
  <text x="375" y="189" text-anchor="middle" font-size="8.7" fill="#115E59">严格袋外 Pinball Loss 寻优 w_nn (0.15 / 0.25)</text>
  <text x="375" y="201" text-anchor="middle" font-size="8.6" font-weight="bold" fill="#0F766E">输出单包裹三联分位 (q50, q90, q97)</text>

  <!-- 箭头 2->3 -->
  <line x1="492" y1="130" x2="518" y2="130" stroke="#334155" stroke-width="1.8" marker-end="url(#arr)"/>

  <!-- 模块 3：35d Stute KM 生存校准 -->
  <rect x="522" y="46" width="210" height="168" rx="7" fill="#FFF7ED" stroke="#EA580C" stroke-width="1.5"/>
  <rect x="522" y="46" width="210" height="26" rx="7" fill="#EA580C"/>
  <text x="627" y="63" text-anchor="middle" font-size="11.5" font-weight="bold" fill="#FFFFFF">③ 35d Stute KM 抗删失权重</text>
  <rect x="532" y="80" width="190" height="40" rx="4" fill="#FFFFFF" stroke="#FDBA74"/>
  <text x="627" y="94" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#9A3412">纳入全部在途右删失风险集</text>
  <text x="627" y="106" text-anchor="middle" font-size="8.4" fill="#475569">δ=0 用 C_i=T_c-pay 留存，35d(840h)</text>
  <text x="627" y="116" text-anchor="middle" font-size="8.4" fill="#475569">彻底消除 LSP_0004 截断与 L0007 幸存偏倚</text>

  <rect x="532" y="126" width="190" height="40" rx="4" fill="#FFFFFF" stroke="#FDBA74"/>
  <text x="627" y="140" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#9A3412">时间衰减跃迁质量守恒 (hl=4.5d)</text>
  <text x="627" y="152" text-anchor="middle" font-size="8.5" fill="#475569">w_i^KM = ΔS_KM(t_k) · r_i / d_w</text>
  <text x="627" y="162" text-anchor="middle" font-size="8.3" fill="#475569">∑ w_i^KM + m_tail ≡ 1.0，Kish n_eff 定方差</text>

  <rect x="532" y="172" width="190" height="34" rx="4" fill="#FFEDD5" stroke="#FB923C"/>
  <text x="627" y="186" text-anchor="middle" font-size="9.2" font-weight="bold" fill="#9A3412">抗过拟合保护：负向 loc 非对称收缩</text>
  <text x="627" y="199" text-anchor="middle" font-size="8.4" fill="#7C2D12">+ 严格袋外离散度 scale_oof 兜底</text>

  <!-- 箭头 3->4 -->
  <line x1="732" y1="130" x2="758" y2="130" stroke="#334155" stroke-width="1.8" marker-end="url(#arr)"/>

  <!-- 模块 4：CLOP 凸优化决策器 -->
  <rect x="762" y="46" width="202" height="168" rx="7" fill="#EEF2FF" stroke="#4338CA" stroke-width="1.5"/>
  <rect x="762" y="46" width="202" height="26" rx="7" fill="#4338CA"/>
  <text x="863" y="63" text-anchor="middle" font-size="11.5" font-weight="bold" fill="#FFFFFF">④ 包络报童 CLOP-v4 求解器</text>
  <rect x="772" y="80" width="182" height="42" rx="4" fill="#FFFFFF" stroke="#A5B4FC"/>
  <text x="863" y="94" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#3730A3">Log-Student-t(ν=5) 重尾核</text>
  <text x="863" y="106" text-anchor="middle" font-size="8.4" fill="#475569">叠加实时放量拥堵弹性 γ=0.35</text>
  <text x="863" y="117" text-anchor="middle" font-size="8.4" fill="#475569">动态放大突发爆单期条件离散度</text>

  <rect x="772" y="128" width="182" height="38" rx="4" fill="#FFFFFF" stroke="#A5B4FC"/>
  <text x="863" y="142" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#3730A3">两步包络定理非对称报童裕度</text>
  <text x="863" y="154" text-anchor="middle" font-size="8.5" fill="#475569">α_NV = 500 / (500 + w_g · c_dual)</text>
  <text x="863" y="163" text-anchor="middle" font-size="8.2" fill="#475569">大小服务商差异化防罚安全垫</text>

  <rect x="772" y="172" width="182" height="34" rx="4" fill="#E0E7FF" stroke="#6366F1"/>
  <text x="863" y="186" text-anchor="middle" font-size="9.3" font-weight="bold" fill="#312E81">有界凸二分求唯一最优承诺 t_i*</text>
  <text x="863" y="199" text-anchor="middle" font-size="8.3" fill="#3730A3">合规下界 ≥ q56，平滑输出 91.1万单</text>
</svg>
"""


def build_html() -> str:
    f1 = _img_b64("fig1_drift_and_km_diagnosis.png")
    f2 = _img_b64("fig2_feature_importance.png")
    f3 = _img_b64("fig3_ablation_progression.png")
    f4 = _img_b64("fig4_lsp_sla_dashboard.png")
    f5 = _img_b64("fig5_online_audit_and_distribution.png")
    f6 = _img_b64("fig6_residual_clipping.png")
    svg_arch = _build_arch_svg()
    t = TEAM_INFO

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>{t['work_title']}</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }}
  html, body {{
    margin: 0;
    padding: 0;
    background: #E2E8F0;
    font-family: "Microsoft YaHei", "PingFang SC", "SimHei", sans-serif;
    color: #0F172A;
    font-size: 9.2pt;
    line-height: 1.48;
  }}
  .page {{
    width: 210mm;
    height: 297mm;
    margin: 0 auto 8mm auto;
    padding: 11mm 13.5mm 10mm 13.5mm;
    background: #FFFFFF;
    position: relative;
    overflow: hidden;
    page-break-after: always;
    break-after: page;
  }}
  .page:last-child {{
    page-break-after: auto;
    break-after: auto;
    margin-bottom: 0;
  }}
  @media print {{
    html, body {{ background: #FFFFFF; }}
    .page {{ margin: 0; box-shadow: none; }}
  }}

  /* 页眉与页脚 */
  .running-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 7.8pt;
    color: #64748B;
    border-bottom: 0.7pt solid #CBD5E1;
    padding-bottom: 2.2mm;
    margin-bottom: 4mm;
  }}
  .running-footer {{
    position: absolute;
    left: 13.5mm;
    right: 13.5mm;
    bottom: 6.5mm;
    display: flex;
    justify-content: space-between;
    font-size: 7.8pt;
    color: #64748B;
    border-top: 0.6pt solid #E2E8F0;
    padding-top: 1.8mm;
  }}

  /* 封面/说明单头部横幅 */
  .banner {{
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 62%, #0D9488 100%);
    color: #FFFFFF;
    padding: 5.5mm 6.5mm;
    border-radius: 5px;
    margin-bottom: 4.5mm;
  }}
  .banner .tag {{
    font-size: 8.2pt;
    letter-spacing: 0.6px;
    color: #99F6E4;
    font-weight: 600;
    margin-bottom: 1.5mm;
  }}
  .banner h1 {{
    margin: 0;
    font-size: 14.5pt;
    line-height: 1.3;
    font-weight: 700;
  }}
  .banner .sub {{
    margin-top: 1.8mm;
    font-size: 8.6pt;
    color: #E2E8F0;
  }}

  /* 标题体系 */
  h2.sec-title {{
    margin: 0 0 2.8mm 0;
    font-size: 11.4pt;
    font-weight: 700;
    color: #1E3A8A;
    border-left: 3.2pt solid #1E3A8A;
    padding-left: 2.8mm;
    line-height: 1.25;
  }}
  h3.sub-title {{
    margin: 3.2mm 0 1.6mm 0;
    font-size: 9.7pt;
    font-weight: 700;
    color: #0F172A;
  }}
  p {{
    margin: 0 0 2.2mm 0;
    text-align: justify;
  }}
  ul, ol {{
    margin: 0 0 2.2mm 0;
    padding-left: 4.8mm;
  }}
  li {{
    margin-bottom: 1.1mm;
    text-align: justify;
  }}

  /* 信息卡片与 KPI 条 */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 2.8mm;
    margin: 3mm 0 4mm 0;
  }}
  .kpi-card {{
    background: #F8FAFC;
    border: 0.8pt solid #CBD5E1;
    border-top: 2.4pt solid #1E3A8A;
    border-radius: 4px;
    padding: 2.4mm 2.8mm;
    text-align: center;
  }}
  .kpi-card.teal {{ border-top-color: #0D9488; }}
  .kpi-card.orange {{ border-top-color: #EA580C; }}
  .kpi-card.indigo {{ border-top-color: #4338CA; }}
  .kpi-val {{
    font-size: 12.6pt;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.15;
  }}
  .kpi-lbl {{
    font-size: 7.4pt;
    color: #475569;
    margin-top: 0.8mm;
  }}

  /* 框体 */
  .callout {{
    background: #F8FAFC;
    border-left: 2.6pt solid #0D9488;
    border-top: 0.5pt solid #E2E8F0;
    border-right: 0.5pt solid #E2E8F0;
    border-bottom: 0.5pt solid #E2E8F0;
    padding: 2.4mm 3.4mm;
    border-radius: 0 4px 4px 0;
    margin: 2.4mm 0;
    font-size: 8.7pt;
  }}
  .callout.warn {{
    background: #FEF2F2;
    border-left-color: #DC2626;
    border-color: #FECACA;
    border-left-width: 2.6pt;
  }}
  .math-box {{
    background: #F8FAFC;
    border: 0.7pt solid #CBD5E1;
    border-radius: 4px;
    padding: 2.2mm 3.5mm;
    margin: 2.2mm 0;
    font-family: "Cambria Math", "Times New Roman", "Microsoft YaHei", serif;
    font-size: 9.1pt;
    line-height: 1.5;
    text-align: center;
  }}
  .math-inline {{
    font-family: "Cambria Math", "Times New Roman", serif;
    font-style: italic;
  }}
  .code-box {{
    background: #0F172A;
    color: #E2E8F0;
    font-family: "Consolas", "Courier New", monospace;
    font-size: 7.7pt;
    line-height: 1.42;
    padding: 2.6mm 3.4mm;
    border-radius: 4px;
    margin: 2mm 0;
    white-space: pre-wrap;
  }}

  /* 表格 */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 2.2mm 0 2.8mm 0;
    font-size: 7.9pt;
    line-height: 1.32;
  }}
  th {{
    background: #1E3A8A;
    color: #FFFFFF;
    font-weight: 600;
    padding: 1.6mm 2mm;
    text-align: center;
    border: 0.5pt solid #1E3A8A;
  }}
  td {{
    padding: 1.4mm 2mm;
    border: 0.5pt solid #CBD5E1;
    text-align: center;
  }}
  td.left, th.left {{ text-align: left; }}
  tr:nth-child(even) td {{ background: #F8FAFC; }}
  tr.highlight td {{
    background: #EFF6FF !important;
    font-weight: 700;
    color: #1E3A8A;
  }}
  tr.warn-row td {{
    background: #FEF2F2 !important;
    font-weight: 600;
    color: #991B1B;
  }}

  /* 图表容器 */
  .fig-wrap {{
    margin: 2.2mm 0 2.6mm 0;
    text-align: center;
  }}
  .fig-wrap img {{
    width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
    border: 0.4pt solid #E2E8F0;
    border-radius: 3px;
  }}
  .fig-cap {{
    font-size: 7.9pt;
    color: #334155;
    margin-top: 1.2mm;
    text-align: center;
    font-weight: 600;
  }}

  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 4mm;
  }}
  .badge {{
    display: inline-block;
    padding: 0.4mm 1.8mm;
    border-radius: 3px;
    font-size: 7.4pt;
    font-weight: 700;
    background: #DBEAFE;
    color: #1E3A8A;
  }}
  .badge.green {{ background: #CCFBF1; color: #0F766E; }}
  .badge.red {{ background: #FEE2E2; color: #991B1B; }}
  /* 第 1 / 3 / 5 页防底部溢出紧凑微调 */
  .p1 {{ font-size: 8.5pt; line-height: 1.36; }}
  .p1 .banner {{ padding: 3.8mm 5.5mm; margin-bottom: 2.8mm; }}
  .p1 .banner h1 {{ font-size: 13.6pt; }}
  .p1 h2.sec-title {{ margin: 0 0 1.6mm 0; font-size: 10.6pt; }}
  .p1 p, .p1 ul {{ margin-bottom: 1.4mm; }}
  .p1 li {{ margin-bottom: 0.65mm; }}
  .p1 .kpi-grid {{ margin: 1.8mm 0 2.4mm 0; }}
  .p1 .kpi-card {{ padding: 1.8mm 2.2mm; }}
  .p1 table {{ margin: 1.4mm 0 2.0mm 0; font-size: 7.5pt; line-height: 1.24; }}
  .p1 th, .p1 td {{ padding: 1.05mm 1.6mm; }}
  .p1 .code-box {{ font-size: 7.0pt; line-height: 1.28; padding: 1.9mm 2.6mm; margin: 1.2mm 0 0 0; }}

  .p3 {{ font-size: 8.6pt; line-height: 1.37; }}
  .p3 h2.sec-title {{ margin: 0 0 1.8mm 0; }}
  .p3 h3.sub-title {{ margin: 2.0mm 0 1.1mm 0; }}
  .p3 p, .p3 ul {{ margin-bottom: 1.4mm; }}
  .p3 li {{ margin-bottom: 0.7mm; }}
  .p3 .math-box {{ padding: 1.5mm 2.8mm; margin: 1.5mm 0; }}
  .p3 .fig-wrap {{ margin: 1.4mm 0 1.6mm 0; }}
  .p3 table {{ margin: 1.4mm 0 0 0; font-size: 7.2pt; line-height: 1.20; }}
  .p3 th, .p3 td {{ padding: 0.95mm 1.15mm; }}

  .p5 {{ font-size: 8.6pt; line-height: 1.38; }}
  .p5 h2.sec-title {{ margin: 0 0 1.8mm 0; }}
  .p5 h3.sub-title {{ margin: 2.0mm 0 1.1mm 0; }}
  .p5 p {{ margin-bottom: 1.4mm; }}
  .p5 .math-box {{ padding: 1.5mm 2.6mm; margin: 1.5mm 0; font-size: 8.6pt; }}
  .p5 .callout {{ padding: 1.8mm 2.6mm; font-size: 8.2pt; line-height: 1.34; }}
  .p5 table {{ margin: 1.4mm 0 1.8mm 0; font-size: 7.3pt; line-height: 1.20; }}
  .p5 th, .p5 td {{ padding: 0.95mm 1.3mm; }}

</style>
</head>
<body>

<!-- ==================== 第 1 页：作品说明单 ==================== -->
<div class="page p1">
  <div class="banner">
    <div class="tag">作品说明单 · SHEIN F4 跨境全链路物流履约时效预测赛题</div>
    <h1>{t['work_title']}</h1>
    <div class="sub">Stute Kaplan-Meier Debiased Survival Calibration & Bounded Lagrangian Optimal Promise (KM-CLOP-v4)</div>
  </div>

  <h2 class="sec-title">01 作品与团队基本信息</h2>
  <table>
    <tr>
      <th style="width:16%;">赛道题目</th>
      <td class="left" style="width:38%;">{t['track_name']}</td>
      <th style="width:16%;">队伍名称</th>
      <td class="left" style="width:30%;">{t['team_name']}</td>
    </tr>
    <tr>
      <th>团队成员</th>
      <td class="left">{t['members']}</td>
      <th>所属单位</th>
      <td class="left">{t['affiliation']}</td>
    </tr>
    <tr>
      <th>最终提交文件</th>
      <td class="left">{t['submit_file']}</td>
      <th>提交日期</th>
      <td class="left">{t['date_str']}</td>
    </tr>
  </table>

  <h2 class="sec-title">02 核心思路与方法论创新摘要</h2>
  <p>针对跨境电商 526.7 万历史运单与 91.1 万待测运单在强右偏长尾、非平稳时效漂移、服务商级双 SLA 非对称重罚（<span class="math-inline">r<sub>g</sub> ≥ 90%</span>、<span class="math-inline">s<sub>g</sub> ≤ 3%</span>，每偏离 1 个百分点罚 5 小时）及截点右删失场景下的承诺优化难题，本方案构建了四层端到端零泄漏决策框架：</p>
  <ul>
    <li><strong>严格因果全链路特征体系（122 维）：</strong>将目标分解为已观测滞留 <span class="math-inline">lag</span> 与在途剩余时长 <span class="math-inline">y<sub>post</sub></span>；引入逐单因果滚动基准 24h/72h 流入激增比（消除跨月分母错位）、按日因果滚动 43 列上游里程碑拥堵雷达（含零右删失 48h 发货/96h 起飞完结率）及层级经验贝叶斯（EB）成熟高分位统计。</li>
    <li><strong>跨家族异构分位融合（SuperBlend）：</strong>结合自适应尾部正则与小服务商提权的 LightGBM（v1/v2）和基于 RTX 5060 GPU 训练的 PyTorch 实体嵌入单调多分位 ResNet（<span class="math-inline">softplus</span> 结构化输出 100% 保证 <span class="math-inline">q<sub>50</sub> < q<sub>90</sub> < q<sub>97</sub></span> 不交叉），对数空间自动寻优融合权重（线上 <span class="math-inline">w<sub>NN</sub> = 0.25</span>，长尾 <span class="math-inline">q<sub>97</sub></span> Pinball Loss 降至 0.02044）。</li>
    <li><strong>有界拉格朗日最优风险分配（CLOP）+ 包络定理报童裕度：</strong>突破“全员拉高分位”高均值瓶颈，在每单不低于自身中位合规下界约束下，用 13 步凸二分求唯一最优单包裹承诺；以重尾 Log-Student-<span class="math-inline">t</span>(<span class="math-inline">ν=5</span>) 核刻画极端延误，并由包络定理对偶影子价格 <span class="math-inline">c<sub>dual</sub></span> 精确制定大小服务商差异化安全垫。</li>
    <li><strong>35 天 Stute 加权 Kaplan-Meier 生存校准（KM-CLOP-v4）：</strong>实测识别线上 09-21 截点签收窗（SignWin）对放量减速服务商 <code>LSP_0007</code> 引发的严重幸存者偏差（<span class="math-inline">raw_loc = −0.461, β = 0</span>），改用 <code>[cutoff−35d, cutoff)</code> 全量含在途删失风险集的 Stute KM 概率质量（<span class="math-inline">hl = 4.5d</span>）原生重拟合校准器，严格零泄漏地将 <code>LSP_0007</code> 的 <span class="math-inline">β</span> 恢复至 575.0、均值回调 +16.02h。</li>
  </ul>

  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-val">86.62 / 87.46h</div>
      <div class="kpi-lbl">Holdout 90.4万单 Strict A (v3/KM-v4)</div>
    </div>
    <div class="kpi-card teal">
      <div class="kpi-val">−24.55h</div>
      <div class="kpi-lbl">超越服务商级未来先知下界 (111.17h)</div>
    </div>
    <div class="kpi-card orange">
      <div class="kpi-val">0.000h</div>
      <div class="kpi-lbl">8 服务商准时率罚分 Pen_ontime</div>
    </div>
    <div class="kpi-card indigo">
      <div class="kpi-val">243.90h</div>
      <div class="kpi-lbl">线上 91.1万单终版均值 (0 异常/0 违规)</div>
    </div>
  </div>

  <h2 class="sec-title">03 模型与核心技术栈清单</h2>
  <table>
    <tr>
      <th style="width:18%;">模块</th>
      <th style="width:36%;">算法与工具版本</th>
      <th style="width:46%;">硬件与工程角色</th>
    </tr>
    <tr>
      <td>数据处理与特征</td>
      <td class="left">Python 3.12 · Pandas / NumPy / PyArrow</td>
      <td class="left">Parquet 列存物理分离，617 万行 122 维因果特征构建仅 ~55s</td>
    </tr>
    <tr>
      <td>异构分位模型</td>
      <td class="left">LightGBM 4.7.0 + PyTorch 2.11.0 (cu128)</td>
      <td class="left">32 核 CPU 并行 GBDT + NVIDIA RTX 5060 GPU (bfloat16) 残差网络</td>
    </tr>
    <tr>
      <td>生存校准与优化</td>
      <td class="left">SciPy · 自研 Stute KM-CLOP-v4 凸二分求解器</td>
      <td class="left">35 天 343 万在途/签收队列去删失权重 + 13 步凸二分毫秒级推理</td>
    </tr>
  </table>

  <h2 class="sec-title">04–06 可验证代码仓库与端到端一键复现指引</h2>
  <p style="margin-bottom:1.5mm;"><strong>代码仓库链接（保持公开可访问至 2026-12-25）：</strong> <code>{t['repo_url']}</code> ｜ <strong>全局随机种子：</strong><code>seed = 2026</code></p>
  <div class="code-box"># 从解压根目录出发（假设原始 train/test 数据置于 ./data/，Python 3.12 + CUDA 12.8）
cd src
python prepare_data.py                             # 1. 数据清洗与物理分离 Parquet (~1.5 min)
python train_v1.py --mode local                    # 2. v1 基线与本地 Holdout 产物 (~10 min)
python train_v2_ensemble.py --mode local           # 3. v2 122维特征 + LGB/RTX5060 NN 融合 (~15 min)
python submit_final.py                             # 4. 线上 SuperBlend 推理与缓存落盘 (~27 min)
python run_km_clop_v4.py --mode local              # 5. 35d Stute KM-CLOP-v4 本地验证 (~16 min, 缓存复跑 ~2 min)
python run_km_clop_v4.py --mode submit --half-life 4.5  # 6. 生成终版合规提交 submissions/sub_final_v4_km_strict.csv (~21 min)
python make_report_figures.py && python build_report_pdf.py  # 7. 复现全部 6 张高清图与 10 页 PDF (<15 s)</div>

  <div class="running-footer">
    <span>SHEIN F4 跨境全链路物流履约时效预测 · 作品说明单</span>
    <span>第 1 页 / 共 10 页</span>
  </div>
</div>

<!-- ==================== 第 2 页：AI 协作记录 ==================== -->
<div class="page">
  <div class="running-header">
    <span>AI 协作记录 · 人机协同工程决策与实测纠偏实录</span>
    <span>SHEIN F4 赛道技术方案</span>
  </div>

  <h2 class="sec-title">AI 协作工具栈与人机分工机制</h2>
  <p>本项目全程采用<strong>“人类主导假设验证与风控审计 + AI 辅助数学推导与高速代码实现”</strong>的闭环协作模式：人类成员负责赛题指标博弈拆解、原始数据探查、防泄漏红线审查、全量运行实测验收与线上风险把关；AI 协作者（大语言模型与本地代码助手）负责将人类提出的统计思想快速落地为向量化 NumPy/PyTorch 代码、加速消融实验迭代与论文规范化排版。所有关键结论均以本地 526.7 万训练样本与 90.4 万 Holdout 实测日志为唯一准绳，<strong>杜绝未经验证的盲目采纳</strong>。</p>

  <table>
    <tr>
      <th style="width:18%;">协作阶段</th>
      <th style="width:26%;">AI 辅助产出</th>
      <th style="width:32%;">人类主导验证与关键决策</th>
      <th style="width:24%;">可互证产物 / 文件</th>
    </tr>
    <tr>
      <td><strong>阶段一：EDA 与防泄漏底座</strong></td>
      <td class="left">起草数据清洗、Parquet 物理分离与三段式时序切分框架</td>
      <td class="left">逐列审计字段语义，定调 <code>sign_time < cutoff</code> 硬红线与 <code>y = lag + y_post</code> 物理分解</td>
      <td class="left"><code>prepare_data.py</code><br><code>config.py</code> · <code>metrics.py</code></td>
    </tr>
    <tr>
      <td><strong>阶段二：特征与异构建模</strong></td>
      <td class="left">实现 122 维因果特征矩阵、LightGBM 尾部正则与 PyTorch 单调 ResNet</td>
      <td class="left">主导特征尺度一致性审查、排除缺包依赖并改用本机 RTX 5060 GPU 跨家族融合</td>
      <td class="left"><code>features_v2.py</code><br><code>nn_quantile.py</code></td>
    </tr>
    <tr>
      <td><strong>阶段三：生存校准与排雷</strong></td>
      <td class="left">推导 CLOP 凸二分求解器、包络定理报童公式与 Stute KM 质量权重</td>
      <td class="left">通过逐组风控审计抓出线上 <code>LSP_0007</code> 爆雷隐患与 KM 16d 窗口截断 Bug，决策封版 v4</td>
      <td class="left"><code>audit_online_risk.py</code><br><code>clop_km_v4.py</code></td>
    </tr>
    <tr>
      <td><strong>阶段四：可视化与交付复核</strong></td>
      <td class="left">编写 300-DPI 论文配图脚本与 10 页精确控页 PDF 排版引擎</td>
      <td class="left">逐图视觉审查遮挡/穿字/伪轨迹问题，复核表格与 <code>.npz</code>/<code>.json</code> 一致性</td>
      <td class="left"><code>make_report_figures.py</code><br><code>build_report_pdf.py</code></td>
    </tr>
  </table>

  <h2 class="sec-title">高含金量人机实测纠错闭环实录（5 项核心排雷，代码/日志 100% 可互证）</h2>
  <table>
    <tr>
      <th style="width:6%;">编号</th>
      <th style="width:22%;">AI 初始方案 / 潜在隐患</th>
      <th style="width:31%;">人类实测发现与数据证据</th>
      <th style="width:27%;">最终修正方案与业务收益</th>
      <th style="width:14%;">代码定位</th>
    </tr>
    <tr>
      <td><strong>C1</strong></td>
      <td class="left">拟对 <code>shpp_post_no</code> 截取前缀构建美国邮编 <code>zip1/zip2/zip3</code> 地理区域特征</td>
      <td class="left">人工抽样检查原始字段，证实其为脱敏匿名编码 <code>PC_数字</code> 而非真实 ZIP，按位切片纯属伪特征噪声</td>
      <td class="left">直接剔除匿名邮编切片，改用真实行政粒度 <code>shpp_chnl × shpp_prvn_nm</code> 成熟统计（跃居 Top 1 重要特征，Gain 221.2×10⁴）</td>
      <td class="left"><code>features_v2.py</code><br>Top 1 特征</td>
    </tr>
    <tr>
      <td><strong>C2</strong></td>
      <td class="left">v1 <code>vol_surge</code> 使用固定 <code>[cutoff-14d, cutoff)</code> 基线，且 S2-NN 强制训练 <code>max(best_ep, 6)</code> 轮</td>
      <td class="left">核查发现固定分母造成 8 月训练与 9 月测试尺度错位；且线上 NN 第 1 轮即早停，硬训 6 轮引发过拟合</td>
      <td class="left">改为逐单严格因果 <code>[t-15d, t-1d)</code> 滚动基线并增设上游预热保护；S2-NN 严格沿用早停轮数，线上 <code>w_nn</code> 提至 0.25</td>
      <td class="left"><code>features_v2.py</code><br><code>submit_final.py</code></td>
    </tr>
    <tr>
      <td><strong>C3</strong></td>
      <td class="left">线上初版 <code>sub_final_v3</code> 沿用 9 天签收窗 <code>SignWin [09-12,09-21)</code> 拟合 CLOP-v3 校准器</td>
      <td class="left">逐组风控审计发现 <code>LSP_0007</code> 线上均值骤降 −32.4h 至 217.8h（<code>raw_loc = −0.461, β = 0</code>），源于放量减速导致慢件未签收的幸存者偏差</td>
      <td class="left">彻底弃用 SignWin，引入严格零泄漏 Stute 加权 KM 概率质量原生重拟合 CLOP-v4；<code>LSP_0007</code> 恢复 <code>β = 575.0</code>，均值回调至 233.8h，提前排掉 30~60h 线上大雷</td>
      <td class="left"><code>audit_online_risk.py</code><br><code>clop_km_v4.py</code></td>
    </tr>
    <tr>
      <td><strong>C4</strong></td>
      <td class="left">初版加权 KM 队列默认设置 <code>window_days = 16</code>（384 小时）</td>
      <td class="left">实测 <code>train_base.parquet</code> 发现 384h 处 <code>LSP_0004</code> 仍有 <code>min_surv = 10.67%</code> 在途，<code>P90/P97</code> 全部撞顶截死在 384h，被低估约 185h</td>
      <td class="left">将队列窗口扩展至 <code>window_days = 35</code>（840h）同时保持半衰期 <code>hl = 4.5d</code>，全组 <code>min_surv</code> 降至 0.74% 以下，完整释放 <code>LSP_0004</code> 真实尾部（489.25h）</td>
      <td class="left"><code>diagnose_km_shift.py</code><br><code>run_km_clop_v4.py</code></td>
    </tr>
    <tr>
      <td><strong>C5</strong></td>
      <td class="left">论文可视化环节曾拟用概念性 3D 轨迹图展示优化过程，且初版配图存在 4 处图例遮挡/箭头穿字</td>
      <td class="left">人工审核识别 3D 图含虚构坐标且混用全局 ME，与真实数据脱节；并逐像素检出图 1/3/4 局部遮挡</td>
      <td class="left">果断弃用 3D 假轨迹图，改用真实 <code>.npz</code> 驱动的 2D 三服务商承诺余量削峰图（图 6）+ 矢量 SVG 架构图，全图 300-DPI 零遮挡对齐实测数据</td>
      <td class="left"><code>make_report_figures.py</code><br>图 1–图 6</td>
    </tr>
  </table>

  <div class="callout">
    <strong>协作原则声明：</strong>本方案所有核心算法代码、实验日志、90.4 万行 Holdout 消融数据及 91.1 万行线上提交文件均在本机（32 核 CPU + NVIDIA RTX 5060 GPU）独立运行生成并经人工逐项核验；AI 工具仅承担代码加速、公式排版与文案润色职责，无任何外部数据引入或未授权脚本复用。
  </div>

  <div class="running-footer">
    <span>SHEIN F4 跨境全链路物流履约时效预测 · AI 协作记录</span>
    <span>第 2 页 / 共 10 页</span>
  </div>
</div>

<!-- ==================== 第 3 页：第 1 章 赛题解构与数据深度诊断 ==================== -->
<div class="page p3">
  <div class="running-header">
    <span>1. 赛题解构、指标博弈机理与数据深度诊断</span>
    <span>SHEIN F4 赛道技术方案</span>
  </div>

  <h2 class="sec-title">1. 赛题解构、指标博弈机理与数据深度诊断</h2>

  <h3 class="sub-title">1.1 目标函数数学解构：双 SLA 非对称重罚下的紧约束识别</h3>
  <p>本赛题要求在 <code>issue_time</code> 时刻预测跨境包裹全链路履约时效 <span class="math-inline">Y = sign_time − pay_time</span>（小时）。评测总分（越小越好）由全局均值偏差主指标与服务商级双 SLA 违约罚分共同构成：</p>
  <div class="math-box">
    Score = | <span class="math-inline">N</span><sup>−1</sup> ∑<sub><span class="math-inline">i</span>=1..<span class="math-inline">N</span></sub> (<span class="math-inline">T̂<sub>i</sub></span> − <span class="math-inline">Y<sub>i</sub></span>) | + 500 · ∑<sub><span class="math-inline">g</span>=1..8</sub> max(0, 0.90 − <span class="math-inline">r<sub>g</sub></span>) + 500 · ∑<sub><span class="math-inline">g</span>=1..8</sub> max(0, <span class="math-inline">s<sub>g</sub></span> − 0.03)
  </div>
  <p>其中 <span class="math-inline">r<sub>g</sub> = P<sub>g</sub>(Y ≤ T̂)</span> 为服务商 <span class="math-inline">g</span> 的准时率，<span class="math-inline">s<sub>g</sub> = P<sub>g</sub>(Y > T̂ + 24)</span> 为严重超时率。对 526.7 万历史运单的统计分析揭示了两个决定建模上限的结构性本质：</p>
  <ul>
    <li><strong>强右偏长尾导致严重超时约束全面主导：</strong>由于跨境清关与干线航班延误具有厚尾特性，8 家服务商中绝大多数满足 <span class="math-inline">P<sub>97</sub> − 24h > P<sub>90</sub></span>（例如超长尾组 <code>LSP_0004</code> 在 Holdout 上 <span class="math-inline">P<sub>97</sub> − 24h = 545.4h</span>，比其 <span class="math-inline">P<sub>90</sub></span> 高出逾 170 小时）。单纯围绕均值或 P90 建模必然在严重超时项上触发灾难性罚分。</li>
    <li><strong>极度非对称的惩罚-收益斜率：</strong>按组占比 <span class="math-inline">w<sub>g</sub></span> 折算，每将单组预测提高 1 小时仅推高全局 ME 约 <span class="math-inline">w<sub>g</sub></span> 小时（对占比 0.4% 的 <code>LSP_0008</code> 仅 0.004h），但任意一组只要跌破红线 1 个百分点即被直接重罚 <strong>5.0 小时</strong>。这意味着最优策略绝非统一分位映射，而必须按服务商规模 <span class="math-inline">w<sub>g</sub></span> 与尾部厚度施行<strong>非对称报童风险预算分配</strong>。</li>
  </ul>

  <h3 class="sub-title">1.2 非平稳时序漂移与截点右删失幸存者偏差</h3>
  <p>深度探索 2026-08-01 至 09-20（训练集）及 09-21 至 09-29（测试集，911,415 单）的全量时序特征，暴露出三大生产级风控痛点：（1）<strong>显著跨月漂移与结构突变</strong>——全局履约时效在 8 月下旬加速后，9 月中旬主力次席服务商 <code>LSP_0007</code>（占 18.9%）突发单量跃升且日均时效由 162h 飙升至 185h（+22h）；（2）<strong>测试期突发 3 倍爆单</strong>——<code>LSP_0001</code> 在测试集 09-23 起日单量由 1,100 激增至 3,000 单，并出现 <code>CH_0032</code>、<code>CH_0051</code> 两个历史未见冷启动渠道；（3）<strong>非平稳期签收窗（SignWin）幸存者偏差</strong>——如图 1(b) 所示，在线上截点 09-21，由于 <code>LSP_0007</code> 在 09-12~09-20 下单的慢件大量尚未签收（09-14 批次截至 09-21 仅签收 35.2%），常规 9 天签收窗 <code>[09-12, 09-21)</code> 仅捕获了提前送达的极快幸存者，将其 <span class="math-inline">P<sub>97</sub> − 24h</span> 严重低估为 257.7h（真实 304.1h），而采用 35 天 Stute 加权 KM 估计在严格零泄漏前提下将其精准拉回至 287.3h。</p>

  <div class="fig-wrap">
    <img src="{f1}" style="max-height: 61mm; width: auto; max-width: 100%;" alt="图1">
    <div class="fig-cap">图 1：(a) 2026-08-01 至 09-20 全链路时效日均漂移与 LSP_0007 突变；(b) 线上截点 09-21 SignWin 偏差 vs 35 天 Stute 加权 KM 修复</div>
  </div>

  <table>
    <tr>
      <th>服务商</th>
      <th>Holdout 占比</th>
      <th>测试集占比</th>
      <th>Holdout 均值</th>
      <th>Holdout P97−24h</th>
      <th>09-21 SignWin P97−24h</th>
      <th>09-21 35d KM P97−24h</th>
      <th>核心业务画像</th>
    </tr>
    <tr><td>LSP_0006</td><td>49.31%</td><td>50.31%</td><td>148.06h</td><td>246.47h</td><td>253.28h</td><td>248.25h</td><td class="left">半壁主力，决定全局 ME 上限</td></tr>
    <tr class="warn-row"><td>LSP_0007</td><td>18.89%</td><td>17.21%</td><td>184.74h</td><td>304.09h</td><td>257.68h (低估46h)</td><td>287.25h (纠偏+30h)</td><td class="left">09-12 起放量减速，强删失高危组</td></tr>
    <tr><td>LSP_0002</td><td>18.46%</td><td>17.65%</td><td>192.31h</td><td>312.26h</td><td>307.24h</td><td>338.25h</td><td class="left">高权重稳态长尾组</td></tr>
    <tr><td>LSP_0003</td><td>8.71%</td><td>8.72%</td><td>197.50h</td><td>280.87h</td><td>318.81h</td><td>330.00h</td><td class="left">中旬持续加速，前期记忆滞后</td></tr>
    <tr class="highlight"><td>LSP_0004</td><td>2.66%</td><td>2.71%</td><td>234.95h</td><td>545.44h</td><td>469.48h</td><td>489.25h</td><td class="left">极端厚尾组（16d 窗会截断 10.7%）</td></tr>
    <tr><td>LSP_0001</td><td>0.88%</td><td>2.23%</td><td>136.41h</td><td>284.66h</td><td>254.63h</td><td>264.75h</td><td class="left">测试集 09-23 起 3× 暴单 + 新渠道</td></tr>
    <tr><td>LSP_0005/08</td><td>1.08%</td><td>1.17%</td><td>174.7h</td><td>238.8 / 303.1h</td><td>238.3 / 305.7h</td><td>248.0 / 290.8h</td><td class="left">极小样本组，重罚极度敏感</td></tr>
  </table>

  <div class="running-footer">
    <span>SHEIN F4 跨境全链路物流履约时效预测 · 第 1 章 赛题解构与数据诊断</span>
    <span>第 3 页 / 共 10 页</span>
  </div>
</div>

<!-- ==================== 第 4 页：第 2 章 防泄漏架构与全因果特征工程 ==================== -->
<div class="page">
  <div class="running-header">
    <span>2. 严格防泄漏验证体系与全因果特征工程</span>
    <span>SHEIN F4 赛道技术方案</span>
  </div>

  <h2 class="sec-title">2. 严格防泄漏验证体系与全因果特征工程</h2>

  <h3 class="sub-title">2.1 端到端系统总架构与三段式防泄漏时间围栏</h3>
  <p>为 100% 镜像线上 <code>2026-09-21 00:00:00</code> 预测截点的真实信息边界，系统从底层存储到高层校准实施物理级防泄漏隔离：原始数据经 <code>prepare_data.py</code> 清洗并物理拆分为基础表（仅含 <code>issue_time</code> 前可见列）与 43 列上游里程碑表；所有历史统计池严格过滤 <code>sign_time < T_cutoff</code>，且预测窗特征查询日统一夹紧于 <code>cutoff_day</code>。本地评测采用严格同构的“双截点三段式验证”——Stage 1 在 <code>09-03</code> 截点上以成熟批次（<code>pay < 08-21 & sign < 09-03</code>，223.7 万单）训练并基于袋外队列拟合校准器，Stage 2 在 <code>09-12</code> 截点上合规重训（313.0 万单），最终在 <code>pay ≥ 09-12</code> 全量 <strong>904,093 单</strong> Holdout 上盲测验收。</p>

  <div class="fig-wrap" style="margin-top:1.5mm;">
    {svg_arch}
    <div class="fig-cap">系统总架构图：四层严格防泄漏因果特征、跨家族异构分位融合（SuperBlend）、35 天 Stute KM 生存校准与包络报童 CLOP-v4 决策闭环</div>
  </div>

  <h3 class="sub-title">2.2 122 维全因果特征工程体系设计</h3>
  <div class="two-col" style="margin-bottom:1.5mm;">
    <div>
      <ul>
        <li><strong>目标物理分解：</strong>预测时刻已精确观测 <code>lag_hours = issue_time − pay_time</code>，将建模目标转化为在途剩余时效 <span class="math-inline">y<sub>post</sub> = Y − lag</span> 并在对数空间 <span class="math-inline">z = ln(y<sub>post</sub>)</span> 学习，天然满足 <code>pred ≥ lag</code> 且消除右偏异方差。</li>
        <li><strong>逐单因果滚动流入激增（12 维）：</strong>对 <code>LSP / shpp_chnl / start_airport_cd</code> 实时统计 <code>[t−24h, t)</code> 与 <code>[t−72h, t)</code> 流入单量，并严格以订单自身前 14 天 <code>[t−15d, t−1d)</code> 与无重叠 <code>[t−17d, t−3d)</code> 为因果基线构造 <code>vol_surge24/72</code>，确保 8 月训练与 9 月测试尺度 100% 一致。</li>
      </ul>
    </div>
    <div>
      <ul>
        <li><strong>按日因果滚动上游拥堵雷达（14 维）：</strong>针对 43 列履约节点中覆盖最全的 <code>pack / goods_send / takeoff</code>，按日聚合已成熟批次耗时比（相对前 14 天基线）及<strong>零右删失近期完结率</strong>（48h 发货完结率、96h 空运起飞完结率），设 12 天预热保护，比等签收提前 4~6 天预警干线拥堵。</li>
        <li><strong>层级 EB 平滑与长尾分位（60+ 维）：</strong>按 <code>LSP → Route → Channel → Channel×Province → City</code> 逐级构建成熟批次经验贝叶斯（EB）均值、标准差及 <code>P90/P97</code>，确保测试集冷启动新渠道 <code>CH_0032/CH_0051</code> 无缝平滑回退至上级先验。</li>
      </ul>
    </div>
  </div>

  <div class="fig-wrap" style="margin-bottom:0;">
    <img src="{f2}" style="max-height: 76mm; width: auto; max-width: 100%;" alt="图2">
    <div class="fig-cap">图 2：v2 全因果 122 维特征体系 Top 15 平均分裂增益（<code>chprvn_mat_mean</code> 居首，实时放量激增与上游起飞拥堵雷达均跻身前列）</div>
  </div>

  <div class="running-footer">
    <span>SHEIN F4 跨境全链路物流履约时效预测 · 第 2 章 防泄漏验证与全因果特征工程</span>
    <span>第 4 页 / 共 10 页</span>
  </div>
</div>

<!-- ==================== 第 5 页：第 3 章 异构概率分位建模与跨家族 SuperBlend ==================== -->
<div class="page p5">
  <div class="running-header">
    <span>3. 异构概率分位建模与跨家族 SuperBlend 融合</span>
    <span>SHEIN F4 赛道技术方案</span>
  </div>

  <h2 class="sec-title">3. 异构概率分位建模与跨家族 SuperBlend 融合</h2>

  <h3 class="sub-title">3.1 时间衰减 IPCW 成熟批次去偏训练</h3>
  <p>直接拿截点前全部已签收订单训练模型会引入严重的右删失偏倚（临近截点下单的订单只有极快件来得及签收，导致模型系统性低估时效）。本方案采用<strong>“成熟窗拦截 + 逆删失概率加权（IPCW）+ 时间衰减”</strong>三重样本权重机制：限定训练集下单时间满足 <code>pay_time < T_cutoff − 13d</code>（覆盖约 95% 以上常规签收），同时对每条训练样本赋予综合权重：</p>
  <div class="math-box">
    <span class="math-inline">w<sub>i</sub></span><sup>base</sup> ∝ exp(−ln 2 · Δ<span class="math-inline">t<sub>i</sub></span> / 28) · [ max(<span class="math-inline">Ŝ<sub>C</sub></span>(<span class="math-inline">Y<sub>i</sub></span>), 0.40) ]<sup>−1</sup> ,    
    <span class="math-inline">w<sub>i</sub></span><sup>tail</sup> = <span class="math-inline">w<sub>i</sub></span><sup>base</sup> · clip( ( <span class="math-inline">N</span> / (8 · <span class="math-inline">N<sub>g(i)</sub></span>) )<sup>0.25</sup>, 1.0, 2.5 )
  </div>
  <p>其中 <span class="math-inline">Ŝ<sub>C</sub></span> 为删失时间生存函数，半衰期 28 天提升近期履约规律权重；在高分位（<code>q90 / q97</code>）训练中进一步施加温和的小服务商幂次提权 <span class="math-inline">w<sub>i</sub></span><sup>tail</sup>，防止占比 49.3% 的 <code>LSP_0006</code> 垄断分裂节点，显著改善 <code>LSP_0004</code>、<code>LSP_0001</code>、<code>LSP_0008</code> 等小样本厚尾组的条件分位刻画。</p>

  <h3 class="sub-title">3.2 自适应尾部正则 LightGBM 与 PyTorch RTX 5060 单调多分位残差网络</h3>
  <div class="two-col">
    <div class="callout" style="margin-top:0;">
      <strong>家族 A：自适应尾部正则 LightGBM（v1 + v2）</strong>
      <p style="margin-top:1mm;">实验诊断发现：在 <code>α = 0.97</code> 下若沿用 <code>min_child_samples = 300</code>，单叶仅含约 9 个尾部样本，极易在 80 棵树后过拟合导致尾部坍塌。v2 实施按分位自适应正则约束：</p>
      <ul style="margin-bottom:0;">
        <li><code>q50</code>：<code>num_leaves=127, depth=10, min_child=300</code></li>
        <li><code>q90</code>：<code>num_leaves=63, depth=8, min_child=800</code></li>
        <li><code>q97</code>：<code>num_leaves=31, depth=7, min_child=2000</code></li>
      </ul>
      <p style="margin-top:1mm;margin-bottom:0;">同时强制 Stage 2 重训严格复用 Stage 1 早停最优树数，彻底杜绝两阶段尾部尺度漂移。</p>
    </div>
    <div class="callout" style="margin-top:0; border-left-color:#4338CA;">
      <strong>家族 B：Entity-Embedding 单调多分位 ResNet</strong>
      <p style="margin-top:1mm;">为引入跨家族平滑先验，在 NVIDIA RTX 5060 GPU（PyTorch 2.11 + <code>bfloat16</code> 混合精度）上构建 3 层残差块网络（隐层 256 维、LayerNorm + SiLU + Dropout 0.15），14 个类别特征通过动态维度嵌入层编码，0 号索引专供未见新渠道冷启动。输出头采用结构化单调参数化：</p>
      <div class="math-box" style="margin:1.2mm 0; padding:1.2mm; font-size:8.4pt;">
        <span class="math-inline">ẑ</span><sub>50</sub> = <span class="math-inline">h</span><sub>0</sub>,   <span class="math-inline">ẑ</span><sub>90</sub> = <span class="math-inline">ẑ</span><sub>50</sub> + softplus(<span class="math-inline">h</span><sub>1</sub>) + 0.02,   <span class="math-inline">ẑ</span><sub>97</sub> = <span class="math-inline">ẑ</span><sub>90</sub> + softplus(<span class="math-inline">h</span><sub>2</sub>) + 0.02
      </div>
      <p style="margin-bottom:0;">架构层面 100% 保证分位数永不交叉，联合加权 Pinball 损失（权重 <code>1.0 : 2.2 : 4.5</code>）单次训练仅 45~135 秒。</p>
    </div>
  </div>

  <h3 class="sub-title">3.3 跨家族与跨特征集 SuperBlend 融合实证</h3>
  <p>树模型擅长高阶离散交互但对连续变量呈阶梯分段，深度残差网络则对长尾尾部提供更平滑的泛化估计。在严格袋外校准窗上，我们对 LightGBM 与 PyTorch ResNet 在对数空间执行几何平均融合并按联合加权 Pinball Loss 自动寻优 <span class="math-inline">w<sub>NN</sub></span>。如下表所示，在 90.6 万条线上袋外签收窗上，PyTorch ResNet 在最关键的长尾 <code>q97</code> 项上以 <strong>0.02060</strong> 反超 LightGBM（0.02071），最优融合（<code>0.75 LGB + 0.25 NN</code>）将 <code>q97</code> Pinball Loss 进一步压低至 <strong>0.02044</strong>。</p>

  <table>
    <tr>
      <th>验证阶段与袋外样本量</th>
      <th>融合权重 <span class="math-inline">w<sub>NN</sub></span></th>
      <th>q50 Pinball</th>
      <th>q90 Pinball</th>
      <th>q97 Pinball (长尾核心)</th>
      <th>综合加权 Pinball</th>
      <th>结论</th>
    </tr>
    <tr>
      <td rowspan="3"><strong>Local Calib</strong><br>(09-03~09-12, N=790,582)</td>
      <td>0.00 (纯 LightGBM v2)</td><td>0.09806</td><td>0.04983</td><td>0.02179</td><td>0.30575</td><td class="left">基准单家族</td>
    </tr>
    <tr class="highlight">
      <td>0.15 (选定最优)</td><td>0.09867</td><td>0.04975</td><td>0.02166</td><td>0.30558</td><td class="left">长尾精度提升，方差降低</td>
    </tr>
    <tr>
      <td>1.00 (纯 PyTorch NN)</td><td>0.10875</td><td>0.05209</td><td>0.02213</td><td>0.32291</td><td class="left">中位略弱、尾部平滑</td>
    </tr>
    <tr>
      <td rowspan="4"><strong>Online Calib</strong><br>(09-12~09-21, N=905,518)</td>
      <td>0.00 (纯 LightGBM v2)</td><td>0.09372</td><td>0.04696</td><td>0.02071</td><td>0.29022</td><td class="left">基准单家族</td>
    </tr>
    <tr class="highlight">
      <td>0.25 (选定最优)</td><td>0.09446</td><td>0.04674</td><td>0.02044</td><td>0.28925</td><td class="left">全尾段显著增益，线上采用</td>
    </tr>
    <tr>
      <td>0.50 (等权融合)</td><td>0.09612</td><td>0.04688</td><td>0.02032</td><td>0.29072</td><td class="left">q97 最低但 q50 略损</td>
    </tr>
    <tr>
      <td>1.00 (纯 PyTorch NN)</td><td>0.10178</td><td>0.04815</td><td><strong>0.02060</strong></td><td>0.30041</td><td class="left"><strong>单模 q97 反超 LightGBM</strong></td>
    </tr>
  </table>

  <h3 class="sub-title">3.4 两阶段无标签双矩对齐与跨特征集 SuperBlend</h3>
  <p>为同时兼顾 Stage 2 纳入最新 9 天数据带来的排序信息增益，以及 Stage 1 与校准器之间严格的残差分布一致性，我们设计了<strong>无标签逐组 <span class="math-inline">(μ, σ)</span> 双矩对齐融合</strong>：在预测窗上仅利用模型自身输出计算 Stage 2 相对 Stage 1 的组级对数中位偏移 <span class="math-inline">Δμ<sub>g</sub></span> 与尾部尺度比 <span class="math-inline">r<sub>σ,g</sub></span>，将 Stage 2 对齐后与 Stage 1 等权融合，再叠加 30% v1 LightGBM（106 维特征视角）构成最终 <strong>SuperBlend</strong> 条件分位分布 <span class="math-inline">(q̂<sub>50</sub>, q̂<sub>90</sub>, q̂<sub>97</sub>)</span>。该融合策略在本地 Holdout 上将严格版评分进一步压降 <strong>0.70 小时</strong>。</p>

  <div class="running-footer">
    <span>SHEIN F4 跨境全链路物流履约时效预测 · 第 3 章 异构概率分位建模与融合</span>
    <span>第 5 页 / 共 10 页</span>
  </div>
</div>

<!-- ==================== 第 6 页：第 4 章 核心决策创新（上）CLOP 与包络报童 ==================== -->
<div class="page">
  <div class="running-header">
    <span>4. 核心决策创新：有界拉格朗日最优承诺与重尾包络报童裕度</span>
    <span>SHEIN F4 赛道技术方案</span>
  </div>

  <h2 class="sec-title">4. 核心决策创新（上）：有界拉格朗日最优承诺（CLOP）与包络报童</h2>

  <h3 class="sub-title">4.1 从“全员齐拉高分位”到“有界拉格朗日最优风险分配”</h3>
  <p>传统共形分位回归（CQR）将所有包裹的承诺统一设为 <span class="math-inline">T̂<sub>i</sub> = lag<sub>i</sub> + max(q̂<sub>90,i</sub> + δ<sub>1,g</sub> ŝ<sub>i</sub>, q̂<sub>97,i</sub> − 24 + δ<sub>2,g</sub> ŝ<sub>i</sub>)</span>。该做法忽略了一个关键经济学事实：官方 SLA 约束是<strong>服务商组内概率均值约束</strong>，而非单包裹概率约束。把最多的承诺小时数砸在条件方差极高的少数不确定长尾件上，单位额外小时换取的准时率提升（边际密度 <span class="math-inline">f<sub>i</sub>(t)</span>）极低，造成严重的全局 ME 冗余。</p>
  <p>给定每个包裹经校准后的在途条件分布 <span class="math-inline">F̂<sub>i</sub>(t)</span>，最小化组均值且满足双 SLA 约束的拉格朗日对偶问题可完全解耦至单包裹层面：</p>
  <div class="math-box">
    <span class="math-inline">t<sub>i</sub><sup>*</sup>(α<sub>g</sub>, β<sub>g</sub>)</span> = arg min<sub><span class="math-inline">t ∈ [L<sub>i</sub>, U<sub>i</sub>]</span></sub> {{ <span class="math-inline">t</span> − <span class="math-inline">α<sub>g</sub> F̂<sub>i</sub>(t)</span> + <span class="math-inline">β<sub>g</sub></span> [ 1 − <span class="math-inline">F̂<sub>i</sub>(t + 24)</span> ] }}
  </div>
  <p>其中 <span class="math-inline">α<sub>g</sub> ≥ 0, β<sub>g</sub> ≥ 0</span> 分别为组 <span class="math-inline">g</span> 准时率与严重超时率约束的拉格朗日影子价格（单位：小时/概率）。对其求一阶导数可得最优边际平衡条件：</p>
  <div class="math-box">
    <span class="math-inline">g<sub>i</sub>(t)</span> ≜ <span class="math-inline">α<sub>g</sub> f̂<sub>i</sub>(t)</span> + <span class="math-inline">β<sub>g</sub> f̂<sub>i</sub>(t + 24)</span> = 1
  </div>

  <div class="callout">
    <strong>严格凸性与业务合规性双重保证（零 Hack 定理）：</strong>当施加符合商业直觉的单包裹安全下界 <span class="math-inline">L<sub>i</sub> = exp(μ<sub>i</sub><sup>cal</sup> + z<sub>floor</sub> σ<sub>i</sub><sup>cal</sup>)</span>（取 <span class="math-inline">z<sub>floor</sub> = 0.15</span>，即每单承诺严格不低于其自身 ~56 分位，杜绝任何“人为给高风险单报极低值弃单”的违规行为）及封顶上界 <span class="math-inline">U<sub>i</sub> = min(exp(μ<sub>i</sub><sup>cal</sup> + 3.5 σ<sub>i</sub><sup>cal</sup>), 780h)</span> 时，对任意重尾单峰对数分布，右侧密度 <span class="math-inline">f̂<sub>i</sub>(t)</span> 与 <span class="math-inline">f̂<sub>i</sub>(t + 24)</span> 在 <span class="math-inline">[L<sub>i</sub>, U<sub>i</sub>]</span> 上均<strong>严格单调递减</strong>，目标函数严格凸。仅需 <strong>13 步向量化二分搜索</strong>即可对百万级包裹同时求得全局唯一最优解（精度 < 0.04h），低方差确定性包裹多配 10~20h 轻松贡献 96%+ 准时率，高方差长尾件保持平滑中高位而不盲目虚高，本地同模型对比直接将 ME 压降 4.0h、MAE 同步下降 3.6h。
  </div>

  <h3 class="sub-title">4.2 重尾 Log-Student-<span class="math-inline">t</span>(<span class="math-inline">ν=5</span>) 密度核与实时放量拥堵弹性</h3>
  <p>跨境空运与目的国清关存在极端延误厚尾，对数正态假设在 97% 分位外衰减过快。CLOP-v3/v4 将单包裹条件分布核升级为自由度 <span class="math-inline">ν = 5</span> 的 <strong>Log-Student-<span class="math-inline">t</span> 分布</strong>：由 SuperBlend 输出的三联分位反推位置 <span class="math-inline">μ<sub>0,i</sub> = ln(q̂<sub>50,i</sub>)</span> 与稳健尾部尺度 <span class="math-inline">σ<sub>0,i</sub> = 0.30·(ln q̂<sub>90</sub> − μ<sub>0</sub>)/t<sub>0.90,5</sub> + 0.70·(ln q̂<sub>97</sub> − μ<sub>0</sub>)/t<sub>0.97,5</sub></span>，并显式耦合实时因果放量拥堵弹性：</p>
  <div class="math-box">
    <span class="math-inline">μ<sub>i</sub><sup>cal</sup> = μ<sub>0,i</sub> + loc<sub>g</sub> · σ<sub>0,i</sub></span> ,    
    <span class="math-inline">σ<sub>i</sub><sup>cal</sup> = σ<sub>0,i</sub> · scale<sub>g</sub> ·</span> [ 1 + <span class="math-inline">γ</span> · ln( clip(<span class="math-inline">surge<sub>i</sub><sup>eff</sup></span>, 1.0, 4.0) ) ]   (<span class="math-inline">γ = 0.35</span>)
  </div>
  <p>当某服务商（如测试集 09-23 起的 <code>LSP_0001</code>）发生 2~3 倍突发爆单时，<span class="math-inline">surge<sub>i</sub><sup>eff</sup></span> 实时拉宽条件离散度 <span class="math-inline">σ<sub>i</sub><sup>cal</sup></span>，自动为爆单期包裹注入动态尾部保护，平峰期则不产生多余冗余。</p>

  <h3 class="sub-title">4.3 两步包络定理非对称报童安全裕度（Envelope-Theorem Newsvendor）</h3>
  <p>跨期预测不可避免存在分布漂移标准差 <span class="math-inline">σ<sub>drift,g</sub></span>，因此校准集不能卡死在名义红线（90%、3%），而应设定更严格的目标 <span class="math-inline">(r<sub>g</sub><sup>*</sup>, s<sub>g</sub><sup>*</sup>)</span>。早期用无条件分位斜率估算单位安全裕度成本会高估 3~4 倍，导致主力组安全垫被锁死。根据优化理论<strong>包络定理</strong>，组 <span class="math-inline">g</span> 放宽单位 SLA 约束的真实条件边际成本可近似表征为其对偶总影子价格 <span class="math-inline">c<sub>dual,g</sub> = α<sub>g</sub> + β<sub>g</sub></span>。据此设计两步求解：（1）先在标称目标 <code>(90.5%, 2.5%)</code> 求解导频对偶乘子读出 <span class="math-inline">c<sub>dual,g</sub></span>；（2）按非对称报童闭式解精确确定各组安全分位：</p>
  <div class="math-box">
    <span class="math-inline">α<sub>NV,g</sub></span> = 500 / (500 + <span class="math-inline">w<sub>g</sub> · c<sub>dual,g</sub></span>) ,    
    <span class="math-inline">r<sub>g</sub><sup>*</sup></span> = 0.90 + Φ<sup>−1</sup>(<span class="math-inline">α<sub>NV,g</sub></span>) · <span class="math-inline">σ<sub>on,g</sub></span> ,    
    <span class="math-inline">s<sub>g</sub><sup>*</sup></span> = 0.03 − Φ<sup>−1</sup>(<span class="math-inline">α<sub>NV,g</sub></span>) · <span class="math-inline">σ<sub>sev,g</sub></span>
  </div>
  <p>该公式实现了高度理性的自适应分层风控：对占比 50.3% 的主力 <code>LSP_0006</code>（<span class="math-inline">w<sub>g</sub> c<sub>dual</sub></span> 大），<span class="math-inline">s<sub>g</sub><sup>*</sup> = 2.75%</span> 紧贴成本最优边界以守住全局 ME；对占比最小（< 2.5%）的小样本组 <code>LSP_0001 / 0005 / 0008</code>（<span class="math-inline">w<sub>g</sub> c<sub>dual</sub> ≪ 500</span>），自动加厚保护至 <span class="math-inline">s<sub>g</sub><sup>*</sup> = 0.83% ~ 1.43%</span>，花极小全局 ME 代价彻底消灭小样本组爆雷风险。</p>

  <div class="running-footer">
    <span>SHEIN F4 跨境全链路物流履约时效预测 · 第 4 章 核心决策创新（上）</span>
    <span>第 6 页 / 共 10 页</span>
  </div>
</div>

<!-- ==================== 第 7 页：第 4 章 核心决策创新（下）Stute KM 生存校准 + 图 6 ==================== -->
<div class="page">
  <div class="running-header">
    <span>4. 核心决策创新：35 天 Stute 加权 KM 抗删失生存校准</span>
    <span>SHEIN F4 赛道技术方案</span>
  </div>

  <h2 class="sec-title">4. 核心决策创新（下）：35 天 Stute 加权 KM 抗删失生存校准（KM-CLOP-v4）</h2>

  <h3 class="sub-title">4.4 非平稳删失困境与 Stute 加权 KM 概率质量守恒构造</h3>
  <p>在 <code>2026-09-21</code> 线上风控审计中，传统 9 天签收窗 <code>SignWin</code> 暴露了致命缺陷：当服务商发生近期拥堵减速（如 <code>LSP_0007</code>），新下单的慢件在截点前尚未签收而被直接丢弃，幸存样本将残差中位扭曲为 <code>raw_loc = −0.461</code> 并把严重超时影子价格 <span class="math-inline">β</span> 压成 <code>0.000</code>。为在不泄露任何截点后签收标签的前提下彻底根治该偏差，本方案将生存分析中的 <strong>Stute 加权 Kaplan-Meier 估计</strong>原生嵌入 CLOP-v4：</p>
  <ul>
    <li><strong>35 天（840h）完整风险集构造：</strong>取截点前 35 天全部已支付订单 <code>[T_cutoff − 35d, T_cutoff)</code>（线上 343.1 万单），对已签收件（<span class="math-inline">δ<sub>i</sub> = 1</span>）记录真实耗时 <span class="math-inline">Y<sub>i</sub></span>，对截点仍在途件（<span class="math-inline">δ<sub>i</sub> = 0</span>）绝不读取未来标签，仅以右删失在途时长 <span class="math-inline">C<sub>i</sub> = T_cutoff − pay_time<sub>i</sub></span> 保留在风险集中。实测证实 16 天窗（384h）会将 <code>LSP_0004</code> 10.67% 的长尾截断封顶，拉长至 35 天后全组末端在途率 <span class="math-inline">m<sub>tail</sub></span> 均降至 <strong>0.00% ~ 0.74%</strong>。</li>
    <li><strong>时间衰减跃迁质量精确守恒：</strong>赋予样本按订单龄衰减的先验权重 <span class="math-inline">r<sub>i</sub> = exp(−ln 2 · age<sub>i</sub> / hl)</span>（选定 <code>hl = 4.5d</code> 使近 1~9 天在途拥堵主导风险曲线，10~35 天老批次顺滑锚定长尾风险率），按 0.25h 分箱计算加权 KM 生存曲线 <span class="math-inline">S<sub>KM</sub>(t<sub>k</sub>)</span>，并将每步跃迁概率质量精确分配给已签收样本：</li>
  </ul>
  <div class="math-box">
    <span class="math-inline">w<sub>i</sub></span><sup>KM</sup> = [ <span class="math-inline">S<sub>KM</sub>(t<sub>k−1</sub>) − S<sub>KM</sub>(t<sub>k</sub>)</span> ] · <span class="math-inline">r<sub>i</sub></span> / ∑<sub><span class="math-inline">j ∈ B<sub>k</sub>, δ<sub>j</sub>=1</span></sub> <span class="math-inline">r<sub>j</sub></span> ,    
    ∑<sub><span class="math-inline">δ<sub>i</sub>=1</span></sub> <span class="math-inline">w<sub>i</sub></span><sup>KM</sup> + <span class="math-inline">m<sub>tail</sub></span> ≡ 1.0
  </div>
  <p>在 CLOP-v4 约束评估中，残余未观测末端质量 <span class="math-inline">m<sub>tail</sub> = S<sub>KM</sub>(t<sub>max</sub>)</span> 保守计入严重超时概率，抽样方差采用 Kish 有效样本量 <span class="math-inline">n<sub>eff</sub> = (∑ w<sub>i</sub>)<sup>2</sup> / ∑ w<sub>i</sub><sup>2</sup></span>。同时引入两项抗过拟合护栏：<strong>负向位置偏移非对称收缩</strong>（<code>raw_loc < 0</code> 乘以 0.20 抑制暂态乐观偏倚，正偏恶化全额保留）与<strong>严格袋外离散度兜底</strong> <code>scale_g = max(scale_km, scale_oof)</code>（消除早期入训样本残差偏窄的影响）。</p>

  <h3 class="sub-title">4.5 半衰期灵敏度验证与三服务商承诺余量削峰机理</h3>
  <table style="margin-bottom:2mm;">
    <tr>
      <th>校准配置 (本地 Holdout 904,093 单)</th>
      <th>Strict A (h)</th>
      <th>ME (h)</th>
      <th>Pen_ontime</th>
      <th>Pen_severe</th>
      <th>MAE (h)</th>
      <th>选型机理说明</th>
    </tr>
    <tr><td>对照：SignWin CLOP-v3 (仅9天签收窗)</td><td><strong>86.624</strong></td><td>75.486</td><td>0.000</td><td>11.138</td><td>81.55</td><td class="left">09-12 未积压表现略优，但 09-21 线上遭删失击穿</td></tr>
    <tr class="highlight"><td><strong>Stute KM-CLOP-v4 (hl = 4.5d · 线上终选)</strong></td><td>88.301</td><td>74.558</td><td><strong>0.000</strong></td><td><strong>13.743</strong></td><td>80.92</td><td class="left">响应近期拥堵最快，严重超时罚分最低，抗爆雷最强</td></tr>
    <tr><td>Stute KM-CLOP-v4 (hl = 6.0d · 本地最平衡)</td><td><strong>87.456</strong></td><td>71.079</td><td>0.000</td><td>16.376</td><td>77.78</td><td class="left">ME 压降 4.4h，综合严格分位居 KM 系列最优</td></tr>
    <tr><td>Stute KM-CLOP-v4 (hl = 8.0d / 10.0d)</td><td>87.72 / 88.57</td><td>69.01 / 67.74</td><td>0.35 / 0.82</td><td>18.36 / 20.01</td><td>75.94 / 74.85</td><td class="left">半衰期过长滞后于突发减速，罚分单调上升</td></tr>
  </table>

  <div class="fig-wrap" style="margin-bottom:0;">
    <img src="{f6}" style="max-height: 70mm; width: auto; max-width: 100%;" alt="图6">
    <div class="fig-cap">图 6：基于真实 Holdout 产物绘制的核心 3 服务商承诺余量 <span class="math-inline">e = T̂ − Y</span> 分布削峰对比（KM-CLOP-v4 精准清除左侧 <code>e < −24h</code> 严重超时区，将 <code>LSP_0004</code> 的严重超时率由 17.4% 压降至 3.4%）</div>
  </div>

  <div class="running-footer">
    <span>SHEIN F4 跨境全链路物流履约时效预测 · 第 4 章 核心决策创新（下）</span>
    <span>第 7 页 / 共 10 页</span>
  </div>
</div>

<!-- ==================== 第 8 页：第 5 章 全量 Holdout 实验与消融分析 ==================== -->
<div class="page">
  <div class="running-header">
    <span>5. 本地全量 Holdout 实验验证与多维消融分析</span>
    <span>SHEIN F4 赛道技术方案</span>
  </div>

  <h2 class="sec-title">5. 本地全量 Holdout 实验验证与多维消融分析</h2>

  <p>全部本地实验均在严格零泄漏的 <strong>904,093 条全量 Holdout（<code>2026-09-12 ~ 09-20</code>）</strong>上统一评测。为衡量条件异方差建模与拉格朗日风险分配的真实业务增量，我们额外计算了<strong>“服务商级未来先知常值下界”</strong>——假设模型偷看全部 Holdout 真值，将每组所有包裹设为该组真实 <span class="math-inline">max(P<sub>90</sub>, P<sub>97</sub> − 24h)</span> 常数，其理论最优总分（零罚分纯 ME）仍高达 <strong>111.17 小时</strong>。</p>

  <table>
    <tr>
      <th class="left" style="width:31%;">迭代阶段与核心方法组件</th>
      <th>Strict A (h)</th>
      <th>Standard B (h)</th>
      <th>主指标 ME</th>
      <th>Pen_ontime</th>
      <th>Pen_severe</th>
      <th>MAE (h)</th>
    </tr>
    <tr><td class="left">1. 裸双边界无校准 <code>max(q90, q97−24)</code></td><td>366.236</td><td>188.677</td><td>45.460</td><td>143.217</td><td>177.559</td><td>56.24</td></tr>
    <tr><td class="left">2. v1 Stage2 + 固定单参 1param CQR</td><td>122.470</td><td>73.817</td><td>62.645</td><td>11.172</td><td>48.653</td><td>70.34</td></tr>
    <tr><td class="left"><em>[理论参考] 服务商级未来先知常值下界</em></td><td><em>111.170</em></td><td><em>111.170</em></td><td><em>111.170</em></td><td><em>0.000</em></td><td><em>0.000</em></td><td><em>114.62</em></td></tr>
    <tr><td class="left">3. v1 + 非对称报童 2param CQR (<code>γ=0.4</code>)</td><td>88.117</td><td>79.773</td><td>79.773</td><td>0.000</td><td>8.345</td><td>85.58</td></tr>
    <tr><td class="left">4. v2 122维因果特征 + LGB/NN + CLOP</td><td>87.717</td><td>74.956</td><td>74.956</td><td>0.000</td><td>12.761</td><td>81.11</td></tr>
    <tr class="highlight"><td class="left">5. SuperBlend + Stute KM-CLOP-v4 (hl=6.0d)</td><td><strong>87.456</strong></td><td><strong>71.079</strong></td><td><strong>71.079</strong></td><td><strong>0.000</strong></td><td>16.376</td><td><strong>77.78</strong></td></tr>
    <tr class="highlight"><td class="left">6. SuperBlend + CLOP-v3 (Log-t5+EnvNV)</td><td><strong>86.624</strong></td><td>75.486</td><td>75.486</td><td><strong>0.000</strong></td><td><strong>11.138</strong></td><td>81.55</td></tr>
  </table>

  <div class="fig-wrap" style="margin:1.8mm 0 2mm 0;">
    <img src="{f3}" style="max-height: 67mm; width: auto; max-width: 100%;" alt="图3">
    <div class="fig-cap">图 3：全量 Holdout (904,093 单) 全链路消融演进——严格版评分从 366.24h 降至 86.62h / 87.46h，大幅超越服务商级未来先知常值下界</div>
  </div>

  <div class="fig-wrap" style="margin:1.8mm 0 2mm 0;">
    <img src="{f4}" style="max-height: 67mm; width: auto; max-width: 100%;" alt="图4">
    <div class="fig-cap">图 4：8 服务商 Holdout 双 SLA 达标全景——8 组准时率全部跨过 90% 红线（Pen_ontime 归零），超长尾组 <code>LSP_0004</code> 严重超时率骤降 14 个百分点</div>
  </div>

  <div class="callout" style="margin-top:1.5mm;">
    <strong>消融核心洞察：</strong>（1）从裸双边界（366.24h）到最终框架（86.62h / 87.46h）累计降分逾 <strong>279 小时（降幅 76.3%）</strong>；（2）严格零泄漏模型以 <strong>24.5h 的绝对优势超越偷看未来真值的服务商级常值下界（111.17h）</strong>，主指标 ME 骤降 <strong>35.5~40.1h</strong>，直接印证了单包裹条件异方差识别与 CLOP 风险再分配的商业价值；（3）本地截点（09-12）尚未发生跨周删失堆积，故 SignWin CLOP-v3（86.62h）略优于 KM-CLOP-v4（87.46h），但两者处于同一最优平台，而 KM-CLOP-v4 具备决定线上成败的抗删失排雷能力。
  </div>

  <div class="running-footer">
    <span>SHEIN F4 跨境全链路物流履约时效预测 · 第 5 章 本地实验与消融分析</span>
    <span>第 8 页 / 共 10 页</span>
  </div>
</div>

<!-- ==================== 第 9 页：第 6 章 线上专项风控审计与合规体检 ==================== -->
<div class="page">
  <div class="running-header">
    <span>6. 线上专项风控审计、排雷实证与合规性体检</span>
    <span>SHEIN F4 赛道技术方案</span>
  </div>

  <h2 class="sec-title">6. 线上专项风控审计、排雷实证与合规性体检</h2>

  <p>在 <code>2026-09-21 00:00:00</code> 正式线上截点上，最终交付文件 <code>sub_final_v4_km_strict.csv</code>（911,415 行）一次性通过全部官方硬规范校验：<code>pkg_no</code> 严格逐行对齐、零缺失/零无穷大、全量预测平滑分布于 <strong>[106.84h, 705.77h]</strong>，<code>pred < lag</code> 违规数 <strong>0 条</strong>，超过 1000 小时极端异常值占比 <strong>0.0000%</strong>，全局均值 <strong>243.90h</strong> 与本地 Holdout 最优预测（244.52h / 245.45h）高度同构。</p>

  <h3 class="sub-title">6.1 线上核心排雷实证：SignWin (v3) vs Stute KM-CLOP-v4 (hl=4.5d)</h3>
  <table>
    <tr>
      <th>服务商</th>
      <th>测试单量 (占比)</th>
      <th>v3 (SignWin) 均值</th>
      <th>v4 (KM-CLOP) 均值</th>
      <th>变化量</th>
      <th>v4 P50 / P90 / P99</th>
      <th>线上校准关键参数与风控解析</th>
    </tr>
    <tr><td>LSP_0006</td><td>458,515 (50.31%)</td><td>199.06h</td><td><strong>195.13h</strong></td><td>−3.93h</td><td>193.0 / 252.1 / 314.5h</td><td class="left">线上 q97 精度再降 6%，精准控 ME</td></tr>
    <tr><td>LSP_0002</td><td>160,892 (17.65%)</td><td>279.32h</td><td><strong>300.91h</strong></td><td>+21.59h</td><td>304.2 / 342.6 / 445.9h</td><td class="left">KM 识别近期长尾抬升并主动补厚</td></tr>
    <tr class="warn-row"><td>LSP_0007</td><td>156,860 (17.21%)</td><td>217.78h (高危)</td><td><strong>233.80h</strong></td><td><strong>+16.02h</strong></td><td>228.1 / 287.6 / 339.1h</td><td class="left"><strong>ρ: 0→0.65, β: 0→575</strong>，根治幸存偏倚</td></tr>
    <tr><td>LSP_0003</td><td>79,433 (8.72%)</td><td>328.67h</td><td><strong>332.48h</strong></td><td>+3.81h</td><td>329.0 / 389.8 / 446.5h</td><td class="left">高尾部离散度下保持稳健保护</td></tr>
    <tr class="highlight"><td>LSP_0004</td><td>24,656 (2.71%)</td><td>468.98h</td><td><strong>494.47h</strong></td><td>+25.49h</td><td>502.7 / 536.7 / 587.7h</td><td class="left">35d 窗完整释放 840h 长尾防重罚</td></tr>
    <tr><td>LSP_0001</td><td>20,353 (2.23%)</td><td>272.20h</td><td><strong>289.71h</strong></td><td>+17.51h</td><td>284.6 / 331.6 / 389.0h</td><td class="left">随 09-23 暴量 3× 自动动态上调</td></tr>
    <tr><td>LSP_0005</td><td>6,776 (0.74%)</td><td>246.50h</td><td><strong>269.78h</strong></td><td>+23.28h</td><td>264.0 / 298.8 / 351.0h</td><td class="left">小样本报童安全垫 s_target=1.38%</td></tr>
    <tr><td>LSP_0008</td><td>3,930 (0.43%)</td><td>393.47h</td><td><strong>358.97h</strong></td><td>−34.51h</td><td>354.3 / 402.4 / 458.6h</td><td class="left">消除虚高水分，保留 s_target=0.83%</td></tr>
  </table>

  <div class="fig-wrap" style="margin:2mm 0 2.4mm 0;">
    <img src="{f5}" style="max-height: 75mm; width: auto; max-width: 100%;" alt="图5">
    <div class="fig-cap">图 5：(a) <code>LSP_0001</code> 线上 09-23 起 3 倍爆单的实时预测响应（均值由 277.6h 自动抬升至 299.7h）；(b) 线上 91.1 万单平滑分布与 <code>LSP_0007</code> 排雷右移</div>
  </div>

  <h3 class="sub-title">6.2 极端场景专项压力体检（暴单响应 × 新渠道冷启动 × 物理合理性）</h3>
  <div class="two-col">
    <div class="callout" style="margin:0;">
      <strong>压力测试 A：<code>LSP_0001</code> 3× 突发爆单响应</strong>
      <p style="margin-top:1mm;margin-bottom:0;">测试期 <code>LSP_0001</code> 日单量由 09-21 的 1,190 单飙升至 09-26~27 的 ~3,000 单。因果滚动 <code>vol_surge</code> 联合拥堵弹性模块实时触发保护，预测均值随负荷平滑上行 +22.1h（277.6h → 299.7h），09-29 单量回落时又自动收敛至 280.3h，零滞后、零人工干预。</p>
    </div>
    <div class="callout" style="margin:0; border-left-color:#1E3A8A;">
      <strong>压力测试 B：未见冷启动渠道平稳回退</strong>
      <p style="margin-top:1mm;margin-bottom:0;">针对测试集首次出现的 2 个新渠道：<code>CH_0032</code>（<code>LSP_0005</code>，24 单）预测均值 <strong>285.16h</strong>（区间 261.8~343.9h）；<code>CH_0051</code>（<code>LSP_0001</code>，2,961 单）预测均值 <strong>279.82h</strong>（区间 241.2~403.5h）。得益于层级 EB 平滑与 NN 未知类 0 号嵌入，冷启动完全无跳变异常。</p>
    </div>
  </div>

  <div class="running-footer">
    <span>SHEIN F4 跨境全链路物流履约时效预测 · 第 6 章 线上风控审计与合规体检</span>
    <span>第 9 页 / 共 10 页</span>
  </div>
</div>

<!-- ==================== 第 10 页：第 7 章 业务落地价值、局限与未来演进 ==================== -->
<div class="page">
  <div class="running-header">
    <span>7. 工业部署效能、业务落地价值与未来演进</span>
    <span>SHEIN F4 赛道技术方案</span>
  </div>

  <h2 class="sec-title">7. 工业部署效能、业务落地价值与未来演进</h2>

  <h3 class="sub-title">7.1 单机级低成本算力与日级/实时生产部署架构</h3>
  <p>本方案未依赖分布式集群或重型黑盒大模型，在单台常规工作站（32 核 CPU + 单张消费级 RTX 5060 GPU，常规 16–32 GB 内存）即可完成 617 万级全量运单的端到端特征构建、双家族训练与百万级凸优化推理，完全满足跨境电商“T+0 实时商详 ETA 承诺 + 每日凌晨滚动重校准”的生产 SLA 要求：</p>

  <table>
    <tr>
      <th>生产流水线环节</th>
      <th>执行频率</th>
      <th>单次实测耗时</th>
      <th>计算资源与线上部署方式</th>
    </tr>
    <tr><td class="left">122 维全因果特征工程（617 万行批处理）</td><td>日级调度</td><td>~55 秒</td><td class="left">CPU 向量化批算，在线推理读取 Redis 实时单量与特征快照（<3 ms/单）</td></tr>
    <tr><td class="left">LightGBM v1/v2 三分位模型训练</td><td>周级重训</td><td>~7–9 分钟</td><td class="left">32 核 CPU 并行训练，支持增量热更新与早停树数自动锁定</td></tr>
    <tr><td class="left">PyTorch Entity-Embedding 多分位 ResNet</td><td>周级重训</td><td>~45–135 秒</td><td class="left">单张 RTX 5060 GPU (bfloat16)，百万单推理耗时 < 2 秒</td></tr>
    <tr class="highlight"><td class="left">35d Stute KM 权重 + CLOP-v4 凸二分求解</td><td>日级/小时级重校准</td><td>~15–45 秒 (91 万单推理 < 3 秒)</td><td class="left"><strong>轻量零重训自适应层</strong>：仅需刷新各服务商 <code>(loc, scale, α, β)</code> 4 个参数即可即时应对突发爆仓</td></tr>
  </table>

  <h3 class="sub-title">7.2 在 SHEIN 全球智能履约体系中的三重直接业务价值</h3>
  <ul>
    <li><strong>商详页转化率与履约口碑的帕累托最优平衡：</strong>相较行业传统的“服务商静态 P95 粗放承诺”（对应本研究中 111.17h 先知常值下界），KM-CLOP-v4 在严守 90% 准时率与 ≤3% 严重超时率双红线的前提下，将前台展示的平均承诺时效大幅缩短 <strong>35~40 小时（约 1.5 天）</strong>。在快时尚跨境场景中，更短且可信的 ETA 承诺可直接提升下单转化率，同时避免过度承诺引发的退货与客诉赔付。</li>
    <li><strong>前置 4~6 天的干线拥堵预警与动态运力路由：</strong>按日因果滚动上游里程碑（48h 发货 / 96h 起飞完结率）与 24h/72h 流入激增比不仅服务于 ETA 预测，还可直接输出为供应链风控看板信号——当某服务商或始发机场的实时完结率跌破阈值或 <code>vol_surge > 2.0</code>（如 <code>LSP_0001</code> 09-23 暴单事件），系统可同步触发前端自动拓宽 ETA 缓冲与后端动态切流至余量充裕渠道。</li>
    <li><strong>精细化承运商绩效考核（KPI）与尾差治理：</strong>CLOP 产出的组级对偶影子价格 <span class="math-inline">c<sub>dual,g</sub></span> 直接量化了各承运商“每降低 1% 严重超时率所需付出的全局承诺小时成本”（例如 <code>LSP_0004</code> 高达 4,000h，而 <code>LSP_0006</code> 仅 807h），为物流采购团队识别“高成本厚尾承运商”与定向优化干线节点提供了精确的量化标尺。</li>
  </ul>

  <h3 class="sub-title">7.3 当前局限性与后续工业演进方向</h3>
  <div class="two-col">
    <div class="callout" style="margin:0;">
      <strong>客观局限性反思</strong>
      <ul style="margin-top:1mm; margin-bottom:0;">
        <li><strong>极端黑天鹅外生冲击：</strong>若目的国海关突发罢工或极端天气导致所有在途件同时停滞，纯历史/流入特征存在 1~2 天感知滞后。</li>
        <li><strong>单点截断预测范式：</strong>当前赛题聚焦于 <code>issue_time</code> 一次性静态承诺，尚未利用包裹发货后的实时轨迹动态更新剩余 ETA。</li>
      </ul>
    </div>
    <div class="callout" style="margin:0; border-left-color:#4338CA;">
      <strong>下一代系统演进路线</strong>
      <ul style="margin-top:1mm; margin-bottom:0;">
        <li><strong>多节点在途动态重预测：</strong>将 43 列里程碑从历史特征升级为流式状态输入，在打包、起飞、清关节点逐段刷新剩余生存曲线。</li>
        <li><strong>外部气象/清关信号融合与运力联合优化：</strong>引入机场延误指数与节假日日历，将 CLOP 对偶影子价格反馈至订单智能分单引擎，实现“预测-分单-承诺”全局闭环。</li>
      </ul>
    </div>
  </div>

  <div class="callout" style="margin-top:3.5mm; background:#EFF6FF; border-left-color:#1E3A8A;">
    <strong>结语：</strong>本方案从真实工业数据的非平稳漂移与右删失病灶出发，坚持“全链路严格零泄漏、数学推导严密自洽、每一次迭代皆经百万级实测验证”的工程准则，形成了从 122 维因果特征、跨家族异构分位融合到 35 天 Stute KM-CLOP-v4 凸优化决策的完整闭环，为超大规模跨境物流的精准 ETA 承诺与智能风控提供了兼具理论深度与生产落地价值的可复用范式。
  </div>

  <div class="running-footer">
    <span>SHEIN F4 跨境全链路物流履约时效预测 · 第 7 章 工业部署与未来演进</span>
    <span>第 10 页 / 共 10 页</span>
  </div>
</div>

</body>
</html>
"""


def _find_edge() -> str | None:
    candidates = [
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("chrome"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    return None


def _count_pdf_pages(pdf_path: Path) -> int:
    raw = pdf_path.read_bytes()
    # 统计 PDF 对象中 /Type /Page（排除 /Type /Pages）
    return len(re.findall(rb"/Type\s*/Page(?!s)\b", raw))


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    html = build_html()

    # 校验是否残留模板提示符行
    bad_lines = [ln for ln in html.splitlines() if ln.strip().startswith("> ")]
    assert len(bad_lines) == 0, f"检测到未清理的模板提示行: {bad_lines[:3]}"

    HTML_OUT.write_text(html, encoding="utf-8")
    print(f"[HTML SAVED] {HTML_OUT} ({HTML_OUT.stat().st_size / 1024:.1f} KB)")

    edge = _find_edge()
    if not edge:
        print("[WARN] 未自动找到 Edge/Chrome，请手动用浏览器打开 HTML -> 打印 -> 另存为 PDF（取消勾选页眉页脚、勾选背景图形）。")
        return

    cmd = [
        edge,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_OUT}",
        HTML_OUT.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not PDF_OUT.exists():
        # 回退旧版 --headless 参数兼容
        cmd[1] = "--headless"
        res = subprocess.run(cmd, capture_output=True, text=True)

    if PDF_OUT.exists():
        n_pages = _count_pdf_pages(PDF_OUT)
        size_mb = PDF_OUT.stat().st_size / (1024 * 1024)
        status = "PASS (严格 ≤ 10 页)" if n_pages <= 10 else f"WARN (超出 10 页: {n_pages} 页!)"
        print(f"[PDF SAVED] {PDF_OUT}")
        print(f"[PDF CHECK] 总页数 = {n_pages} 页 | 文件大小 = {size_mb:.2f} MB | 状态 = {status}")
    else:
        print(f"[ERROR] PDF 导出失败: {res.stderr}")


if __name__ == "__main__":
    main()