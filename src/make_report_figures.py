from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from config import (
    LSP_COL,
    MODEL_DIR,
    PAY_TIME_COL,
    SIGN_TIME_COL,
    TARGET_COL,
    TEST_BASE_PARQUET,
    TRAIN_BASE_PARQUET,
    WORK_DIR,
)
from metrics import evaluate_predictions

FIG_DIR = WORK_DIR / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.8

C_NAVY = "#1E3A8A"
C_BLUE = "#2563EB"
C_TEAL = "#0D9488"
C_ORANGE = "#EA580C"
C_RED = "#DC2626"
C_GOLD = "#D97706"
C_GRAY = "#64748B"
C_LIGHT = "#CBD5E1"


def _clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.32, color="#94A3B8")


def fig1_drift_and_km_diagnosis(tr: pd.DataFrame) -> None:
    """图 1：(a) 全链路时效日均漂移与 LSP_0007 突变；(b) 09-21 截点 SignWin 偏差 vs 35d Stute KM 修复。"""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.05), dpi=300)

    tr_d = tr.copy()
    tr_d["pay_day"] = tr_d[PAY_TIME_COL].dt.floor("D")
    daily_all = tr_d.groupby("pay_day")[TARGET_COL].mean()
    daily_lsp = tr_d.groupby(["pay_day", LSP_COL])[TARGET_COL].mean().unstack()

    ax = axes[0]
    ax.plot(daily_all.index, daily_all.values, color=C_NAVY, lw=2.2, label="全局均值 (526.7万单)")
    ax.plot(daily_lsp.index, daily_lsp["LSP_0006"], color=C_TEAL, lw=1.6, ls="--", label="LSP_0006 (主力49.3%)")
    ax.plot(daily_lsp.index, daily_lsp["LSP_0007"], color=C_RED, lw=2.0, label="LSP_0007 (09-12突变+22h)")
    ax.plot(daily_lsp.index, daily_lsp["LSP_0004"], color=C_GOLD, lw=1.5, ls="-.", label="LSP_0004 (超长尾组)")

    ax.axvline(pd.Timestamp("2026-09-03"), color=C_GRAY, ls=":", lw=1.2)
    ax.axvline(pd.Timestamp("2026-09-12"), color=C_RED, ls=":", lw=1.3)
    ax.text(pd.Timestamp("2026-09-03") + pd.Timedelta(hours=10), 203, "截点1\n09-03", fontsize=7.6, color=C_GRAY, va="center")
    ax.text(pd.Timestamp("2026-09-12") + pd.Timedelta(hours=10), 203, "截点2(Holdout)\n09-12", fontsize=7.6, color=C_RED, va="center")

    ax.set_title("(a) 2026-08-01 至 09-20 全链路时效日均漂移与结构突变", fontsize=10.2, fontweight="bold", pad=6)
    ax.set_ylabel("全链路履约时效均值 (小时)", fontsize=9.0)
    ax.set_ylim(120, 308)
    ax.set_yticks([120, 150, 180, 210, 240, 270, 300])
    ax.tick_params(axis="x", rotation=22, labelsize=8.0)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6, ncol=2, loc="upper center")
    _clean_ax(ax)

    ax2 = axes[1]
    lsps = ["LSP_0006", "LSP_0002", "LSP_0007", "LSP_0003", "LSP_0004", "LSP_0001", "LSP_0005", "LSP_0008"]
    sw_p97m24 = [253.28, 307.24, 257.68, 318.81, 469.48, 254.63, 238.30, 305.71]
    km_p97m24 = [248.25, 338.25, 287.25, 330.00, 489.25, 264.75, 248.00, 290.75]
    ho_p97m24 = [246.47, 312.26, 304.09, 280.88, 545.44, 284.66, 238.81, 303.07]

    x = np.arange(len(lsps))
    w = 0.27
    ax2.bar(x - w, sw_p97m24, width=w, color=C_LIGHT, edgecolor="#64748B", label="SignWin [09-12,09-21) (有幸存者偏差)")
    ax2.bar(x, km_p97m24, width=w, color=C_BLUE, label="35d Stute 加权 KM (严格零泄漏)")
    ax2.bar(x + w, ho_p97m24, width=w, color=C_ORANGE, alpha=0.88, label="09-12~09-20 完整真值 (对照基准)")

    ax2.annotate(
        "LSP_0007\nKM 拉回 +29.6h",
        xy=(2.0, 292), xytext=(1.95, 395), ha="center",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.35),
        fontsize=7.9, fontweight="bold", color=C_RED,
        bbox=dict(boxstyle="round,pad=0.24", fc="#FEF2F2", ec=C_RED, lw=0.85),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels([s.replace("LSP_", "L") for s in lsps], fontsize=8.4)
    ax2.set_ylim(0, 645)
    ax2.set_ylabel("严重超时紧约束边界 P97 − 24h (小时)", fontsize=9.0)
    ax2.set_title("(b) 线上截点 09-21：SignWin 偏差 vs Stute 加权 KM 修复", fontsize=10.2, fontweight="bold", pad=6)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=7.6, loc="upper left")
    _clean_ax(ax2)

    plt.tight_layout(w_pad=1.8)
    out = FIG_DIR / "fig1_drift_and_km_diagnosis.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out}")


def fig2_feature_importance() -> None:
    """图 2：v2 模型 Top 15 特征重要性（扁平构图，适配第 4 页与架构图同页排版）。"""
    imp = pd.read_csv(MODEL_DIR / "v2_local" / "feature_importance_v2.csv").head(15).copy()
    imp = imp.iloc[::-1].reset_index(drop=True)

    def _category(f: str) -> tuple[str, str]:
        if f.startswith("ms_"):
            return "43列上游里程碑拥堵雷达", C_RED
        if "inflow" in f or "surge" in f:
            return "实时因果流入单量激增", C_ORANGE
        if "_mat_" in f or "_sign_" in f:
            return "层级因果签收/成熟分位统计", C_NAVY
        return "订单路径与时点基础属性", C_TEAL

    labels_zh = {
        "chprvn_mat_mean": "渠道×目的州 成熟均值 (chprvn_mat_mean)",
        "shpp_chnl": "履约渠道编码 (shpp_chnl)",
        "chnl_mat_mean": "渠道成熟均值 (chnl_mat_mean)",
        "start_airport_cd": "始发机场代码 (start_airport_cd)",
        "shpp_prvn_nm": "目的州/省 (shpp_prvn_nm)",
        "city_mat_mean": "服务商×目的城市 成熟均值 (city_mat_mean)",
        "lsp_route": "服务商×干线×运输模式 (lsp_route)",
        "inflow72h_sair": "始发机场前72h流入量 (inflow72h_sair)",
        "issue_dow": "流入仓库星期效应 (issue_dow)",
        "ms_takeoff_lsp_ratio": "上游起飞耗时拥堵比 (ms_takeoff_lsp_ratio)",
        "lane_mat_mean": "起终机场航线成熟均值 (lane_mat_mean)",
        "chprvn_mat_std": "渠道×目的州 成熟标准差 (chprvn_mat_std)",
        "vol_surge72_sair": "始发机场72h单量激增比 (vol_surge72_sair)",
        "inflow72h_lsp": "服务商前72h流入量 (inflow72h_lsp)",
        "chnl_mat_p90": "渠道成熟P90长尾分位 (chnl_mat_p90)",
    }

    fig, ax = plt.subplots(figsize=(11.6, 4.15), dpi=300)
    vals = imp["gain_avg"].to_numpy() / 1e4
    cats = [_category(f) for f in imp["feature"]]
    colors = [c[1] for c in cats]
    y_pos = np.arange(len(imp))

    bars = ax.barh(y_pos, vals, color=colors, height=0.68, alpha=0.92)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([labels_zh.get(f, f) for f in imp["feature"]], fontsize=8.4)
    ax.set_xscale("log")
    ax.set_xlabel("LightGBM 三分位 (q50/q90/q97) 平均分裂增益 Gain (×10⁴，对数坐标)", fontsize=9.0)
    ax.set_title("v2 全因果特征体系 Top 15 特征重要性（按业务特征家族着色）", fontsize=10.5, fontweight="bold", pad=6)

    for bar, v in zip(bars, vals):
        ax.text(v * 1.07, bar.get_y() + bar.get_height() / 2, f"{v:,.1f}", va="center", fontsize=7.8, color="#1E293B")

    seen = {}
    for name, col in cats:
        seen[name] = col
    legend_handles = [Patch(facecolor=col, label=name) for name, col in seen.items()]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="white", fontsize=8.0)
    ax.set_xlim(1.0, vals.max() * 2.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")

    plt.tight_layout()
    out = FIG_DIR / "fig2_feature_importance.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out}")


def fig3_ablation_and_oracle(ho_y: np.ndarray, ho_lsp: np.ndarray) -> float:
    """图 3：全链路消融演进与先知理论下界对比（修复箭头穿字，精确至 87.46h）。"""
    oracle_pred = np.empty_like(ho_y)
    for g in np.unique(ho_lsp):
        m = ho_lsp == g
        yg = ho_y[m]
        oracle_pred[m] = max(float(np.quantile(yg, 0.90)), float(np.quantile(yg, 0.97) - 24.0))
    res_oracle = evaluate_predictions(ho_y, oracle_pred, ho_lsp, verbose=False)
    oracle_a = float(res_oracle["strict_A"])

    ho4 = np.load(MODEL_DIR / "v4_local" / "holdout_pred_v4.npz", allow_pickle=True)
    res_v4 = evaluate_predictions(ho_y, ho4["pred_v4"], ho_lsp, verbose=False)

    print(
        f"[Oracle Check] 服务商级先知常值下界: Strict A = {oracle_a:.3f}h | "
        f"KM-CLOP-v4 (hl=6.0d): Strict A = {res_v4['strict_A']:.3f}h "
        f"(ME={res_v4['ME']:.3f}h, PenSev={res_v4['Pen_severe']:.3f}h)"
    )

    stages = [
        "1. 裸双边界无校准\nmax(q90, q97-24)",
        "2. v1 固定边界\n1param CQR",
        "3. 服务商级未来先知\n常值下界 (理论参考)",
        "4. v1 非对称报童\n2param CQR",
        "5. v2 异构融合\nLGB+NN CLOP",
        "6. SuperBlend\nStute KM-CLOP-v4",
        "7. SuperBlend\nCLOP-v3 (本地最优)",
    ]
    me_vals = np.array([45.460, 62.645, res_oracle["ME"], 79.773, 74.956, res_v4["ME"], 75.486])
    on_vals = np.array([143.217, 11.172, res_oracle["Pen_ontime"], 0.000, 0.000, res_v4["Pen_ontime"], 0.000])
    sv_vals = np.array([177.559, 48.653, res_oracle["Pen_severe"], 8.345, 12.761, res_v4["Pen_severe"], 11.138])
    tot_vals = me_vals + on_vals + sv_vals

    fig, ax = plt.subplots(figsize=(12.2, 3.85), dpi=300)
    x = np.arange(len(stages))
    w = 0.54

    ax.bar(x, me_vals, width=w, color=C_NAVY, label="主指标 ME (全局均值绝对偏差)")
    ax.bar(x, on_vals, width=w, bottom=me_vals, color=C_GOLD, label="准时率罚分 Pen_ontime (r_g < 90%)")
    ax.bar(x, sv_vals, width=w, bottom=me_vals + on_vals, color=C_RED, alpha=0.88, label="严重超时罚分 Pen_severe (s_g > 3%)")
    ax.axhline(oracle_a, color=C_TEAL, ls="--", lw=1.45, label=f"服务商级先知常值下界 ({oracle_a:.2f}h)")

    for xi, tot in zip(x, tot_vals):
        ax.text(xi, tot + 6.5, f"{tot:.2f}h", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")

    diff_a = oracle_a - 86.624
    diff_me = res_oracle["ME"] - 75.486
    ax.annotate(
        f"超越未来先知下界\n−{diff_a:.1f}h (ME 降 {diff_me:.1f}h)",
        xy=(6.0, 120), xytext=(4.35, 228),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.5),
        fontsize=8.3, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F0FDFA", ec=C_TEAL, lw=0.9),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=8.1)
    ax.set_ylabel("严格版评分 A (小时，越低越好)", fontsize=9.0)
    ax.set_ylim(0, 415)
    ax.set_title("全量 Holdout (904,093 单，零泄漏) 消融演进与先知理论下界对比", fontsize=10.4, fontweight="bold", pad=6)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0, loc="upper right")
    _clean_ax(ax)

    plt.tight_layout()
    out = FIG_DIR / "fig3_ablation_progression.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out}")
    return oracle_a


def fig4_lsp_sla_dashboard(ho_y: np.ndarray, ho_lsp: np.ndarray, ho_lag: np.ndarray) -> None:
    """图 4：8 服务商 Holdout 双 SLA 达标全景对比（左图图例置顶空白区，无遮挡）。"""
    ho1 = np.load(MODEL_DIR / "v1_local" / "holdout_quantiles_v1.npz", allow_pickle=True)
    ho4 = np.load(MODEL_DIR / "v4_local" / "holdout_pred_v4.npz", allow_pickle=True)

    pred_raw = ho_lag + np.maximum(ho1["q90_s2"], ho1["q97_s2"] - 24.0)
    pred_v4 = ho4["pred_v4"]

    r_raw = evaluate_predictions(ho_y, pred_raw, ho_lsp, verbose=False)["group_details"].set_index("lsp")
    r_v4 = evaluate_predictions(ho_y, pred_v4, ho_lsp, verbose=False)["group_details"].set_index("lsp")

    lsps = ["LSP_0006", "LSP_0007", "LSP_0002", "LSP_0003", "LSP_0004", "LSP_0001", "LSP_0005", "LSP_0008"]
    short_lbl = [f"{g.replace('LSP_', 'L')}\n({r_v4.loc[g, 'share_pct']:.1f}%)" for g in lsps]
    x = np.arange(len(lsps))
    w = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.85), dpi=300)

    ax = axes[0]
    ax.bar(x - w / 2, [r_raw.loc[g, "r_g_pct"] for g in lsps], width=w, color=C_LIGHT, edgecolor=C_GRAY, label="裸分位无校准")
    ax.bar(x + w / 2, [r_v4.loc[g, "r_g_pct"] for g in lsps], width=w, color=C_TEAL, label="SuperBlend + KM-CLOP-v4 (全组达标)")
    ax.axhline(90.0, color=C_RED, ls="--", lw=1.45, label="官方红线 r_g ≥ 90%")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbl, fontsize=8.0)
    ax.set_ylim(72, 113)
    ax.set_yticks([75, 80, 85, 90, 95, 100])
    ax.set_ylabel("服务商准时率 r_g (%)", fontsize=9.0)
    ax.set_title("(a) 8 服务商准时率对比（Pen_ontime: 143.2h → 0.0h）", fontsize=10.0, fontweight="bold", pad=6)
    ax.legend(fontsize=7.6, loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95)
    _clean_ax(ax)

    ax2 = axes[1]
    ax2.bar(x - w / 2, [r_raw.loc[g, "s_g_pct"] for g in lsps], width=w, color=C_LIGHT, edgecolor=C_GRAY, label="裸分位无校准")
    ax2.bar(x + w / 2, [r_v4.loc[g, "s_g_pct"] for g in lsps], width=w, color=C_BLUE, label="SuperBlend + KM-CLOP-v4")
    ax2.axhline(3.0, color=C_RED, ls="--", lw=1.45, label="官方红线 s_g ≤ 3%")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_lbl, fontsize=8.0)
    ax2.set_ylim(0, 19.5)
    ax2.set_ylabel("服务商严重超时率 s_g (%)", fontsize=9.0)
    ax2.set_title("(b) 8 服务商严重超时率对比（Pen_severe: 177.6h → 16.4h）", fontsize=10.0, fontweight="bold", pad=6)
    ax2.legend(fontsize=7.8, loc="upper right", frameon=True, facecolor="white", framealpha=0.95)
    _clean_ax(ax2)

    plt.tight_layout(w_pad=1.8)
    out = FIG_DIR / "fig4_lsp_sla_dashboard.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out}")


def fig5_online_audit_and_distribution(te: pd.DataFrame) -> None:
    """图 5：(a) LSP_0001 单量 3× 暴涨实时响应；(b) 线上 91.1 万单平滑分布与 LSP_0007 排雷右移。"""
    te_v3 = np.load(MODEL_DIR / "final_online" / "test_final_v3.npz", allow_pickle=True)
    te_v4 = np.load(MODEL_DIR / "final_online" / "test_final_v4_km.npz", allow_pickle=True)
    pred_v3 = te_v3["pred"]
    pred_v4 = te_v4["pred_v4"]

    te_df = te[[LSP_COL, PAY_TIME_COL]].copy()
    te_df["pay_date"] = te_df[PAY_TIME_COL].dt.strftime("%m-%d")
    te_df["pred_v3"] = pred_v3
    te_df["pred_v4"] = pred_v4

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.05), dpi=300)

    sub1 = te_df[te_df[LSP_COL] == "LSP_0001"].groupby("pay_date").agg(
        n=("pred_v4", "count"),
        mean_v4=("pred_v4", "mean"),
        p90_v4=("pred_v4", lambda s: float(np.quantile(s, 0.90))),
    )
    ax = axes[0]
    days = sub1.index.tolist()
    x = np.arange(len(days))
    ax.bar(x, sub1["n"].values, width=0.58, color="#BFDBFE", edgecolor=C_BLUE, alpha=0.85, label="LSP_0001 日流入单量")
    ax.set_ylabel("日流入单量 (单)", fontsize=9.0, color=C_BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(days, fontsize=8.2)
    ax.set_ylim(0, 3850)

    ax_r = ax.twinx()
    ax_r.plot(x, sub1["mean_v4"].values, color=C_RED, marker="o", lw=2.1, label="v4 预测均值 (h)")
    ax_r.plot(x, sub1["p90_v4"].values, color=C_ORANGE, marker="s", ls="--", lw=1.7, label="v4 预测 P90 (h)")
    ax_r.set_ylabel("预测承诺时效 (小时)", fontsize=9.0, color=C_RED)
    ax_r.set_ylim(255, 368)
    ax_r.spines["top"].set_visible(False)

    ax.set_title("(a) 线上风控实证：LSP_0001 单量 3× 暴涨的实时拥堵响应", fontsize=10.0, fontweight="bold", pad=6)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_r.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95)
    ax.spines["top"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    ax2 = axes[1]
    bins = np.linspace(100, 620, 65)
    for g, col, lbl in [
        ("LSP_0006", C_TEAL, "LSP_0006 v4 (均值 195.1h)"),
        ("LSP_0007", C_RED, "LSP_0007 v4 KM排雷 (均值 233.8h)"),
        ("LSP_0002", C_NAVY, "LSP_0002 v4 (均值 300.9h)"),
        ("LSP_0004", C_GOLD, "LSP_0004 v4 (均值 494.5h)"),
    ]:
        vals = te_df.loc[te_df[LSP_COL] == g, "pred_v4"].to_numpy()
        hist, edges = np.histogram(vals, bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax2.plot(centers, hist * 100.0, lw=1.9, color=col, label=lbl)
        ax2.fill_between(centers, 0, hist * 100.0, color=col, alpha=0.08)

    v3_7 = te_df.loc[te_df[LSP_COL] == "LSP_0007", "pred_v3"].to_numpy()
    h3, e3 = np.histogram(v3_7, bins=bins, density=True)
    ax2.plot(0.5 * (e3[:-1] + e3[1:]), h3 * 100.0, lw=1.5, ls=":", color=C_GRAY, label="LSP_0007 v3 SignWin (旧 217.8h)")

    ax2.set_xlabel("预测全链路承诺时效 pred_hours (小时)", fontsize=9.0)
    ax2.set_ylabel("相对概率密度 (% / h)", fontsize=9.0)
    ax2.set_ylim(0, 2.02)
    ax2.set_title("(b) 线上 91.1万单服务商分布合理性与 LSP_0007 排雷右移", fontsize=10.0, fontweight="bold", pad=6)
    ax2.legend(fontsize=7.5, loc="upper right", frameon=True, facecolor="white", framealpha=0.95)
    _clean_ax(ax2)

    plt.tight_layout(w_pad=1.8)
    out = FIG_DIR / "fig5_online_audit_and_distribution.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out}")


def fig6_residual_clipping(ho_y: np.ndarray, ho_lsp: np.ndarray, ho_lag: np.ndarray) -> None:
    """图 6（真实 .npz 驱动）：核心 3 服务商承诺余量 e = T_pred - Y_true 分布削峰对比（已修复中文字体与边界翘尾）。"""
    ho1 = np.load(MODEL_DIR / "v1_local" / "holdout_quantiles_v1.npz", allow_pickle=True)
    ho4 = np.load(MODEL_DIR / "v4_local" / "holdout_pred_v4.npz", allow_pickle=True)

    err_raw = (ho_lag + np.maximum(ho1["q90_s2"], ho1["q97_s2"] - 24.0)) - ho_y
    err_v4 = ho4["pred_v4"] - ho_y

    panels = [
        ("LSP_0006", "主力组 LSP_0006 (49.3%)", (-120, 240)),
        ("LSP_0007", "突变组 LSP_0007 (18.9%)", (-130, 260)),
        ("LSP_0004", "超长尾组 LSP_0004 (2.7%)", (-220, 440)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.65), dpi=300)

    for idx, (g, title, (xmin, xmax)) in enumerate(panels):
        ax = axes[idx]
        m = ho_lsp == g
        er = err_raw[m]
        ev = err_v4[m]

        bins = np.linspace(xmin, xmax, 62)
        bin_w = float(bins[1] - bins[0])
        centers = 0.5 * (bins[:-1] + bins[1:])

        hr_cnt, _ = np.histogram(er, bins=bins)
        hv_cnt, _ = np.histogram(ev, bins=bins)
        hr = hr_cnt / (len(er) * bin_w)
        hv = hv_cnt / (len(ev) * bin_w)

        ax.axvspan(xmin, -24.0, color="#FCA5A5", alpha=0.30, label="严重超时区 (e < −24h)" if idx == 0 else None)
        ax.axvspan(-24.0, 0.0, color="#FDE68A", alpha=0.40, label="一般超时区 (−24h ≤ e < 0)" if idx == 0 else None)

        ax.plot(centers, hr * 100.0, color=C_GRAY, lw=1.6, ls="--", label="裸分位无校准" if idx == 0 else None)
        ax.fill_between(centers, 0, hr * 100.0, color=C_GRAY, alpha=0.10)

        ax.plot(centers, hv * 100.0, color=C_NAVY, lw=2.0, label="KM-CLOP-v4 校准后" if idx == 0 else None)
        ax.fill_between(centers, 0, hv * 100.0, color=C_BLUE, alpha=0.14)

        ax.axvline(-24.0, color=C_RED, ls=":", lw=1.25)
        ax.axvline(0.0, color=C_TEAL, ls="-", lw=1.2)

        r_raw_pct = float(np.mean(er >= 0.0) * 100.0)
        s_raw_pct = float(np.mean(er < -24.0) * 100.0)
        r_v4_pct = float(np.mean(ev >= 0.0) * 100.0)
        s_v4_pct = float(np.mean(ev < -24.0) * 100.0)

        ymax = max(float(hr.max()), float(hv.max())) * 100.0 * 1.26
        ax.set_ylim(0, ymax)
        ax.set_xlim(xmin, xmax)
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=6)
        ax.set_xlabel("承诺余量 e = T_pred − Y_true (小时)", fontsize=8.5)
        if idx == 0:
            ax.set_ylabel("样本概率密度 (% / h)", fontsize=8.8)

        info = (
            f"无校准：r={r_raw_pct:.1f}%，s={s_raw_pct:.1f}%\n"
            f"KM-v4 ：r={r_v4_pct:.1f}%，s={s_v4_pct:.1f}%"
        )
        ax.text(
            0.97, 0.94, info, transform=ax.transAxes, ha="right", va="top",
            fontsize=7.7, color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#CBD5E1", alpha=0.95),
        )
        _clean_ax(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05),
        ncol=4, frameon=True, facecolor="white", fontsize=8.1,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95], w_pad=1.3)
    out = FIG_DIR / "fig6_residual_clipping.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out}")


def main() -> None:
    print("[Charts] 生成 6 张无遮挡、扁平比例 300-DPI 论文终版配图...")
    tr = pd.read_parquet(TRAIN_BASE_PARQUET, columns=[LSP_COL, PAY_TIME_COL, SIGN_TIME_COL, TARGET_COL])
    te = pd.read_parquet(TEST_BASE_PARQUET, columns=[LSP_COL, PAY_TIME_COL])
    ho = np.load(MODEL_DIR / "v2_local" / "holdout_v2.npz", allow_pickle=True)

    fig1_drift_and_km_diagnosis(tr)
    fig2_feature_importance()
    fig3_ablation_and_oracle(ho["y_true"], ho["lsp"].astype(str))
    fig4_lsp_sla_dashboard(ho["y_true"], ho["lsp"].astype(str), ho["lag"])
    fig5_online_audit_and_distribution(te)
    fig6_residual_clipping(ho["y_true"], ho["lsp"].astype(str), ho["lag"])
    print(f"\n[ALL 6 CHARTS DONE] 全部配图已更新至: {FIG_DIR}")


if __name__ == "__main__":
    main()