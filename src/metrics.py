from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    EXPECTED_TEST_ROWS,
    ID_COL,
    LSP_COL,
    ONTIME_TARGET,
    PENALTY_PER_PCT_POINT,
    SEVERE_TARGET,
    SEVERE_THRESHOLD_HOURS,
)


def evaluate_predictions(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    lsp: np.ndarray | pd.Series,
    lag: np.ndarray | pd.Series | None = None,
    verbose: bool = True,
    title: str = "Evaluation Report",
) -> dict[str, Any]:
    """严格按照 2026 SHEIN F4 规则计算评分，并输出 8 个服务商的逐组明细。"""
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)
    lsp_arr = np.asarray(lsp, dtype=str)

    if not (len(y_true_arr) == len(y_pred_arr) == len(lsp_arr)):
        raise ValueError("y_true、y_pred、lsp 长度不一致。")
    if len(y_true_arr) == 0:
        raise ValueError("评估样本为空。")
    if not np.all(np.isfinite(y_pred_arr)):
        bad_cnt = int(np.sum(~np.isfinite(y_pred_arr)))
        raise ValueError(f"预测值包含 {bad_cnt} 个 NaN 或 Inf！")
    if np.any(y_pred_arr <= 0):
        bad_cnt = int(np.sum(y_pred_arr <= 0))
        raise ValueError(f"预测值包含 {bad_cnt} 个非正数，违反官方必须全为有限正数的要求！")

    mean_true = float(np.mean(y_true_arr))
    mean_pred = float(np.mean(y_pred_arr))
    me = abs(mean_pred - mean_true)
    mae = float(np.mean(np.abs(y_pred_arr - y_true_arr)))

    groups = sorted(np.unique(lsp_arr).tolist())
    n_total = len(y_true_arr)
    rows = []
    pen_ontime_total = 0.0
    pen_severe_total = 0.0

    for g in groups:
        mask = lsp_arr == g
        yg = y_true_arr[mask]
        pg = y_pred_arr[mask]
        ng = int(np.sum(mask))

        r_g = float(np.mean(yg <= pg))
        s_g = float(np.mean((yg - pg) > SEVERE_THRESHOLD_HOURS))

        pen_on_g = PENALTY_PER_PCT_POINT * max(0.0, (ONTIME_TARGET - r_g) * 100.0)
        pen_sev_g = PENALTY_PER_PCT_POINT * max(0.0, (s_g - SEVERE_TARGET) * 100.0)

        pen_ontime_total += pen_on_g
        pen_severe_total += pen_sev_g

        rows.append(
            {
                "lsp": g,
                "n": ng,
                "share_pct": 100.0 * ng / n_total,
                "mean_true": float(np.mean(yg)),
                "mean_pred": float(np.mean(pg)),
                "bias_h": float(np.mean(pg) - np.mean(yg)),
                "r_g_pct": r_g * 100.0,
                "s_g_pct": s_g * 100.0,
                "pen_on": pen_on_g,
                "pen_sev": pen_sev_g,
                "pen_sum": pen_on_g + pen_sev_g,
                "p50_pred": float(np.quantile(pg, 0.50)),
                "p99_pred": float(np.quantile(pg, 0.99)),
            }
        )

    detail_df = pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)
    standard_b = me + pen_ontime_total
    strict_a = me + pen_ontime_total + pen_severe_total

    sanity = {
        "min_pred": float(np.min(y_pred_arr)),
        "max_pred": float(np.max(y_pred_arr)),
        "pct_gt_1000h": float(np.mean(y_pred_arr > 1000.0) * 100.0),
    }
    if lag is not None:
        lag_arr = np.asarray(lag, dtype=np.float64)
        sanity["cnt_pred_lt_lag"] = int(np.sum(y_pred_arr < lag_arr))

    result = {
        "strict_A": strict_a,
        "standard_B": standard_b,
        "ME": me,
        "Pen_ontime": pen_ontime_total,
        "Pen_severe": pen_severe_total,
        "mean_true": mean_true,
        "mean_pred": mean_pred,
        "signed_bias": mean_pred - mean_true,
        "MAE": mae,
        "n_samples": n_total,
        "n_groups": len(groups),
        "sanity": sanity,
        "group_details": detail_df,
    }

    if verbose:
        print("=" * 106)
        print(f" {title} (N={n_total:,}, Groups={len(groups)})")
        print("-" * 106)
        print(
            f" Strict A   = {strict_a:8.3f} h   | "
            f"ME = {me:6.3f} h (Pred {mean_pred:6.2f} vs True {mean_true:6.2f}, Bias {mean_pred - mean_true:+6.2f}h)"
        )
        print(
            f" Standard B = {standard_b:8.3f} h   | "
            f"Pen_ontime = {pen_ontime_total:7.3f} h  |  Pen_severe = {pen_severe_total:7.3f} h  |  MAE = {mae:6.2f} h"
        )
        print(
            f" Sanity     : min={sanity['min_pred']:.2f}h, max={sanity['max_pred']:.2f}h, "
            f">1000h={sanity['pct_gt_1000h']:.4f}%"
            + (
                f", pred<lag={sanity['cnt_pred_lt_lag']}"
                if "cnt_pred_lt_lag" in sanity
                else ""
            )
        )
        print("-" * 106)
        header = (
            f"{'LSP':<10} {'N':>8} {'Share%':>6} {'TrueM':>7} {'PredM':>7} {'Bias':>7} "
            f"{'r_g%':>7} {'s_g%':>7} {'PenOn':>7} {'PenSev':>7} {'P99Pred':>8}"
        )
        print(header)
        print("-" * 106)
        for _, r in detail_df.iterrows():
            flag_on = "!" if r["r_g_pct"] < 90.0 else " "
            flag_sev = "!" if r["s_g_pct"] > 3.0 else " "
            print(
                f"{r['lsp']:<10} {int(r['n']):>8,} {r['share_pct']:>6.2f} "
                f"{r['mean_true']:>7.2f} {r['mean_pred']:>7.2f} {r['bias_h']:>+7.2f} "
                f"{r['r_g_pct']:>6.2f}{flag_on} {r['s_g_pct']:>6.2f}{flag_sev} "
                f"{r['pen_on']:>7.2f} {r['pen_sev']:>7.2f} {r['p99_pred']:>8.1f}"
            )
        print("=" * 106)

    return result


def validate_submission(
    sub_path: str | Path,
    test_base_df: pd.DataFrame,
) -> None:
    """提交前硬校验：行数、列名、ID 对齐、有限正数、各服务商预测分布。"""
    sub = pd.read_csv(sub_path)
    expected_cols = [ID_COL, "pred_hours"]
    if list(sub.columns) != expected_cols:
        raise ValueError(f"列名错误：期望 {expected_cols}，实际 {list(sub.columns)}")
    if len(sub) != EXPECTED_TEST_ROWS:
        raise ValueError(f"行数错误：期望 {EXPECTED_TEST_ROWS:,}，实际 {len(sub):,}")
    if not (sub[ID_COL].astype(str).values == test_base_df[ID_COL].astype(str).values).all():
        raise ValueError("pkg_no 顺序或取值与测试集不完全一致！")

    preds = sub["pred_hours"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(preds)):
        raise ValueError("存在 NaN 或 Inf！")
    if np.any(preds <= 0):
        raise ValueError("存在非正预测值！")

    print(f"[PASS] 提交文件校验通过：{sub_path}")
    print(
        f"  rows={len(sub):,}, mean={preds.mean():.2f}h, "
        f"min={preds.min():.2f}h, p50={np.median(preds):.2f}h, "
        f"p90={np.quantile(preds, 0.90):.2f}h, p99={np.quantile(preds, 0.99):.2f}h, max={preds.max():.2f}h"
    )

    tmp = pd.DataFrame({LSP_COL: test_base_df[LSP_COL].astype(str), "pred_hours": preds})
    grp = tmp.groupby(LSP_COL, observed=True)["pred_hours"].agg(
        n="count",
        mean="mean",
        p50="median",
        p90=lambda s: np.quantile(s, 0.90),
        p99=lambda s: np.quantile(s, 0.99),
    )
    print(grp.sort_values("n", ascending=False).to_string(float_format=lambda x: f"{x:.2f}"))


def assign_time_split(pay_time: pd.Series, calib_start: str, holdout_start: str) -> np.ndarray:
    """生成三段式时序切分标记：0=train, 1=calib, 2=holdout。"""
    t = pd.to_datetime(pay_time)
    t_calib = pd.Timestamp(calib_start)
    t_hold = pd.Timestamp(holdout_start)
    split = np.zeros(len(t), dtype=np.int8)
    split[(t >= t_calib) & (t < t_hold)] = 1
    split[t >= t_hold] = 2
    return split


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    dummy_y = rng.normal(170, 30, size=1000).clip(30, 500)
    dummy_pred = dummy_y + rng.normal(25, 10, size=1000)
    dummy_lsp = rng.choice([f"LSP_000{i}" for i in range(1, 9)], size=1000)
    evaluate_predictions(dummy_y, dummy_pred, dummy_lsp, title="Metrics Self-Check")