from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    HOLDOUT_START,
    LSP_COL,
    MODEL_DIR,
    ONLINE_CUTOFF,
    PAY_TIME_COL,
    SIGN_TIME_COL,
    TARGET_COL,
    TEST_BASE_PARQUET,
    TRAIN_BASE_PARQUET,
)


def main() -> None:
    tr = pd.read_parquet(
        TRAIN_BASE_PARQUET,
        columns=[LSP_COL, PAY_TIME_COL, SIGN_TIME_COL, TARGET_COL, "lag_hours"],
    )
    te = pd.read_parquet(
        TEST_BASE_PARQUET,
        columns=[LSP_COL, PAY_TIME_COL, "lag_hours"],
    )
    npz = np.load(MODEL_DIR / "final_online" / "test_final_v3.npz", allow_pickle=True)

    t_hold = pd.Timestamp(HOLDOUT_START)   # 2026-09-12
    t_on = pd.Timestamp(ONLINE_CUTOFF)     # 2026-09-21
    t_mat_s = pd.Timestamp("2026-08-30 00:00:00")
    t_mat_e = pd.Timestamp("2026-09-08 00:00:00")

    m_sw = (tr[SIGN_TIME_COL] >= t_hold) & (tr[SIGN_TIME_COL] < t_on)
    m_mat = (tr[PAY_TIME_COL] >= t_mat_s) & (tr[PAY_TIME_COL] < t_mat_e) & (tr[SIGN_TIME_COL] < t_on)
    m_ho = tr[PAY_TIME_COL] >= t_hold

    lsp_te = npz["lsp"].astype(str)
    lag_te = npz["lag"]
    q50_te = lag_te + npz["super_q50"]
    q90_te = lag_te + npz["super_q90"]
    q97_te = lag_te + npz["super_q97"]
    pred_te = npz["pred"]

    # 表 1: 8 服务商三窗口真值 vs 测试集裸分位与校准后预测
    print("\n=== 表 1: 8 服务商 [09-12,09-21) 签收窗 vs 近期成熟窗 vs Holdout 真值 vs 线上测试预测 ===")
    rows = []
    for g in sorted(tr[LSP_COL].dropna().unique().tolist()):
        g_sw = tr[m_sw & (tr[LSP_COL] == g)][TARGET_COL]
        g_mt = tr[m_mat & (tr[LSP_COL] == g)][TARGET_COL]
        g_ho = tr[m_ho & (tr[LSP_COL] == g)][TARGET_COL]
        mt = lsp_te == g
        rows.append(
            {
                "lsp": g,
                "sw_mean": g_sw.mean(),
                "sw_p97m24": g_sw.quantile(0.97) - 24.0,
                "mat_mean": g_mt.mean(),
                "mat_p97m24": g_mt.quantile(0.97) - 24.0,
                "ho_mean": g_ho.mean(),
                "ho_p97m24": g_ho.quantile(0.97) - 24.0,
                "te_q50": float(np.mean(q50_te[mt])),
                "te_q97m24": float(np.mean(q97_te[mt] - 24.0)),
                "te_predM": float(np.mean(pred_te[mt])),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # 表 2: 重点排查 LSP_0007 与 LSP_0006 从 09-05 到 09-29 的逐日单量、签收完结率(截至09-21)与预测走势
    tr["pay_date"] = tr[PAY_TIME_COL].dt.strftime("%Y-%m-%d")
    te["pay_date"] = te[PAY_TIME_COL].dt.strftime("%Y-%m-%d")
    te["pred_hours"] = pred_te
    te["raw_q50"] = q50_te

    for target_lsp in ("LSP_0007", "LSP_0006", "LSP_0003"):
        print(f"\n=== 表 2: {target_lsp} 逐日走势 (09-05 ~ 09-29) ===")
        sub_tr = tr[(tr[LSP_COL] == target_lsp) & (tr[PAY_TIME_COL] >= pd.Timestamp("2026-09-05"))]
        d_tr = sub_tr.groupby("pay_date").agg(
            n=(TARGET_COL, "count"),
            signed_pre21_pct=(SIGN_TIME_COL, lambda s: float((s < t_on).mean() * 100.0)),
            true_mean=(TARGET_COL, "mean"),
            true_p90=(TARGET_COL, lambda s: float(s.quantile(0.90))),
            true_p97m24=(TARGET_COL, lambda s: float(s.quantile(0.97) - 24.0)),
        )
        print("-- 训练集 (09-05 ~ 09-20) --")
        print(d_tr.to_string(float_format=lambda x: f"{x:.2f}"))

        sub_te = te[te[LSP_COL] == target_lsp]
        d_te = sub_te.groupby("pay_date").agg(
            n=("pred_hours", "count"),
            raw_q50=("raw_q50", "mean"),
            pred_mean=("pred_hours", "mean"),
            pred_p90=("pred_hours", lambda s: float(s.quantile(0.90))),
        )
        print("-- 测试集 (09-21 ~ 09-29) --")
        print(d_te.to_string(float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()