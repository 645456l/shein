from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from calibration import (
    apply_dual_sla_cqr,
    compute_recency_ipcw_weights,
    fit_dual_sla_cqr,
    print_calibrator_summary,
)
from config import (
    CALIB_START,
    HOLDOUT_START,
    ID_COL,
    LSP_COL,
    MODEL_DIR,
    ONLINE_CUTOFF,
    PAY_TIME_COL,
    SIGN_TIME_COL,
    SUB_DIR,
    TARGET_COL,
    TEST_BASE_PARQUET,
)
from features import build_feature_dataset
from metrics import evaluate_predictions, validate_submission

QUANTILES = [0.50, 0.90, 0.97]
DEFAULT_SURGE_GAMMA = 0.40
# 成熟批次硬过滤天数 (13天=312h, 覆盖全量>97%签收)，彻底消除右侧截断导致的20棵树异常早停
MATURITY_DAYS = 13


def _lgb_quantile_params(alpha: float, seed: int = 2026) -> dict:
    return {
        "objective": "quantile",
        "alpha": alpha,
        "metric": "quantile",
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 127,
        "max_depth": 10,
        "min_child_samples": 300,
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": 0.80,
        "reg_alpha": 2.0,
        "reg_lambda": 5.0,
        "max_bin": 255,
        "n_jobs": 32,
        "random_state": seed,
        "verbose": -1,
    }


def train_quantile_suite(
    X_tr: pd.DataFrame,
    y_post_tr: np.ndarray,
    w_tr: np.ndarray,
    X_val: pd.DataFrame | None,
    y_post_val: np.ndarray | None,
    cat_cols: list[str],
    num_boost_rounds: dict[float, int] | None = None,
    stage_name: str = "Stage",
) -> tuple[dict[float, lgb.Booster], dict[float, int]]:
    z_tr = np.log(np.maximum(y_post_tr, 1.0)).astype(np.float32)
    z_val = np.log(np.maximum(y_post_val, 1.0)).astype(np.float32) if y_post_val is not None else None

    models: dict[float, lgb.Booster] = {}
    best_iters: dict[float, int] = {}

    for alpha in QUANTILES:
        t0 = time.time()
        params = _lgb_quantile_params(alpha)
        dtrain = lgb.Dataset(
            X_tr, label=z_tr, weight=w_tr, categorical_feature=cat_cols, free_raw_data=True
        )

        if X_val is not None and z_val is not None:
            dval = lgb.Dataset(
                X_val, label=z_val, reference=dtrain, categorical_feature=cat_cols, free_raw_data=True
            )
            booster = lgb.train(
                params,
                dtrain,
                num_boost_round=1200,
                valid_sets=[dval],
                valid_names=["calib"],
                callbacks=[
                    lgb.early_stopping(100, verbose=False),
                    lgb.log_evaluation(100),
                ],
            )
            # 防止分布漂移导致的极端欠拟合，至少保底 200 棵树
            b_iter = max(int(booster.best_iteration or 400), 200)
        else:
            rounds = int(num_boost_rounds[alpha]) if num_boost_rounds else 500
            booster = lgb.train(
                params,
                dtrain,
                num_boost_round=rounds,
                callbacks=[lgb.log_evaluation(200)],
            )
            b_iter = rounds

        models[alpha] = booster
        best_iters[alpha] = b_iter
        print(
            f"  [{stage_name}] alpha={alpha:.2f} 完成 | best_iter={booster.best_iteration} (adopted={b_iter}) | 耗时={time.time() - t0:.1f}s"
        )
        del dtrain
        gc.collect()

    return models, best_iters


def predict_quantile_suite(
    models: dict[float, lgb.Booster],
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q50 = np.exp(models[0.50].predict(X, num_iteration=models[0.50].best_iteration))
    q90 = np.exp(models[0.90].predict(X, num_iteration=models[0.90].best_iteration))
    q97 = np.exp(models[0.97].predict(X, num_iteration=models[0.97].best_iteration))

    q90 = np.maximum(q90, q50)
    q97 = np.maximum(q97, q90)
    return q50.astype(np.float64), q90.astype(np.float64), q97.astype(np.float64)


def save_feature_importance(models: dict[float, lgb.Booster], feature_cols: list[str], out_csv: Path) -> None:
    imp_df = pd.DataFrame({"feature": feature_cols})
    for alpha, m in models.items():
        imp_df[f"gain_q{int(alpha * 100)}"] = m.feature_importance(importance_type="gain")
    imp_df["gain_avg"] = imp_df[[f"gain_q{int(a * 100)}" for a in QUANTILES]].mean(axis=1)
    imp_df = imp_df.sort_values("gain_avg", ascending=False)
    imp_df.to_csv(out_csv, index=False)
    print("\n--- Top 20 特征重要性 (按平均 Gain) ---")
    print(imp_df.head(20).to_string(index=False, float_format=lambda x: f"{x:.1f}"))


def _mature_train_masks(meta: pd.DataFrame, cutoff_ts: pd.Timestamp, is_tr_mask: pd.Series | None = None):
    """返回 (已签收成熟训练样本掩码, 成熟总体下单掩码)，消除右截断偏差。"""
    mat_pay_cut = cutoff_ts - pd.Timedelta(days=MATURITY_DAYS)
    base = pd.Series(True, index=meta.index) if is_tr_mask is None else is_tr_mask
    m_paid = base & (meta[PAY_TIME_COL] < mat_pay_cut)
    m_obs = m_paid & (meta[SIGN_TIME_COL] < cutoff_ts)
    return m_obs, m_paid


def run_local_eval() -> None:
    out_dir = MODEL_DIR / "v1_local"
    out_dir.mkdir(parents=True, exist_ok=True)

    t_cal = pd.Timestamp(CALIB_START)    # 2026-09-03
    t_hold = pd.Timestamp(HOLDOUT_START) # 2026-09-12

    # ==================== Stage 1: 独立截点 09-03 建特征并训练袋外校准模型 ====================
    meta_s1, X_s1, _, cat_cols = build_feature_dataset(
        cutoff_ts_str=CALIB_START, include_test=False
    )
    m_tr1, m_paid1 = _mature_train_masks(meta_s1, t_cal)
    m_cal_sw = (meta_s1[SIGN_TIME_COL] >= t_cal) & (meta_s1[SIGN_TIME_COL] < t_hold)
    m_hold_s1 = meta_s1[PAY_TIME_COL] >= t_hold

    print(
        f"\n[Stage 1 Split] Mature Train(pay<08-21 & sign<09-03)={int(m_tr1.sum()):,} | "
        f"Calib SignWin([09-03,09-12))={int(m_cal_sw.sum()):,}"
    )

    w_tr1 = compute_recency_ipcw_weights(
        pay_time_all_paid=meta_s1.loc[m_paid1, PAY_TIME_COL],
        pay_time_obs=meta_s1.loc[m_tr1, PAY_TIME_COL],
        y_total_obs=meta_s1.loc[m_tr1, TARGET_COL].to_numpy(dtype=np.float64),
        cutoff_ts=t_cal,
        half_life_days=28.0,
        min_surv=0.40,
    )
    models_s1, best_iters = train_quantile_suite(
        X_tr=X_s1.loc[m_tr1],
        y_post_tr=meta_s1.loc[m_tr1, "post_issue_hours"].to_numpy(dtype=np.float64),
        w_tr=w_tr1,
        X_val=X_s1.loc[m_cal_sw],
        y_post_val=meta_s1.loc[m_cal_sw, "post_issue_hours"].to_numpy(dtype=np.float64),
        cat_cols=cat_cols,
        stage_name="Stage1-Calib",
    )

    q50_cal, q90_cal, q97_cal = predict_quantile_suite(models_s1, X_s1.loc[m_cal_sw])
    y_cal = meta_s1.loc[m_cal_sw, TARGET_COL].to_numpy(dtype=np.float64)
    lag_cal = meta_s1.loc[m_cal_sw, "lag_hours"].to_numpy(dtype=np.float64)
    lsp_cal = meta_s1.loc[m_cal_sw, LSP_COL].astype(str).to_numpy()
    surge_cal = meta_s1.loc[m_cal_sw, "vol_surge24_lsp"].to_numpy(dtype=np.float64)

    hold_lsp_counts = meta_s1.loc[m_hold_s1, LSP_COL].astype(str).value_counts().to_dict()

    cal_configs = [
        ("1param_fixed", "1param_fixed", 0.0),
        ("2param_NV (no_surge)", "2param_newsvendor", 0.0),
        (f"2param_NV (surge_g={DEFAULT_SURGE_GAMMA})", "2param_newsvendor", DEFAULT_SURGE_GAMMA),
    ]
    calibrators = {
        label: fit_dual_sla_cqr(
            y_true=y_cal,
            lag=lag_cal,
            q50=q50_cal,
            q90=q90_cal,
            q97=q97_cal,
            lsp=lsp_cal,
            eval_lsp_counts=hold_lsp_counts,
            surge_24h=surge_cal,
            surge_gamma=gamma,
            mode=mode,
        )
        for label, mode, gamma in cal_configs
    }
    main_cal_label = f"2param_NV (surge_g={DEFAULT_SURGE_GAMMA})"
    print_calibrator_summary(calibrators[main_cal_label])

    # 留存 Stage 1 模型在 Holdout 上的预测用于消融对照
    q50_h_s1, q90_h_s1, q97_h_s1 = predict_quantile_suite(models_s1, X_s1.loc[m_hold_s1])

    del models_s1, X_s1, meta_s1
    gc.collect()

    # ==================== Stage 2: 独立截点 09-12 建特征并合规重训 ====================
    meta_s2, X_s2, feature_cols, cat_cols = build_feature_dataset(
        cutoff_ts_str=HOLDOUT_START, include_test=False
    )
    m_tr2, m_paid2 = _mature_train_masks(meta_s2, t_hold)
    m_hold = meta_s2[PAY_TIME_COL] >= t_hold

    print(
        f"\n[Stage 2 Split] Mature Train(pay<08-30 & sign<09-12)={int(m_tr2.sum()):,} | "
        f"Holdout(pay>=09-12)={int(m_hold.sum()):,}"
    )

    w_tr2 = compute_recency_ipcw_weights(
        pay_time_all_paid=meta_s2.loc[m_paid2, PAY_TIME_COL],
        pay_time_obs=meta_s2.loc[m_tr2, PAY_TIME_COL],
        y_total_obs=meta_s2.loc[m_tr2, TARGET_COL].to_numpy(dtype=np.float64),
        cutoff_ts=t_hold,
        half_life_days=28.0,
        min_surv=0.40,
    )
    models_s2, _ = train_quantile_suite(
        X_tr=X_s2.loc[m_tr2],
        y_post_tr=meta_s2.loc[m_tr2, "post_issue_hours"].to_numpy(dtype=np.float64),
        w_tr=w_tr2,
        X_val=None,
        y_post_val=None,
        cat_cols=cat_cols,
        num_boost_rounds=best_iters,
        stage_name="Stage2-Full",
    )
    save_feature_importance(models_s2, feature_cols, out_dir / "feature_importance_v1.csv")

    q50_h, q90_h, q97_h = predict_quantile_suite(models_s2, X_s2.loc[m_hold])

    y_hold = meta_s2.loc[m_hold, TARGET_COL].to_numpy(dtype=np.float64)
    lag_hold = meta_s2.loc[m_hold, "lag_hours"].to_numpy(dtype=np.float64)
    lsp_hold = meta_s2.loc[m_hold, LSP_COL].astype(str).to_numpy()
    surge_hold = meta_s2.loc[m_hold, "vol_surge24_lsp"].to_numpy(dtype=np.float64)

    ablation_rows = []

    pred_raw = lag_hold + np.maximum(q90_h, q97_h - 24.0)
    res_raw = evaluate_predictions(
        y_hold, pred_raw, lsp_hold, lag=lag_hold, verbose=True,
        title="Holdout [1/5] Raw Uncalibrated (lag + max(q90, q97-24))"
    )
    ablation_rows.append(("Raw Uncalibrated", res_raw))

    pred_s1_main = apply_dual_sla_cqr(
        lag_hold, q50_h_s1, q90_h_s1, q97_h_s1, lsp_hold, calibrators[main_cal_label], surge_24h=surge_hold
    )
    res_s1_main = evaluate_predictions(
        y_hold, pred_s1_main, lsp_hold, lag=lag_hold, verbose=False,
        title=f"Holdout [2/5] Stage1(no refit) + {main_cal_label}"
    )
    ablation_rows.append((f"Stage1(no refit) + {main_cal_label}", res_s1_main))

    for idx, (label, _, _) in enumerate(cal_configs, start=3):
        pred_m = apply_dual_sla_cqr(
            lag_hold, q50_h, q90_h, q97_h, lsp_hold, calibrators[label], surge_24h=surge_hold
        )
        res_m = evaluate_predictions(
            y_hold, pred_m, lsp_hold, lag=lag_hold, verbose=(label == main_cal_label),
            title=f"Holdout [{idx}/5] Stage2(Refit) + {label}"
        )
        ablation_rows.append((f"Stage2(Refit) + {label}", res_m))

    print("\n================ Holdout 消融总表 (v1 Local) ================")
    summary = pd.DataFrame(
        [
            {
                "variant": name,
                "Strict_A": r["strict_A"],
                "Standard_B": r["standard_B"],
                "ME": r["ME"],
                "Pen_ontime": r["Pen_ontime"],
                "Pen_severe": r["Pen_severe"],
                "MAE": r["MAE"],
            }
            for name, r in ablation_rows
        ]
    )
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    np.savez_compressed(
        out_dir / "holdout_quantiles_v1.npz",
        y_true=y_hold,
        lag=lag_hold,
        lsp=lsp_hold,
        surge_24h=surge_hold,
        q50_s1=q50_h_s1,
        q90_s1=q90_h_s1,
        q97_s1=q97_h_s1,
        q50_s2=q50_h,
        q90_s2=q90_h,
        q97_s2=q97_h,
    )
    np.savez_compressed(
        out_dir / "calib_quantiles_v1.npz",
        y_true=y_cal,
        lag=lag_cal,
        lsp=lsp_cal,
        surge_24h=surge_cal,
        q50=q50_cal,
        q90=q90_cal,
        q97=q97_cal,
    )
    summary.to_csv(out_dir / "ablation_v1.csv", index=False)
    with open(out_dir / "meta_v1.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_iters": {str(k): v for k, v in best_iters.items()},
                "calibrator_main": calibrators[main_cal_label],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\n[SAVED] 本地消融结果与分位预测已保存至: {out_dir}")


def run_online_submit(sub_name: str = "sub_v1_strict.csv") -> None:
    out_dir = MODEL_DIR / "v1_online"
    out_dir.mkdir(parents=True, exist_ok=True)

    t_cal = pd.Timestamp(HOLDOUT_START)   # 2026-09-12
    t_on = pd.Timestamp(ONLINE_CUTOFF)    # 2026-09-21

    # Stage 1: 独立截点 09-12
    meta_s1, X_s1, _, cat_cols = build_feature_dataset(
        cutoff_ts_str=HOLDOUT_START, include_test=True
    )
    is_tr_s1 = meta_s1["is_test"] == 0
    is_te_s1 = meta_s1["is_test"] == 1
    m_tr1, m_paid1 = _mature_train_masks(meta_s1, t_cal, is_tr_s1)
    m_cal_sw = is_tr_s1 & (meta_s1[SIGN_TIME_COL] >= t_cal) & (meta_s1[SIGN_TIME_COL] < t_on)

    print(
        f"\n[Online S1 Split] Mature Train(pay<08-30 & sign<09-12)={int(m_tr1.sum()):,} | "
        f"Online Calib SignWin([09-12,09-21))={int(m_cal_sw.sum()):,}"
    )

    w_tr1 = compute_recency_ipcw_weights(
        pay_time_all_paid=meta_s1.loc[m_paid1, PAY_TIME_COL],
        pay_time_obs=meta_s1.loc[m_tr1, PAY_TIME_COL],
        y_total_obs=meta_s1.loc[m_tr1, TARGET_COL].to_numpy(dtype=np.float64),
        cutoff_ts=t_cal,
        half_life_days=28.0,
        min_surv=0.40,
    )
    models_s1, best_iters = train_quantile_suite(
        X_tr=X_s1.loc[m_tr1],
        y_post_tr=meta_s1.loc[m_tr1, "post_issue_hours"].to_numpy(dtype=np.float64),
        w_tr=w_tr1,
        X_val=X_s1.loc[m_cal_sw],
        y_post_val=meta_s1.loc[m_cal_sw, "post_issue_hours"].to_numpy(dtype=np.float64),
        cat_cols=cat_cols,
        stage_name="Online-S1-Calib",
    )

    q50_cal, q90_cal, q97_cal = predict_quantile_suite(models_s1, X_s1.loc[m_cal_sw])
    test_lsp_counts = meta_s1.loc[is_te_s1, LSP_COL].astype(str).value_counts().to_dict()

    calibrator = fit_dual_sla_cqr(
        y_true=meta_s1.loc[m_cal_sw, TARGET_COL].to_numpy(dtype=np.float64),
        lag=meta_s1.loc[m_cal_sw, "lag_hours"].to_numpy(dtype=np.float64),
        q50=q50_cal,
        q90=q90_cal,
        q97=q97_cal,
        lsp=meta_s1.loc[m_cal_sw, LSP_COL].astype(str).to_numpy(),
        eval_lsp_counts=test_lsp_counts,
        surge_24h=meta_s1.loc[m_cal_sw, "vol_surge24_lsp"].to_numpy(dtype=np.float64),
        surge_gamma=DEFAULT_SURGE_GAMMA,
        mode="2param_newsvendor",
    )
    print_calibrator_summary(calibrator)

    del models_s1, X_s1, meta_s1
    gc.collect()

    # Stage 2: 独立截点 09-21
    meta_s2, X_s2, _, cat_cols = build_feature_dataset(
        cutoff_ts_str=ONLINE_CUTOFF, include_test=True
    )
    is_tr_s2 = meta_s2["is_test"] == 0
    is_te_s2 = meta_s2["is_test"] == 1
    m_tr2, m_paid2 = _mature_train_masks(meta_s2, t_on, is_tr_s2)

    print(
        f"\n[Online S2 Split] Mature Train(pay<09-08 & sign<09-21)={int(m_tr2.sum()):,} | "
        f"Test={int(is_te_s2.sum()):,}"
    )

    w_tr2 = compute_recency_ipcw_weights(
        pay_time_all_paid=meta_s2.loc[m_paid2, PAY_TIME_COL],
        pay_time_obs=meta_s2.loc[m_tr2, PAY_TIME_COL],
        y_total_obs=meta_s2.loc[m_tr2, TARGET_COL].to_numpy(dtype=np.float64),
        cutoff_ts=t_on,
        half_life_days=28.0,
        min_surv=0.40,
    )
    models_s2, _ = train_quantile_suite(
        X_tr=X_s2.loc[m_tr2],
        y_post_tr=meta_s2.loc[m_tr2, "post_issue_hours"].to_numpy(dtype=np.float64),
        w_tr=w_tr2,
        X_val=None,
        y_post_val=None,
        cat_cols=cat_cols,
        num_boost_rounds=best_iters,
        stage_name="Online-S2-Full",
    )

    q50_te, q90_te, q97_te = predict_quantile_suite(models_s2, X_s2.loc[is_te_s2])
    lag_te = meta_s2.loc[is_te_s2, "lag_hours"].to_numpy(dtype=np.float64)
    lsp_te = meta_s2.loc[is_te_s2, LSP_COL].astype(str).to_numpy()
    surge_te = meta_s2.loc[is_te_s2, "vol_surge24_lsp"].to_numpy(dtype=np.float64)
    pred_te = apply_dual_sla_cqr(
        lag_te, q50_te, q90_te, q97_te, lsp_te, calibrator, surge_24h=surge_te
    )

    sub_path = SUB_DIR / sub_name
    sub_df = pd.DataFrame(
        {
            ID_COL: meta_s2.loc[is_te_s2, ID_COL].astype(str).to_numpy(),
            "pred_hours": np.round(pred_te, 4),
        }
    )
    sub_df.to_csv(sub_path, index=False)

    test_base = pd.read_parquet(TEST_BASE_PARQUET, columns=[ID_COL, LSP_COL])
    validate_submission(sub_path, test_base)

    np.savez_compressed(
        out_dir / "test_quantiles_v1.npz",
        lag=lag_te,
        lsp=lsp_te,
        surge_24h=surge_te,
        q50=q50_te,
        q90=q90_te,
        q97=q97_te,
        pred=pred_te,
    )
    print(f"[DONE] 线上合规提交文件已生成: {sub_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["local", "submit", "both"], default="local")
    parser.add_argument("--sub-name", default="sub_v1_strict.csv")
    args = parser.parse_args()

    if args.mode in ("local", "both"):
        run_local_eval()
    if args.mode in ("submit", "both"):
        run_online_submit(args.sub_name)