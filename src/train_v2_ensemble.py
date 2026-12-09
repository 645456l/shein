from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from calibration import compute_recency_ipcw_weights
from clop_fast import (
    apply_clop_fast,
    compute_moment_alignment,
    fit_clop_fast,
    print_clop_summary,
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
from features_v2 import build_feature_dataset_v2
from metrics import evaluate_predictions, validate_submission
from nn_quantile import predict_nn_quantiles, train_nn_quantile_model

QUANTILES = [0.50, 0.90, 0.97]
MATURITY_DAYS = 13
DEFAULT_SURGE_GAMMA = 0.35
DEFAULT_FLOOR_Z = 0.25  # 业务安全下界 >= q60（v1 中最优且完全平滑合规）


def _lgb_quantile_params_v2(alpha: float, seed: int = 2026) -> dict:
    """按分位数自适应正则化：防止 q97 在小叶子上过拟合导致尾部坍塌。"""
    if alpha <= 0.55:
        leaves, depth, min_child, lr = 127, 10, 300, 0.04
    elif alpha <= 0.92:
        leaves, depth, min_child, lr = 63, 8, 800, 0.03
    else:
        leaves, depth, min_child, lr = 31, 7, 2000, 0.03

    return {
        "objective": "quantile",
        "alpha": alpha,
        "metric": "quantile",
        "boosting_type": "gbdt",
        "learning_rate": lr,
        "num_leaves": leaves,
        "max_depth": depth,
        "min_child_samples": min_child,
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_alpha": 2.0,
        "reg_lambda": 8.0,
        "max_bin": 255,
        "n_jobs": 32,
        "random_state": seed,
        "verbose": -1,
    }


def _build_tail_lsp_weights(base_w: np.ndarray, lsp_series: pd.Series, power: float = 0.25) -> np.ndarray:
    """对小服务商 (LSP_0004/0001/0005/0008) 温和提权，避免尾部树被 LSP_0006 独占。"""
    vc = lsp_series.astype(str).value_counts()
    n_tot = float(len(lsp_series))
    n_grp = float(len(vc))
    mult_map = {
        g: float(np.clip((n_tot / (n_grp * max(cnt, 1))) ** power, 1.0, 2.5))
        for g, cnt in vc.items()
    }
    mult = lsp_series.astype(str).map(mult_map).to_numpy(dtype=np.float32)
    w = base_w * mult
    return (w / np.mean(w)).astype(np.float32)


def train_lgb_suite_v2(
    X_tr: pd.DataFrame,
    y_post_tr: np.ndarray,
    w_base: np.ndarray,
    w_tail: np.ndarray,
    X_val: pd.DataFrame | None,
    y_post_val: np.ndarray | None,
    cat_cols: list[str],
    num_boost_rounds: dict[float, int] | None = None,
    stage_name: str = "LGB",
) -> tuple[dict[float, lgb.Booster], dict[float, int]]:
    z_tr = np.log(np.maximum(y_post_tr, 1.0)).astype(np.float32)
    z_val = np.log(np.maximum(y_post_val, 1.0)).astype(np.float32) if y_post_val is not None else None

    models: dict[float, lgb.Booster] = {}
    best_iters: dict[float, int] = {}

    for alpha in QUANTILES:
        t0 = time.time()
        params = _lgb_quantile_params_v2(alpha)
        w_use = w_base if alpha <= 0.55 else w_tail

        dtrain = lgb.Dataset(
            X_tr, label=z_tr, weight=w_use, categorical_feature=cat_cols, free_raw_data=True
        )
        if X_val is not None and z_val is not None:
            dval = lgb.Dataset(
                X_val, label=z_val, reference=dtrain, categorical_feature=cat_cols, free_raw_data=True
            )
            booster = lgb.train(
                params,
                dtrain,
                num_boost_round=1600,
                valid_sets=[dval],
                valid_names=["calib"],
                callbacks=[
                    lgb.early_stopping(100, verbose=False),
                    lgb.log_evaluation(200),
                ],
            )
            # 严格保持 Stage1 与 Stage2 树数一致，绝不强行拉高导致尾部过拟合错位
            b_iter = int(booster.best_iteration) if booster.best_iteration and booster.best_iteration > 0 else 400
        else:
            rounds = int(num_boost_rounds[alpha]) if num_boost_rounds else 400
            booster = lgb.train(
                params,
                dtrain,
                num_boost_round=rounds,
                callbacks=[lgb.log_evaluation(200)],
            )
            b_iter = rounds

        models[alpha] = booster
        best_iters[alpha] = b_iter
        print(f"  [{stage_name}] alpha={alpha:.2f} 完成 | trees={b_iter} | 耗时={time.time() - t0:.1f}s")
        del dtrain
        gc.collect()

    return models, best_iters


def predict_lgb_suite_v2(
    models: dict[float, lgb.Booster],
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    out = {}
    for a in QUANTILES:
        m = models[a]
        n_it = m.best_iteration if m.best_iteration and m.best_iteration > 0 else m.current_iteration()
        out[a] = np.exp(m.predict(X, num_iteration=n_it)).astype(np.float64)
    q50 = out[0.50]
    q90 = np.maximum(out[0.90], q50)
    q97 = np.maximum(out[0.97], q90)
    return q50, q90, q97


def _blend_log_quantiles(
    lgb_q: tuple[np.ndarray, np.ndarray, np.ndarray],
    nn_q: tuple[np.ndarray, np.ndarray, np.ndarray],
    w_nn: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """在对数空间融合 LightGBM 与 PyTorch NN（几何平均，对数分位等变且保持尾部平滑）。"""
    w_lgb = 1.0 - w_nn
    q50 = np.exp(w_lgb * np.log(np.maximum(lgb_q[0], 1.0)) + w_nn * np.log(np.maximum(nn_q[0], 1.0)))
    q90 = np.exp(w_lgb * np.log(np.maximum(lgb_q[1], 1.0)) + w_nn * np.log(np.maximum(nn_q[1], 1.0)))
    q97 = np.exp(w_lgb * np.log(np.maximum(lgb_q[2], 1.0)) + w_nn * np.log(np.maximum(nn_q[2], 1.0)))
    q90 = np.maximum(q90, q50)
    q97 = np.maximum(q97, q90)
    return q50, q90, q97


def _select_blend_weight_on_calib(
    y_post_cal: np.ndarray,
    lgb_q: tuple[np.ndarray, np.ndarray, np.ndarray],
    nn_q: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> float:
    """严格仅在 Calib 袋外集上按多头 Pinball Loss 自动选择最优融合权重 w_nn。"""
    z_true = np.log(np.maximum(y_post_cal, 1.0))
    best_w = 0.0
    best_loss = float("inf")
    print("\n--- Calib 袋外异构融合权重寻优 (LGB vs PyTorch ResNet) ---")
    for w_nn in (0.0, 0.15, 0.25, 0.35, 0.50, 1.0):
        q50, q90, q97 = _blend_log_quantiles(lgb_q, nn_q, w_nn)
        losses = []
        for q_pred, alpha in zip((q50, q90, q97), QUANTILES):
            err = z_true - np.log(np.maximum(q_pred, 1.0))
            losses.append(float(np.mean(np.maximum(alpha * err, (alpha - 1.0) * err))))
        score = 1.0 * losses[0] + 2.2 * losses[1] + 4.5 * losses[2]
        print(
            f"  w_nn={w_nn:4.2f} | weighted_pinball={score:.5f} "
            f"(q50={losses[0]:.5f}, q90={losses[1]:.5f}, q97={losses[2]:.5f})"
        )
        if score < best_loss and w_nn < 1.0:
            best_loss = score
            best_w = w_nn
    print(f"  => 选定最优融合权重: LGB={1.0 - best_w:.2f}, PyTorch_NN={best_w:.2f}")
    return best_w


def _mature_train_masks(meta: pd.DataFrame, cutoff_ts: pd.Timestamp, is_tr_mask: pd.Series | None = None):
    mat_pay_cut = cutoff_ts - pd.Timedelta(days=MATURITY_DAYS)
    base = pd.Series(True, index=meta.index) if is_tr_mask is None else is_tr_mask
    m_paid = base & (meta[PAY_TIME_COL] < mat_pay_cut)
    m_obs = m_paid & (meta[SIGN_TIME_COL] < cutoff_ts)
    return m_obs, m_paid


def _get_surge_eff(df: pd.DataFrame) -> np.ndarray:
    return (
        0.5 * df["vol_surge24_lsp"].to_numpy(dtype=np.float64)
        + 0.5 * df["vol_surge72_lsp"].to_numpy(dtype=np.float64)
    )


def save_feature_importance(models: dict[float, lgb.Booster], feature_cols: list[str], out_csv: Path) -> None:
    imp_df = pd.DataFrame({"feature": feature_cols})
    for alpha, m in models.items():
        imp_df[f"gain_q{int(alpha * 100)}"] = m.feature_importance(importance_type="gain")
    imp_df["gain_avg"] = imp_df[[f"gain_q{int(a * 100)}" for a in QUANTILES]].mean(axis=1)
    imp_df = imp_df.sort_values("gain_avg", ascending=False)
    imp_df.to_csv(out_csv, index=False)
    print("\n--- v2 Top 20 特征重要性 (按平均 Gain) ---")
    print(imp_df.head(20).to_string(index=False, float_format=lambda x: f"{x:.1f}"))


def run_local_eval() -> None:
    out_dir = MODEL_DIR / "v2_local"
    out_dir.mkdir(parents=True, exist_ok=True)

    t_cal = pd.Timestamp(CALIB_START)    # 2026-09-03
    t_hold = pd.Timestamp(HOLDOUT_START) # 2026-09-12

    # ==================== Stage 1 (cutoff=09-03) ====================
    meta_s1, X_s1, _, cat_cols = build_feature_dataset_v2(
        cutoff_ts_str=CALIB_START, include_test=False
    )
    m_tr1, m_paid1 = _mature_train_masks(meta_s1, t_cal)
    m_cal_sw = (meta_s1[SIGN_TIME_COL] >= t_cal) & (meta_s1[SIGN_TIME_COL] < t_hold)
    m_hold_s1 = meta_s1[PAY_TIME_COL] >= t_hold

    w_base1 = compute_recency_ipcw_weights(
        meta_s1.loc[m_paid1, PAY_TIME_COL],
        meta_s1.loc[m_tr1, PAY_TIME_COL],
        meta_s1.loc[m_tr1, TARGET_COL].to_numpy(dtype=np.float64),
        cutoff_ts=t_cal,
        half_life_days=28.0,
        min_surv=0.40,
    )
    w_tail1 = _build_tail_lsp_weights(w_base1, meta_s1.loc[m_tr1, LSP_COL], power=0.25)

    y_post_tr1 = meta_s1.loc[m_tr1, "post_issue_hours"].to_numpy(dtype=np.float64)
    y_post_cal = meta_s1.loc[m_cal_sw, "post_issue_hours"].to_numpy(dtype=np.float64)

    print("\n[Stage 1A] 训练 LightGBM v2 (自适应尾部正则 + 小服务商提权)...")
    lgb_s1, best_iters = train_lgb_suite_v2(
        X_s1.loc[m_tr1], y_post_tr1, w_base1, w_tail1,
        X_s1.loc[m_cal_sw], y_post_cal, cat_cols, stage_name="S1-LGB"
    )
    lgb_cal = predict_lgb_suite_v2(lgb_s1, X_s1.loc[m_cal_sw])
    lgb_ho_s1 = predict_lgb_suite_v2(lgb_s1, X_s1.loc[m_hold_s1])
    del lgb_s1
    gc.collect()

    print("\n[Stage 1B] 训练 PyTorch RTX 5060 Multi-Quantile ResNet...")
    nn_s1, best_ep = train_nn_quantile_model(
        X_s1.loc[m_tr1], y_post_tr1, w_tail1, cat_cols,
        X_val=X_s1.loc[m_cal_sw], y_post_val=y_post_cal,
        epochs=12, batch_size=8192, lr=2.0e-3, stage_name="S1-NN"
    )
    nn_cal = predict_nn_quantiles(nn_s1, X_s1.loc[m_cal_sw])
    nn_ho_s1 = predict_nn_quantiles(nn_s1, X_s1.loc[m_hold_s1])
    del nn_s1
    gc.collect()

    w_nn = _select_blend_weight_on_calib(y_post_cal, lgb_cal, nn_cal)
    ens_cal = _blend_log_quantiles(lgb_cal, nn_cal, w_nn)
    ens_ho_s1 = _blend_log_quantiles(lgb_ho_s1, nn_ho_s1, w_nn)

    y_cal = meta_s1.loc[m_cal_sw, TARGET_COL].to_numpy(dtype=np.float64)
    lag_cal = meta_s1.loc[m_cal_sw, "lag_hours"].to_numpy(dtype=np.float64)
    lsp_cal = meta_s1.loc[m_cal_sw, LSP_COL].astype(str).to_numpy()
    surge_cal = _get_surge_eff(meta_s1.loc[m_cal_sw])
    hold_counts = meta_s1.loc[m_hold_s1, LSP_COL].astype(str).value_counts().to_dict()

    # 拟合 3 组校准器（纯 LGB / 纯 NN / 异构融合）
    t_cal_fit = time.time()
    cal_lgb = fit_clop_fast(
        y_cal, lag_cal, *lgb_cal, lsp_cal, hold_counts,
        surge_eff=surge_cal, surge_gamma=DEFAULT_SURGE_GAMMA, floor_z=DEFAULT_FLOOR_Z
    )
    cal_nn = fit_clop_fast(
        y_cal, lag_cal, *nn_cal, lsp_cal, hold_counts,
        surge_eff=surge_cal, surge_gamma=DEFAULT_SURGE_GAMMA, floor_z=DEFAULT_FLOOR_Z
    )
    cal_ens = fit_clop_fast(
        y_cal, lag_cal, *ens_cal, lsp_cal, hold_counts,
        surge_eff=surge_cal, surge_gamma=DEFAULT_SURGE_GAMMA, floor_z=DEFAULT_FLOOR_Z
    )
    print(f"[CLOP Fast] 3 组全量校准拟合完成，仅耗时 {time.time() - t_cal_fit:.1f}s")
    print_clop_summary(cal_ens)

    del X_s1, meta_s1
    gc.collect()

    # ==================== Stage 2 (cutoff=09-12) ====================
    meta_s2, X_s2, feature_cols, cat_cols = build_feature_dataset_v2(
        cutoff_ts_str=HOLDOUT_START, include_test=False
    )
    m_tr2, m_paid2 = _mature_train_masks(meta_s2, t_hold)
    m_hold = meta_s2[PAY_TIME_COL] >= t_hold

    w_base2 = compute_recency_ipcw_weights(
        meta_s2.loc[m_paid2, PAY_TIME_COL],
        meta_s2.loc[m_tr2, PAY_TIME_COL],
        meta_s2.loc[m_tr2, TARGET_COL].to_numpy(dtype=np.float64),
        cutoff_ts=t_hold,
        half_life_days=28.0,
        min_surv=0.40,
    )
    w_tail2 = _build_tail_lsp_weights(w_base2, meta_s2.loc[m_tr2, LSP_COL], power=0.25)
    y_post_tr2 = meta_s2.loc[m_tr2, "post_issue_hours"].to_numpy(dtype=np.float64)

    print("\n[Stage 2A] 合规重训 LightGBM v2 (严格沿用 Stage 1 最优树数)...")
    lgb_s2, _ = train_lgb_suite_v2(
        X_s2.loc[m_tr2], y_post_tr2, w_base2, w_tail2,
        None, None, cat_cols, num_boost_rounds=best_iters, stage_name="S2-LGB"
    )
    save_feature_importance(lgb_s2, feature_cols, out_dir / "feature_importance_v2.csv")
    lgb_ho_s2 = predict_lgb_suite_v2(lgb_s2, X_s2.loc[m_hold])
    del lgb_s2
    gc.collect()

    print("\n[Stage 2B] 合规重训 PyTorch RTX 5060 ResNet...")
    nn_s2, _ = train_nn_quantile_model(
        X_s2.loc[m_tr2], y_post_tr2, w_tail2, cat_cols,
        epochs=max(best_ep, 6), batch_size=8192, lr=2.0e-3, stage_name="S2-NN"
    )
    nn_ho_s2 = predict_nn_quantiles(nn_s2, X_s2.loc[m_hold])
    del nn_s2
    gc.collect()

    ens_ho_s2 = _blend_log_quantiles(lgb_ho_s2, nn_ho_s2, w_nn)

    # ==================== Holdout 全面消融评估 ====================
    y_ho = meta_s2.loc[m_hold, TARGET_COL].to_numpy(dtype=np.float64)
    lag_ho = meta_s2.loc[m_hold, "lag_hours"].to_numpy(dtype=np.float64)
    lsp_ho = meta_s2.loc[m_hold, LSP_COL].astype(str).to_numpy()
    surge_ho = _get_surge_eff(meta_s2.loc[m_hold])

    # 诊断 Stage 1 vs Stage 2 融合后水平与尾部一致性
    align_both = compute_moment_alignment(*ens_ho_s1, *ens_ho_s2, lsp_ho, align_mu=True, align_sigma=True)
    align_sig_only = compute_moment_alignment(*ens_ho_s1, *ens_ho_s2, lsp_ho, align_mu=False, align_sigma=True)

    # 构造 S1 + S2(aligned) 时序快照融合分位
    ens_s2_aligned_q = []
    for k_idx, (q_s1, q_s2) in enumerate(zip(ens_ho_s1, ens_ho_s2)):
        # 按组将 S2 对数中位对齐到 S1 后做 50/50 融合
        q_blend = np.empty_like(q_s1)
        for g, (d_mu, _) in align_both.items():
            mg = lsp_ho == g
            q_blend[mg] = np.exp(0.5 * np.log(q_s1[mg]) + 0.5 * (np.log(q_s2[mg]) + d_mu))
        ens_s2_aligned_q.append(q_blend)
    ens_ho_s1s2 = (ens_s2_aligned_q[0], np.maximum(ens_s2_aligned_q[1], ens_s2_aligned_q[0]), np.maximum(ens_s2_aligned_q[2], ens_s2_aligned_q[1]))

    eval_candidates = [
        ("v2 LGB-only (S1) + CLOP", apply_clop_fast(lag_ho, *lgb_ho_s1, lsp_ho, cal_lgb, surge_eff=surge_ho)),
        ("v2 PyTorch-NN (S1) + CLOP", apply_clop_fast(lag_ho, *nn_ho_s1, lsp_ho, cal_nn, surge_eff=surge_ho)),
        ("v2 Ensemble (S1) + CLOP", apply_clop_fast(lag_ho, *ens_ho_s1, lsp_ho, cal_ens, surge_eff=surge_ho)),
        ("v2 Ensemble (S2 mu+sig aligned) + CLOP", apply_clop_fast(lag_ho, *ens_ho_s2, lsp_ho, cal_ens, surge_eff=surge_ho, moment_align=align_both)),
        ("v2 Ensemble (S2 sig-only aligned) + CLOP", apply_clop_fast(lag_ho, *ens_ho_s2, lsp_ho, cal_ens, surge_eff=surge_ho, moment_align=align_sig_only)),
        ("v2 Ensemble (S1+S2 blend) + CLOP", apply_clop_fast(lag_ho, *ens_ho_s1s2, lsp_ho, cal_ens, surge_eff=surge_ho)),
    ]

    results = []
    best_name = ""
    best_a = float("inf")
    best_pred = None

    for name, pred in eval_candidates:
        r = evaluate_predictions(y_ho, pred, lsp_ho, lag=lag_ho, verbose=False, title=name)
        results.append((name, r))
        if r["strict_A"] < best_a:
            best_a = r["strict_A"]
            best_name = name
            best_pred = pred

    # 详细打印冠军策略的 8 服务商明细表
    evaluate_predictions(
        y_ho, best_pred, lsp_ho, lag=lag_ho, verbose=True, title=f"[BEST v2] {best_name}"
    )

    print("\n================ Holdout 完整消融总表 (v2 Hetero Ensemble) ================")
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
            for name, r in results
        ]
    )
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # 保存全部预测产物供论文画图与秒级复核
    np.savez_compressed(
        out_dir / "holdout_v2.npz",
        y_true=y_ho, lag=lag_ho, lsp=lsp_ho, surge_eff=surge_ho,
        lgb_s1_q50=lgb_ho_s1[0], lgb_s1_q90=lgb_ho_s1[1], lgb_s1_q97=lgb_ho_s1[2],
        nn_s1_q50=nn_ho_s1[0], nn_s1_q90=nn_ho_s1[1], nn_s1_q97=nn_ho_s1[2],
        lgb_s2_q50=lgb_ho_s2[0], lgb_s2_q90=lgb_ho_s2[1], lgb_s2_q97=lgb_ho_s2[2],
        nn_s2_q50=nn_ho_s2[0], nn_s2_q90=nn_ho_s2[1], nn_s2_q97=nn_ho_s2[2],
        best_pred=best_pred,
    )
    np.savez_compressed(
        out_dir / "calib_v2.npz",
        y_true=y_cal, lag=lag_cal, lsp=lsp_cal, surge_eff=surge_cal,
        lgb_q50=lgb_cal[0], lgb_q90=lgb_cal[1], lgb_q97=lgb_cal[2],
        nn_q50=nn_cal[0], nn_q90=nn_cal[1], nn_q97=nn_cal[2],
    )
    summary.to_csv(out_dir / "ablation_v2.csv", index=False)
    with open(out_dir / "meta_v2.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_iters": {str(k): v for k, v in best_iters.items()},
                "best_nn_epoch": best_ep,
                "w_nn": w_nn,
                "best_variant": best_name,
                "best_strict_A": best_a,
                "calibrator": cal_ens,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\n[SAVED] v2 全部消融产物已保存至: {out_dir}")


def run_online_submit(
    strategy: str = "s1s2_blend",
    sub_name: str = "sub_v2_ensemble_strict.csv",
) -> None:
    """
    严格同构线上提交 (cutoff=2026-09-21 00:00:00)：
      - Stage 1 (cutoff=09-12) 在最新 9 天签收窗 [09-12, 09-21) 自动寻优 w_nn 与 CLOP 参数；
      - Stage 2 (cutoff=09-21) 合规重训；
      - 按选定 strategy (s1 / s2_aligned / s1s2_blend) 输出提交文件并执行全套合规与放量体检。
    """
    out_dir = MODEL_DIR / "v2_online"
    out_dir.mkdir(parents=True, exist_ok=True)

    t_cal = pd.Timestamp(HOLDOUT_START)  # 2026-09-12
    t_on = pd.Timestamp(ONLINE_CUTOFF)   # 2026-09-21

    # Stage 1 (cutoff=09-12)
    meta_s1, X_s1, _, cat_cols = build_feature_dataset_v2(
        cutoff_ts_str=HOLDOUT_START, include_test=True
    )
    is_tr1 = meta_s1["is_test"] == 0
    is_te1 = meta_s1["is_test"] == 1
    m_tr1, m_paid1 = _mature_train_masks(meta_s1, t_cal, is_tr1)
    m_cal_sw = is_tr1 & (meta_s1[SIGN_TIME_COL] >= t_cal) & (meta_s1[SIGN_TIME_COL] < t_on)

    w_base1 = compute_recency_ipcw_weights(
        meta_s1.loc[m_paid1, PAY_TIME_COL],
        meta_s1.loc[m_tr1, PAY_TIME_COL],
        meta_s1.loc[m_tr1, TARGET_COL].to_numpy(dtype=np.float64),
        cutoff_ts=t_cal, half_life_days=28.0, min_surv=0.40,
    )
    w_tail1 = _build_tail_lsp_weights(w_base1, meta_s1.loc[m_tr1, LSP_COL], power=0.25)
    y_post_tr1 = meta_s1.loc[m_tr1, "post_issue_hours"].to_numpy(dtype=np.float64)
    y_post_cal = meta_s1.loc[m_cal_sw, "post_issue_hours"].to_numpy(dtype=np.float64)

    lgb_s1, best_iters = train_lgb_suite_v2(
        X_s1.loc[m_tr1], y_post_tr1, w_base1, w_tail1,
        X_s1.loc[m_cal_sw], y_post_cal, cat_cols, stage_name="Online-S1-LGB"
    )
    lgb_cal = predict_lgb_suite_v2(lgb_s1, X_s1.loc[m_cal_sw])
    lgb_te_s1 = predict_lgb_suite_v2(lgb_s1, X_s1.loc[is_te1])
    del lgb_s1
    gc.collect()

    nn_s1, best_ep = train_nn_quantile_model(
        X_s1.loc[m_tr1], y_post_tr1, w_tail1, cat_cols,
        X_val=X_s1.loc[m_cal_sw], y_post_val=y_post_cal,
        epochs=12, batch_size=8192, lr=2.0e-3, stage_name="Online-S1-NN"
    )
    nn_cal = predict_nn_quantiles(nn_s1, X_s1.loc[m_cal_sw])
    nn_te_s1 = predict_nn_quantiles(nn_s1, X_s1.loc[is_te1])
    del nn_s1
    gc.collect()

    w_nn = _select_blend_weight_on_calib(y_post_cal, lgb_cal, nn_cal)
    ens_cal = _blend_log_quantiles(lgb_cal, nn_cal, w_nn)
    ens_te_s1 = _blend_log_quantiles(lgb_te_s1, nn_te_s1, w_nn)

    test_counts = meta_s1.loc[is_te1, LSP_COL].astype(str).value_counts().to_dict()
    calibrator = fit_clop_fast(
        y_true=meta_s1.loc[m_cal_sw, TARGET_COL].to_numpy(dtype=np.float64),
        lag=meta_s1.loc[m_cal_sw, "lag_hours"].to_numpy(dtype=np.float64),
        q50=ens_cal[0], q90=ens_cal[1], q97=ens_cal[2],
        lsp=meta_s1.loc[m_cal_sw, LSP_COL].astype(str).to_numpy(),
        eval_lsp_counts=test_counts,
        surge_eff=_get_surge_eff(meta_s1.loc[m_cal_sw]),
        surge_gamma=DEFAULT_SURGE_GAMMA,
        floor_z=DEFAULT_FLOOR_Z,
    )
    print_clop_summary(calibrator)

    del X_s1, meta_s1
    gc.collect()

    # Stage 2 (cutoff=09-21)
    meta_s2, X_s2, _, cat_cols = build_feature_dataset_v2(
        cutoff_ts_str=ONLINE_CUTOFF, include_test=True
    )
    is_tr2 = meta_s2["is_test"] == 0
    is_te2 = meta_s2["is_test"] == 1
    m_tr2, m_paid2 = _mature_train_masks(meta_s2, t_on, is_tr2)

    w_base2 = compute_recency_ipcw_weights(
        meta_s2.loc[m_paid2, PAY_TIME_COL],
        meta_s2.loc[m_tr2, PAY_TIME_COL],
        meta_s2.loc[m_tr2, TARGET_COL].to_numpy(dtype=np.float64),
        cutoff_ts=t_on, half_life_days=28.0, min_surv=0.40,
    )
    w_tail2 = _build_tail_lsp_weights(w_base2, meta_s2.loc[m_tr2, LSP_COL], power=0.25)
    y_post_tr2 = meta_s2.loc[m_tr2, "post_issue_hours"].to_numpy(dtype=np.float64)

    lgb_s2, _ = train_lgb_suite_v2(
        X_s2.loc[m_tr2], y_post_tr2, w_base2, w_tail2,
        None, None, cat_cols, num_boost_rounds=best_iters, stage_name="Online-S2-LGB"
    )
    lgb_te_s2 = predict_lgb_suite_v2(lgb_s2, X_s2.loc[is_te2])
    del lgb_s2
    gc.collect()

    nn_s2, _ = train_nn_quantile_model(
        X_s2.loc[m_tr2], y_post_tr2, w_tail2, cat_cols,
        epochs=max(best_ep, 6), batch_size=8192, lr=2.0e-3, stage_name="Online-S2-NN"
    )
    nn_te_s2 = predict_nn_quantiles(nn_s2, X_s2.loc[is_te2])
    del nn_s2
    gc.collect()

    ens_te_s2 = _blend_log_quantiles(lgb_te_s2, nn_te_s2, w_nn)

    lag_te = meta_s2.loc[is_te2, "lag_hours"].to_numpy(dtype=np.float64)
    lsp_te = meta_s2.loc[is_te2, LSP_COL].astype(str).to_numpy()
    surge_te = _get_surge_eff(meta_s2.loc[is_te2])
    align_both = compute_moment_alignment(*ens_te_s1, *ens_te_s2, lsp_te, align_mu=True, align_sigma=True)

    if strategy == "s1":
        pred_te = apply_clop_fast(lag_te, *ens_te_s1, lsp_te, calibrator, surge_eff=surge_te)
    elif strategy == "s2_aligned":
        pred_te = apply_clop_fast(
            lag_te, *ens_te_s2, lsp_te, calibrator, surge_eff=surge_te, moment_align=align_both
        )
    else:  # s1s2_blend
        q_bl = []
        for q1, q2 in zip(ens_te_s1, ens_te_s2):
            qb = np.empty_like(q1)
            for g, (d_mu, _) in align_both.items():
                mg = lsp_te == g
                qb[mg] = np.exp(0.5 * np.log(q1[mg]) + 0.5 * (np.log(q2[mg]) + d_mu))
            q_bl.append(qb)
        ens_te_blend = (q_bl[0], np.maximum(q_bl[1], q_bl[0]), np.maximum(q_bl[2], q_bl[1]))
        pred_te = apply_clop_fast(lag_te, *ens_te_blend, lsp_te, calibrator, surge_eff=surge_te)

    sub_path = SUB_DIR / sub_name
    sub_df = pd.DataFrame(
        {
            ID_COL: meta_s2.loc[is_te2, ID_COL].astype(str).to_numpy(),
            "pred_hours": np.round(pred_te, 4),
        }
    )
    sub_df.to_csv(sub_path, index=False)

    test_base = pd.read_parquet(TEST_BASE_PARQUET, columns=[ID_COL, LSP_COL, PAY_TIME_COL, "shpp_chnl"])
    validate_submission(sub_path, test_base)

    # 专项线上体检：检查 LSP_0001 在 09-23 暴量前后的预测响应 + 未见渠道 CH_0032 / CH_0051 预测水平
    test_base["pred_hours"] = pred_te
    m_lsp1 = test_base[LSP_COL] == "LSP_0001"
    pre_23 = test_base[m_lsp1 & (test_base[PAY_TIME_COL] < pd.Timestamp("2026-09-23"))]["pred_hours"]
    post_23 = test_base[m_lsp1 & (test_base[PAY_TIME_COL] >= pd.Timestamp("2026-09-23"))]["pred_hours"]
    print("\n--- 线上专项风控体检 ---")
    print(f"  LSP_0001 放量前 (<09-23, N={len(pre_23):,}): mean={pre_23.mean():.2f}h, p90={pre_23.quantile(0.90):.2f}h")
    print(f"  LSP_0001 放量后 (>=09-23, N={len(post_23):,}): mean={post_23.mean():.2f}h, p90={post_23.quantile(0.90):.2f}h")
    for ch in ("CH_0032", "CH_0051"):
        sub_ch = test_base[test_base["shpp_chnl"] == ch]["pred_hours"]
        print(f"  未见渠道 {ch} (N={len(sub_ch):,}): mean={sub_ch.mean():.2f}h, min={sub_ch.min():.2f}h, max={sub_ch.max():.2f}h")

    np.savez_compressed(
        out_dir / "test_v2.npz",
        lag=lag_te, lsp=lsp_te, surge_eff=surge_te,
        s1_q50=ens_te_s1[0], s1_q90=ens_te_s1[1], s1_q97=ens_te_s1[2],
        s2_q50=ens_te_s2[0], s2_q90=ens_te_s2[1], s2_q97=ens_te_s2[2],
        pred=pred_te,
    )
    print(f"\n[DONE] 最终合规提交文件已保存至: {sub_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["local", "submit"], default="local")
    parser.add_argument("--strategy", choices=["s1", "s2_aligned", "s1s2_blend"], default="s1s2_blend")
    parser.add_argument("--sub-name", default="sub_v2_ensemble_strict.csv")
    args = parser.parse_args()

    if args.mode == "local":
        run_local_eval()
    else:
        run_online_submit(strategy=args.strategy, sub_name=args.sub_name)